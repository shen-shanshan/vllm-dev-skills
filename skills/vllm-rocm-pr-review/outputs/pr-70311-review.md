---
pr: 70311
repo: vllm-project/vllm
head_sha: 515eced60b9f9ee929c7faaad87b280f4db43a33
verdict: needs-work
reviewed_at: 2026-12-10T06:22:02Z
skill: vllm-rocm-pr-review
---

# PR #70311: [ROCm][Perf] Fuse GeluAndMul(tanh) with per-token FP8 quantization of the down_proj input

> **Author**: @mpashkovskii | **State**: OPEN | **Date**: 2026-11-27
> **Branch**: `rocm-gemma4/gelu` → `main` | **Labels**: rocm, quantization
> **Changes**: +249 -1 lines across 5 files | **ROCm 相关性**: 完全相关（新 kernel 和注册项只在 ROCm 上生效；共享文件 `fused_act_quant.py`、`fp8/pytorch.py` 的改动都在 ROCm 分支或 ROCm-only kernel 类里）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

在 ROCm 上，Gemma 4 dense MLP 使用 dynamic per-token 激活 + per-channel 权重的 FP8 量化（如 `--quantization fp8_per_channel`）时，`down_proj` 之前要先跑 `gelu_tanh_and_mul`，写出 BF16 中间结果，再由 AITER per-token 量化 kernel 读回。本 PR 新增一个 Triton kernel，一次完成 tanh-GELU × Mul、逐行求 absmax 和 FP8 量化，把它注册为 `(GeluAndMul, kFp8DynamicTokenSym)` 的融合 producer；同时让 `RowWiseTorchFp8LinearKernel` 在使用 AITER per-token 量化时声明可接收预量化输入，并把 `Gemma4MLP.forward` 的激活调用换成 `maybe_fused_act_quant`。作者在 MI325X 上给出 Gemma-4-E4B 吞吐 +2.2% 左右。

## 2. 背景与动机 (Background & Motivation)

- **融合框架**：main 已有 `QuantizedActivation` 契约（`fusion/quant_activation.py`）与 `maybe_fused_act_quant` 注册表（`fusion/fused_act_quant.py`）。linear kernel 通过 `input_quant_key()` 声明可接收的预量化 key，模型在激活处调用 `maybe_fused_act_quant`，匹配到 producer 时直接产出 FP8 数据和 scale，linear 跳过自己的输入量化。现有条目包括 SiluAndMul + FP8 static / block-128、NVFP4，以及 CUDA 上的 ReLU² 等。
- **CUDA 对应 PR**：#64212（OPEN）用 CUDA kernel + CUTLASS consumer 实现同一个 `(GeluAndMul, kFp8DynamicTokenSym)` 注册项。本 PR 是 ROCm/Triton 版本，注册在 `is_rocm()` 分支下，两者不冲突。
- **作者给出的结果**（PR 描述中有完整命令和原始 `vllm bench serve` 输出，`[已核对]`：表中数字与原始输出一致）：
  - MI325X（gfx942，`e4m3fnuz`），`google/gemma-4-E4B`，TP1，`fp8_per_channel`，`VLLM_ROCM_USE_AITER=1`，`--compilation-config '{"custom_ops":["none","+gelu_and_mul","+quant_fp8"]}'`，random 8192/1024。
  - main → PR → main 的 A/B/A，输出吞吐 c1 +2.33%、c64 +2.15%、c256 +2.18%（每档 PR 只跑一次，main 两次的差 ≤0.2%）。
  - GSM8K 5-shot（完整 1319 题）：main 0.2654 / 0.2623，PR 0.2684 / 0.2661（flexible / strict）。
  - kernel 微基准（d=10240）：M=1/64/256/2048 下融合比非融合快 1.45–1.85×。
  - gfx950（MI350P）上的 +3.0% 是 v0.33.0 时期的旧数据，作者明确标注不是当前 main 上的复测。
- **为什么现在**：Gemma 4 系列在 ROCm 上的 FP8 部署；作者此前在 12-03 去掉了专门的 opt-out 开关，改为按条件自动选择。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/fusion/gelu_tanh_mul_fp8_quant.py`（新增 143 行） | Triton kernel `_gelu_tanh_mul_fp8_quant_kernel`：每行一个 program，整行放在寄存器中（2 的幂 tile B0 + 可选尾部 tile B1），算 tanh-GELU × Mul、absmax、scale、FP8 值；注册为 custom op `torch.ops.vllm.gelu_tanh_mul_fp8_per_token_quant`，并提供 producer `gelu_tanh_mul_fp8_per_token_quant()` |
| `vllm/model_executor/layers/fusion/fused_act_quant.py` (+33) | 新增 `_gelu_tanh_mul_fp8_per_token_supported()`；在 `is_rocm()` 下注册 `(GeluAndMul, kFp8DynamicTokenSym)` |
| `vllm/model_executor/kernels/linear/fp8/pytorch.py` (+9) | `RowWiseTorchFp8LinearKernel.input_quant_key()`：仅当激活 key 为 `kFp8DynamicTokenSym`、且 `QuantFP8` 走 AITER 的 `forward_hip` 时返回该 key |
| `vllm/model_executor/models/gemma4.py` (+2 -1) | `Gemma4MLP.forward` 改为 `maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)` |
| `tests/kernels/test_fused_quant_activation.py` (+62) | 新 kernel 与 torch 参考实现对比（num_tokens 1/7/256/1000，d 1023/1024/10240，含 `opcheck`）；`custom_ops=["all"]` 时融合、`["none"]` 时回退到原激活且结果完全相同 |

### 3.2 架构 / 流程图

`Gemma4MLP.forward` 的激活 → `down_proj` 路径：

```mermaid
flowchart TD
    A[gate_up_proj 输出 BF16 2d] --> B[maybe_fused_act_quant]
    B --> C{down_proj 声明 input_quant_key?<br/>AITER per-token kernels: 始终 kFp8DynamicTokenSym<br/>RowWiseTorch: 仅 QuantFP8 走 AITER forward_hip 时}
    C -- 否 --> N[act_fn 原路径]
    C -- 是 kFp8DynamicTokenSym --> D{支持检查<br/>approximate == tanh<br/>GeluAndMul 走 forward_hip（custom op 已启用）<br/>BF16 连续、d%16==0、d ≤ 16384}
    D -- 否 --> N
    D -- 是 --> E[Triton 融合 kernel<br/>GELU-tanh × Mul → absmax → FP8 + scale M×1]
    E --> F[QuantizedActivation]
    F --> G[down_proj.apply_weights<br/>跳过 quant_fp8，直接 scaled_mm]
    N --> H[down_proj.apply_weights<br/>QuantFP8: AITER per-token quant → scaled_mm]
```

默认配置与 benchmark 配置下的差别：

```mermaid
graph LR
    D1["默认 vllm serve<br/>VLLM_COMPILE + inductor"] --> D2["custom_ops = none"]
    D2 --> D3["GeluAndMul 走 forward_native<br/>（ROCm 上 tanh 退化为 exact GELU）"]
    D3 --> D4["融合不生效"]
    B1["PR benchmark<br/>custom_ops: none, +gelu_and_mul, +quant_fp8"] --> B2["GeluAndMul 走 forward_hip"]
    B2 --> B3["融合生效"]
```

### 3.3 关键实现细节

- **kernel 计算**：`gelu_tanh(g) = g · sigmoid(2z)`，用一次 `exp2` 加一次倒数代替 `tanh`，`z` 上限 126 防止 `exp2` 溢出。激活结果先截成 BF16，乘 `u` 后再截一次 BF16，模拟非融合路径中 `gelu_tanh_and_mul` 输出 BF16 的舍入。
- **倒数**：`_rcp` 是内联汇编 `v_rcp_f32`（AMD 的近似倒数指令），用于 sigmoid 和 `1/scale`。
- **量化**：`scale = absmax / FP8_MAX`，`FP8_MAX = torch.finfo(current_platform.fp8_dtype()).max`（gfx942 fnuz 为 240，gfx950 OCP 为 448，与 AITER 一致）；全零行 scale 为 0、数据为 0。
- **tile**：`B0 = 2^floor(log2 d)`，`B1 = next_pow2(d − B0)`，num_warps 固定 4，整行留在寄存器中（d=10240 → 8192 + 2048）。
- **consumer**：`Fp8LinearKernel.apply_weights` 用 `as_quantized_activation` 校验 key 后直接跑 `apply_scaled_mm`。ROCm per-token 的候选顺序为 AITER hipBMM → AITER preshuffled → AITER per-token → … → RowWiseTorch；三个 AITER kernel 在 main 上已经声明 `kFp8DynamicTokenSym`，本 PR 只给 RowWiseTorch 补上（条件为 `QuantFP8.use_aiter`，即 `is_linear_fp8_enabled()`）。
- **生效条件**：支持检查要求 `act_fn._forward_method` 为 `forward_hip`，即 `gelu_and_mul` custom op 已启用；`RowWiseTorch` 还要求 `quant_fp8` custom op 走 `forward_hip`（AITER linear 开启时 ROCm 平台默认启用 `quant_fp8`，但不会启用 `gelu_and_mul`）。

## 4. 涉及的技术原理 (Technical Principles)

- **dynamic per-token FP8（PTPC）**：每个 token 一行求 absmax，scale = absmax / FP8_MAX，权重为 per-channel scale；GEMM 输出按 `scale_a[m] · scale_b[n]` 反量化。hipBLASLt 的 row-wise `torch._scaled_mm`（ROCm 6.3+、torch 2.7+）以及 AITER 的 CK / Triton a8w8 GEMM 都支持这种布局，scale 形状为 (M, 1)。
- **激活 + 量化融合的收益来源**：非融合时 `gelu_tanh_and_mul` 写出 M×d 的 BF16，量化 kernel 再读回来；融合后中间张量不落 HBM，并少一次 launch。decode 小 M 时主要省 launch 和同步开销（作者微基准 M=1 时 11.5 → 7.9 µs），大 M 时省带宽。
- **vLLM 的 custom op 选择**：在 `VLLM_COMPILE` + inductor 下默认 `custom_ops = ["none"]`，`CustomOp` 走 `forward_native`，由 Inductor 生成 Triton 代码，并可能由编译 pass（如 `fuse_act_quant`）做融合。只有显式写 `+gelu_and_mul` 等才走 `forward_hip`/`forward_cuda`。本 PR 的 producer 只在 custom op 已启用时匹配，这样它不会改变 native 路径的数值（ROCm 上 native tanh-GELU 会退化为 exact GELU）。
- **gfx942 与 gfx950 的 FP8 格式**：gfx942 用 `e4m3fnuz`（最大 240），gfx950 用 OCP `e4m3fn`（最大 448）。producer 与 consumer 使用同一个 `current_platform.fp8_dtype()`，所以格式一致。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@Fangzhou-Ai（12-09）**：质疑 GSM8K 只有 0.26 太低。作者回复：对比 main 与 PR 的逐题数（350 vs 354 / 346 vs 351）没有回退；评测用的是预训练 base 模型 `gemma-4-E4B` 和 raw `/v1/completions`、5-shot、贪心、最多 256 token；所有 prompt 都在 2048 token 以内。作者承认现有记录（没有 `--log_samples`、没有 BF16 基线）无法解释绝对分数偏低，并撤回了“模型小所以分数低”的早期解释。这一点目前仍未解决，见 §7。
- **作者自己的更新**：12-03 去掉了专门的 opt-out 开关，改为自动选择，并对齐 AITER 的 FP8 最大值；12-08、12-09 两次合并 main 解决冲突（main 把 FP8 kernel 重命名到 `fp8/pytorch.py` 的 `RowWiseTorchFp8LinearKernel`），作者说明合并后只跑了 pre-commit，没有重跑 GPU 测试。
- 尚无 maintainer review；claude bot 因 fork PR 跳过。当前 head 上只有 GitHub 的轻量检查（pre-commit、DCO 通过），没有 Buildkite 结果。PR 声明使用了 AI 辅助；描述解释了机制（中间张量不落 HBM、少一次 launch），不是只列动作。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 默认配置下融合不生效，收益只在非默认 custom_ops 下测得 | Medium | 见 §7 ⚠️【性能】 |
| gfx950 上 consumer 为 AITER per-token GEMM，未做端到端验证 | Medium | 见 §7 ⚠️【测试】第一条 |
| GSM8K 绝对分数偏低原因不明 | Medium | 见 §7 ⚠️【测试】第二条 |
| 数值与 AITER 量化不逐位一致 | Low | 近似倒数 + 不同的 GELU 公式，见 §7 📝【正确性】 |
| 依赖 CustomOp 私有属性判断是否走 HIP | Low | 见 §7 📝【可维护性】 |
| 兼容性：CUDA / 其他平台 | Low | 注册在 `is_rocm()` 下；RowWiseTorch 只在 ROCm 上可用；Gemma4 在其他平台上没有匹配的 producer 时回退原激活 |
| 大 d 下寄存器压力 | Low | 见 §7 📝【性能】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 性能 | — | 1 | 1 |
| 测试 | — | 2 | — |
| 正确性 | — | — | 1 |
| 可维护性 | — | — | 1 |

---

**⚠️【性能】融合只在显式启用 `+gelu_and_mul` custom op 时生效，默认 `vllm serve` 不走这条路径；A/B 基线也用的是同一个非默认配置** `[已验证]`

- **问题**: `fused_act_quant.py:254-270` 的支持检查要求 `act_fn._forward_method is type(act_fn).forward_hip`。在默认的 `VLLM_COMPILE` + inductor 下，`VllmConfig` 会把 `custom_ops` 设为 `["none"]`（`config/vllm.py` 中的默认值），ROCm 平台在 AITER linear 开启时只额外启用 `quant_fp8`，不会启用 `gelu_and_mul`。因此默认配置下 `GeluAndMul` 走 `forward_native`，融合永远不会触发。PR 自己的测试 `test_gelu_tanh_fp8_respects_selected_activation` 也确认了 `custom_ops=["none"]` 时不融合。PR 描述写的是“Selection is automatic”，但所有吞吐和 GSM8K 数据都用了 `--compilation-config '{"custom_ops":["none","+gelu_and_mul","+quant_fp8"]}'`，main 基线也是这个非默认配置。
- **影响**: 大多数用户（不改 `custom_ops`）拿不到这 +2.2%。另外，+2.2% 是“非默认配置的 main”与“非默认配置的 PR”之间的差；默认配置下 Inductor 会把 native 的 GELU × Mul 生成为 Triton kernel，编译 pass 也可能参与融合，所以默认 main 可能本来就比 benchmark 里的 main 基线快，PR 相对于用户实际在用的配置是否有净收益并不清楚。还要注意，ROCm 上 native 路径会把 tanh-GELU 退化为 exact GELU，启用 `+gelu_and_mul` 会同时改变数值（变回 tanh）。
- **行动**: 建议作者在描述里明确写出需要 `+gelu_and_mul`（以及 AITER linear 关闭时的 `+quant_fp8`）才生效，并补一组“默认配置的 main”对比“PR + 这些 custom op”的吞吐，证明净收益。如果希望默认就生效，可以考虑在 ROCm 平台默认配置中对 Gemma 4 + per-token FP8 启用 `gelu_and_mul`，但这需要单独论证（数值会从 exact GELU 变回 tanh）。

**⚠️【测试】gfx950 上 consumer 是 AITER per-token GEMM，这条组合没有端到端验证** `[已验证]`

- **问题**: `fp8/aiter.py` 中的 `AiterHipbMMPerTokenFp8LinearKernel`、`AiterPreshuffledPerTokenFp8LinearKernel`、`AiterPerTokenFp8LinearKernel` 在 main 上已经无条件声明 `kFp8DynamicTokenSym`，并且在 ROCm 的候选顺序中排在 `RowWiseTorchFp8LinearKernel` 前面。本 PR 注册的 producer 不区分 consumer，因此只要这三个 AITER kernel 被选中（gfx950 上 shape 已调优时，或开启 hipBMM 时），融合 kernel 的输出就会直接喂给它们。作者描述中的 consumer 是 RowWiseTorch（gfx942，`fp8/pytorch.py:166-172` 正是为这个场景加的），所有当前数据都来自 MI325X；gfx950 只有 v0.33.0 时期的旧数据，单测也只对比了 torch 参考实现，没有经过任何 consumer GEMM。
- **影响**: AITER 的 GEMM 对 scale 布局、行对齐或 contiguity 如果有与 RowWiseTorch 不同的隐含要求，问题只会在 gfx950 上出现，而且可能是静默的数值错误。MI355 上的 `(MI355) Miscellaneous Kernels` CI step（`optional: true`）只运行 kernel 单测。
- **行动**: 建议作者在 MI355X 上补一组 Gemma-4-E4B（或更大的 Gemma 4 dense 模型）的 GSM8K main/PR 对比，并在日志中确认 `down_proj` 实际选中的 linear kernel（`AITER per-token FP8 GEMM for N=… K=…` 这条日志）。也可以在单测中加一条 producer → `AiterPerTokenFp8LinearKernel` 的 GEMM 输出对比。

**⚠️【测试】GSM8K 绝对分数 0.26 的原因还没查清，没有 BF16 基线** `[已验证]`（分数本身来自 PR 描述）

- **问题**: reviewer 已经指出 0.26 偏低，作者承认现有记录无法解释：没有 `--log_samples`，无法区分推理错误、答案抽取失败还是被 256 token 截断；也没有 BF16 基线。
- **影响**: 如果 `fp8_per_channel` + 这组 custom op 的 main 基线本身已经有问题（例如量化配置或评测设置不对），“PR 与 main 差别在噪声内”就说明不了 PR 数值正确。这是本 PR 唯一的端到端精度证据。
- **行动**: 建议作者在同一套评测命令下补一个 BF16（不量化）的分数，并加 `--log_samples` 抽查几条输出；如果 BF16 也是 0.26 左右，说明是评测设置的问题，与本 PR 无关，可以在描述中写明。或者改用 `gemma-4-E4B-it` + chat 模板做对比，得到一个可以与公开分数对照的数字。

**📝【正确性】融合结果与 AITER 量化不逐位一致，单测容差较宽** `[已验证]`

- **问题**: `gelu_tanh_mul_fp8_quant.py:22-38,75` 用 `v_rcp_f32`（近似倒数）计算 sigmoid 和 `1/scale`，GELU 也换成了 `g · sigmoid(2z)` 的形式。与“`gelu_tanh_and_mul` + AITER per-token quant”的结果相比，在 FP8 舍入边界附近会有 1 个 FP8 ulp 的差别。单测用 `rtol=0.14` 对比 torch 参考实现，没有直接对比 AITER 量化器。
- **行动**: 数值差在 FP8 精度内，不阻塞。建议作者在 AITER 可用时加一条直接对比 AITER 量化输出的测试，断言 scale 相对误差很小、FP8 值最多差 1 ulp，这样以后改 kernel 时能更早发现偏差。

**📝【可维护性】两处通过 CustomOp 私有属性 `_forward_method` 判断是否走 HIP** `[已验证]`

- **问题**: `fused_act_quant.py:261-263` 和 `fp8/pytorch.py:168-171` 都通过 `getattr(op._forward_method, "__func__", None) is type(op).forward_hip` 判断 custom op 是否启用。这依赖 `CustomOp` 内部如何绑定 forward 方法；如果以后 `CustomOp` 改为 IR op 或换一种分派方式，这两处会静默返回 False，融合会悄悄失效。
- **行动**: 建议作者改用 `CustomOp` 的公开接口（如 `op.enabled()`），或在 `CustomOp` 上加一个小的公开 helper，两处共用。

**📝【性能】整行留在寄存器中，大 d 时可能溢出寄存器** `[已验证]`（影响程度 `[推测]`）

- **问题**: 支持检查允许 `d` 最大到 16384，kernel 每行一个 program、num_warps 固定为 4，整行（加尾部 tile）都留在寄存器里，直到 absmax 算完才写回。微基准只测了 d=10240（Gemma-4-E4B）。另外 `B1 = next_pow2(d - B0)` 在 d 不是“两个 2 的幂之和”时仍有填充（如 d=12304 时 B1=8192），与注释“nothing is padded”不符。
- **行动**: 建议作者对更大的 Gemma 4 dense 配置（TP1 下的 d）测一下融合与非融合的 kernel 时间，必要时按 d 调整 num_warps，或者把支持上限收紧到实际测过的范围；顺便修正注释。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

kernel 的数值逻辑清楚，FP8 最大值与 AITER 一致，回退路径完整，改动范围限制在 ROCm 和 Gemma4MLP，没有发现会阻塞合入的正确性问题。但融合只在非默认的 `+gelu_and_mul` 配置下生效，吞吐对比的基线也是这个非默认配置；gfx950 上 consumer 是 AITER GEMM，没有端到端验证；GSM8K 的低分也还没解释清楚。建议补齐这几项证据后再合入。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fusion/fused_act_quant.py:254-270` — ⚠️ comment

```text
This support check only passes when `GeluAndMul` dispatches to `forward_hip`, i.e. when the `gelu_and_mul` custom op is enabled. With the default VLLM_COMPILE + inductor config `custom_ops` is `["none"]`, and the ROCm platform defaults only add `quant_fp8`, so a plain `vllm serve` never takes the fused path (your `custom_ops=["none"]` test confirms this). All the throughput and GSM8K numbers use `+gelu_and_mul,+quant_fp8`, including the main baseline, so the +2.2% is relative to a non-default main. Could you state the required flags in the description and add a run comparing default-config main against the PR with these custom ops, to show the net gain users would actually see?
```

**C2** `vllm/model_executor/kernels/linear/fp8/pytorch.py:166-172` — ⚠️ comment

```text
This makes RowWiseTorch accept the fused output on gfx942, but the AITER per-token kernels (hipBMM, preshuffled, per-token) already advertise `kFp8DynamicTokenSym` and come first in the ROCm priority list. So on gfx950, where those are usually selected, the Triton producer feeds AITER GEMMs directly, and that combination is not covered by the current results (MI325X only; the MI350P number predates the current code) or by the unit tests. Could you add a GSM8K main/PR comparison on MI355X and confirm from the log which linear kernel `down_proj` used? A unit test feeding the producer into `AiterPerTokenFp8LinearKernel` would also help.
```

**C3** `vllm/model_executor/models/gemma4.py:339` — ⚠️ comment

```text
Following up on the GSM8K question: the main/PR delta is within noise, but with an absolute score of ~0.26 and no BF16 reference it is hard to tell whether the quantized baseline itself is healthy, and this is the only end-to-end accuracy evidence for the change. Could you add a BF16 run with the same lm_eval command (and `--log_samples` to spot-check truncation or extraction failures)? If BF16 lands in the same range, a note that it is an eval-setup property would settle it.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the ROCm counterpart of #64212. The kernel is clear, matches AITER's FP8 maximum on gfx942 and gfx950, and falls back cleanly when unsupported. Before merging, I'd like to see three things: a comparison against default-config main, since the fused path only runs with the non-default gelu_and_mul custom op; an end-to-end accuracy check on MI355X, where AITER per-token GEMMs consume the fused output; and a BF16 GSM8K reference to explain the low absolute score. Changes requested until that evidence is in.
```
