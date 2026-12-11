---
pr: 70311
repo: vllm-project/vllm
head_sha: b16e86f5126a0e70fe528eb78165b0d634d78d0f
verdict: needs-work
reviewed_at: 2026-12-11T02:20:07Z
skill: vllm-rocm-pr-review
---

# PR #70311: [ROCm][Perf] Fuse GeluAndMul(tanh) with per-token FP8 quantization of the down_proj input

> **Author**: @mpashkovskii | **State**: OPEN（REVIEW_REQUIRED，可合并） | **Date**: 2026-11-27
> **Branch**: `rocm-gemma4/gelu` → `main` | **Labels**: documentation, rocm, ready, quantization
> **Changes**: +286 -1 lines across 7 files（相对 merge-base `400090cbf6` 的净改动，不含 merge-from-main） | **ROCm 相关性**: 完全相关（新 kernel 和注册项只在 ROCm 上生效；共享文件 `fused_act_quant.py`、`fp8/pytorch.py` 的改动都在 ROCm 分支或 ROCm-only kernel 类里）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> **复审说明**：上一轮 review 基于 head `515eced60b`（2026-12-10，needs-work）。本轮基于 head `b16e86f512`，新增提交为 `e944a8618f`（Dynamo 安全的 dispatch 检查）、`6fdfb5a3ab`（FP8 范围改用 `get_fp8_min_max()`）、`6056a5e267`（FP8 融合契约不再依赖 AITER）以及几次 merge main。上一轮意见的处理情况见 §7 开头的表格。

---

## 1. 总结 (Summary)

在 ROCm 上，Gemma 4 dense MLP 使用 dynamic per-token 激活 + per-channel 权重的 FP8 量化（如 `--quantization fp8_per_channel`）时，`down_proj` 之前要先跑 `gelu_tanh_and_mul`，写出 BF16 中间结果，再由 per-token 量化 kernel 读回。本 PR 新增一个 Triton kernel，一次完成 tanh-GELU × Mul、逐行求 absmax 和 FP8 量化，把它注册为 `(GeluAndMul, kFp8DynamicTokenSym)` 的融合 producer；`RowWiseTorchFp8LinearKernel` 按激活量化配置声明可接收预量化输入（本轮改为与 AITER 无关）；`Gemma4MLP.forward` 的激活调用换成 `maybe_fused_act_quant`。融合只在显式启用 `+gelu_and_mul` custom op 时生效，本轮补充了用户文档。相对默认配置的 main，作者在 MI325X 上测得 c1 持平、c64 +0.97%、c256 +1.59%。

## 2. 背景与动机 (Background & Motivation)

- **融合框架**：main 已有 `QuantizedActivation` 契约（`fusion/quant_activation.py`）与 `maybe_fused_act_quant` 注册表（`fusion/fused_act_quant.py`）。linear kernel 通过 `input_quant_key()` 声明可接收的预量化 key，模型在激活处调用 `maybe_fused_act_quant`，匹配到 producer 时直接产出 FP8 数据和 scale，linear 跳过自己的输入量化。
- **CUDA 对应 PR**：#64212 用 CUDA kernel + CUTLASS consumer 实现同一个 `(GeluAndMul, kFp8DynamicTokenSym)` 注册项。本 PR 是 ROCm/Triton 版本，注册在 `is_rocm()` 分支下，两者不冲突。
- **作者给出的结果**（PR 描述中有完整命令和原始输出，数字与原始输出一致）：
  - **默认配置 main 对比 PR + custom ops**（本轮新增，main `07973b48b5`，PR head `515eced60b`）：MI325X（gfx942），`google/gemma-4-E4B`，TP1，`fp8_per_channel`，`VLLM_ROCM_USE_AITER=1`，random 8192/1024；main 不加 `--compilation-config`，PR 加 `{"custom_ops":["none","+gelu_and_mul","+quant_fp8"]}`。输出吞吐 c1 −0.02%、c64 +0.97%、c256 +1.59%，每档只跑一次。
  - **早先的 custom-op 对 custom-op A/B/A**（PR head `096e743354`）：c1 +2.33%、c64 +2.15%、c256 +2.18%；main 两次之间的差 ≤0.2%。
  - **GSM8K 5-shot**（PR head `096e743354`）：main 0.2654 / 0.2623，PR 0.2684 / 0.2661（flexible / strict）。
  - **kernel 微基准**（gfx942，d=10240，非融合一侧用 AITER per-token 量化）：M=1/64/256/2048 下融合快 1.45–1.85×。
  - **gfx950**（MI350P）+3.0% 是 v0.33.0 时期的旧数据，作者标注不是当前 main 上的复测。
- 需要注意：上面所有端到端数字都是在 FP8 范围改成 224 之前（`6fdfb5a3ab` 之前）测的，当前 head 只有 kernel 级测试，见 §7 ⚠️。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/fusion/gelu_tanh_mul_fp8_quant.py`（新增 144 行） | Triton kernel `_gelu_tanh_mul_fp8_quant_kernel`：每行一个 program，整行放在寄存器中（2 的幂 tile B0 + 可选尾部 tile B1），算 tanh-GELU × Mul、absmax、scale、FP8 值；FP8 范围本轮改为 `get_fp8_min_max()`（fnuz 224 / OCP 448）；注册 custom op `torch.ops.vllm.gelu_tanh_mul_fp8_per_token_quant`（含 fake 实现）和 producer `gelu_tanh_mul_fp8_per_token_quant()` |
| `vllm/model_executor/layers/fusion/fused_act_quant.py` (+33) | 新增 `_gelu_tanh_mul_fp8_per_token_supported()`；在 `is_rocm()` 下注册 `(GeluAndMul, kFp8DynamicTokenSym)` |
| `vllm/model_executor/kernels/linear/fp8/pytorch.py` (+6) | `RowWiseTorchFp8LinearKernel.input_quant_key()`：激活 key 为 `kFp8DynamicTokenSym` 时返回该 key，否则 `None`；本轮去掉了对 AITER / `QuantFP8` 分派的依赖 |
| `vllm/model_executor/models/gemma4.py` (+2 -1) | `Gemma4MLP.forward` 改为 `maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)` |
| `tests/kernels/test_fused_quant_activation.py` (+69) | 新 kernel 对比“`GeluAndMul.forward_cuda` + `QuantFP8.forward_cuda`”的非融合结果：scale `rtol=2e-7`、字节一致率 ≥99.5%、其余最多差 1 个 FP8 code；`custom_ops=["all"]` 时融合、`["none"]` 时回退且结果完全相同 |
| `tests/fusion/test_quant_activation_contract.py` (+20) | 新增契约测试：不构造 `QuantFP8` 的 RowWiseTorch kernel 对 dynamic-token 返回 key，对 static-tensor 返回 `None` |
| `docs/features/quantization/online.md` (+12) | 新增“ROCm Gemma 4 GELU + FP8 fusion”一节，给出 `VLLM_ROCM_USE_AITER=1` + `+gelu_and_mul,+quant_fp8` 的启用方式 |

### 3.2 架构 / 流程图

`Gemma4MLP.forward` 的激活 → `down_proj` 路径（当前 head）：

```mermaid
flowchart TD
    A[gate_up_proj 输出 BF16 2d] --> B[maybe_fused_act_quant]
    B --> C{down_proj 声明 input_quant_key?<br/>AITER per-token 三个 kernel: 始终声明<br/>RowWiseTorch: 激活 key 为 dynamic-token 即声明（本轮起与 AITER 无关）}
    C -- 否 --> N[act_fn 原路径]
    C -- 是 kFp8DynamicTokenSym --> D{支持检查<br/>approximate == tanh<br/>GeluAndMul 走 forward_hip（+gelu_and_mul 已启用）<br/>BF16 连续、d%16==0、d ≤ 16384}
    D -- 否 --> N
    D -- 是 --> E[Triton 融合 kernel<br/>GELU-tanh × Mul → absmax → FP8 + scale M×1<br/>范围 = get_fp8_min_max（fnuz 224 / OCP 448）]
    E --> F[QuantizedActivation]
    F --> G[down_proj.apply_weights<br/>跳过 quant_fp8，直接 scaled_mm]
    N --> H[down_proj.apply_weights<br/>QuantFP8 量化 → scaled_mm]
```

gfx942 上非融合路径、融合路径和单测参考实现使用的 FP8 范围（文档推荐配置 `VLLM_ROCM_USE_AITER=1`）：

```mermaid
graph LR
    U1["非融合：GeluAndMul.forward_hip"] --> U2["QuantFP8.forward_hip<br/>use_aiter=True"]
    U2 --> U3["AITER dynamic_per_token_scaled_quant<br/>max = opus finfo = 240"]
    F1["融合：Triton kernel"] --> F2["get_fp8_min_max()<br/>max = 224"]
    T1["单测参考：QuantFP8.forward_cuda"] --> T2["vLLM C++ scaled_fp8_quant<br/>max = 224"]
```

### 3.3 关键实现细节

- **kernel 计算**：`gelu_tanh(g) = g · sigmoid(2z)`，用一次 `exp2` 加一次倒数代替 `tanh`，`z` 上限 126 防止溢出。激活结果先截成 BF16，乘 `u` 后再截一次 BF16，模拟非融合路径中 `gelu_tanh_and_mul` 输出 BF16 的舍入。
- **倒数**：`_rcp` 是内联汇编 `v_rcp_f32`（AMD 的近似倒数指令），用于 sigmoid 和 `1/scale`。作者报告与 vLLM C++ 量化器的 scale 相对误差 ≤1.19e-7，字节一致率 99.9%。
- **量化范围**：`_FP8_MIN, _FP8_MAX = get_fp8_min_max()`（第 16 行），fnuz 为 ±224，OCP 为 ±448，与 `QuantFP8.forward_native`、vLLM C++ `scaled_fp8_quant`、`relu2_fp8_quant.py` 一致。全零行 scale 为 0、数据为 0。
- **tile**：`B0 = 2^floor(log2 d)`，`B1 = next_pow2(d − B0)`，num_warps 固定 4，整行留在寄存器中（d=10240 → 8192 + 2048）。
- **consumer**：`Fp8LinearKernel.apply_weights` 用 `as_quantized_activation` 校验 key 后直接跑 `apply_scaled_mm`。ROCm per-token 候选顺序为 AITER hipBMM → AITER preshuffled → AITER per-token → … → RowWiseTorch；三个 AITER kernel 在 main 上已声明 `kFp8DynamicTokenSym`，它们需要的 A 为 (M, K) 连续、As 为 (M, 1) fp32，和融合 kernel 的输出布局一致。
- **生效条件**：支持检查要求 `act_fn._forward_method.__func__ is GeluAndMul.forward_hip`，即 `gelu_and_mul` custom op 已启用。`GeluAndMul` 构造时不带 `compile_native`，`_forward_method` 是普通 bound method，Dynamo 下可以正常取 `__func__`（作者的 profile 记录到融合 kernel 执行 336 次）。

## 4. 涉及的技术原理 (Technical Principles)

- **dynamic per-token FP8（PTPC）**：每个 token 一行求 absmax，scale = absmax / FP8_MAX，权重为 per-channel scale；GEMM 输出按 `scale_a[m] · scale_b[n]` 反量化。hipBLASLt row-wise `torch._scaled_mm` 和 AITER CK / Triton a8w8 GEMM 都支持这种布局。
- **激活 + 量化融合的收益来源**：非融合时 `gelu_tanh_and_mul` 写出 M×d 的 BF16，量化 kernel 再读回；融合后中间张量不落 HBM，并少一次 launch。decode 小 M 主要省 launch 开销（作者微基准 M=1 时 11.5 → 7.9 µs），大 M 主要省带宽。
- **vLLM 的 custom op 选择**：`VLLM_COMPILE` + inductor 下默认 `custom_ops = ["none"]`，`CustomOp` 走 `forward_native`，由 Inductor 生成代码。ROCm 平台在 AITER linear 开启时默认加 `+quant_fp8`，但不加 `+gelu_and_mul`。另外 ROCm 上 native tanh-GELU 会退化为 exact GELU，所以启用 `+gelu_and_mul` 也会让激活回到模型定义的 tanh 形式。
- **fnuz 的 224 约定**：gfx942 的 `e4m3fnuz` 理论最大值是 240，但 vLLM 在 #30360、#31106 后统一用 224（`get_fp8_min_max()`）。@mawong-amd 在评论中解释：fnuz 与 e4m3fn 相同位模式的数值相差一半，用 224 截断加两倍 scale，fnuz 的量化结果与 e4m3fn 逐字节一致。AITER 的 `dynamic_per_token_scaled_quant` 则用 `opus::finfo<fp8_t>::max()`，在 gfx942 上是 240，因此 vLLM 自己的量化器与 AITER 量化器在 gfx942 上本来就用两套网格。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@shen-shanshan（上一轮 review，12-10）**：指出融合只在 `+gelu_and_mul` 下生效、基线也是非默认配置。作者确认，在描述中写明所需 flag，并补了“默认配置 main 对比 PR + custom ops”的数据（c1 −0.02%、c64 +0.97%、c256 +1.59%）。
- **@simondanielsson（12-10）**：① 建议 `RowWiseTorchFp8LinearKernel.input_quant_key()` 只按激活量化配置声明，不依赖 AITER——作者在 `6056a5e267` 中照做，并加了契约测试；② 询问是否默认启用 `gelu_and_mul`——作者保持 opt-in，理由是 `apply_config_platform_defaults` 会影响所有 ROCm 模型，改为在 online FP8 文档中写明启用方式；③ 提到 GSM8K 低分是“main 上已有的精度问题”，建议作为后续任务排查。
- **@mawong-amd（12-10）**：指出融合 kernel 用 `torch.finfo` 得到 240，而 vLLM 其他 FP8 激活路径用 `get_fp8_min_max()` 的 224；在 MI300X 上实测 240 时与非融合路径只有约 31% 字节一致、scale 差 6.7%，改成 224 后为 99.9% 和 1e-7；并指出旧测试的参考实现与 kernel 同源（同样用 240）、`rtol=0.14` 过宽。作者在 `6fdfb5a3ab` 中采纳全部建议。需要注意，@mawong-amd 的对比对象是 `QuantFP8.forward_cuda`（vLLM C++ 量化器），不是 AITER 量化器，见 §7 ⚠️。
- **@Fangzhou-Ai（12-09）**：质疑 GSM8K 0.26 太低。作者核对了评测配置（base 模型、raw completions、5-shot、256 token 上限），承认现有记录无法解释绝对分数，也没有 BF16 基线。
- **CI 修复**：#109815 上有两个 AMD 失败，作者在 `e944a8618f` 中修复（static-key 探测时访问不存在的 `quant_fp8`，以及 Dynamo 追踪时对 `QuantFP8` 的 bound method 做 `__func__` 内省）；`6056a5e267` 随后把这部分逻辑整体删除。
- 尚无 maintainer approve。PR 声明使用了 AI 辅助；描述解释了机制，数字都附有命令和原始输出。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| gfx942 + AITER 配置下，启用融合会把量化网格从 240 换成 224，当前 head 无端到端复测 | Medium | 见 §7 ⚠️【正确性】 |
| gfx950 上 AITER per-token GEMM 作为 consumer 无端到端验证 | Low | kernel 测试已在 MI355 CI 通过，布局与 AITER 量化器一致；见 §7 📝【测试】 |
| GSM8K 绝对分数偏低原因不明 | Low | reviewer 认为是 main 已有问题；见 §7 📝【测试】 |
| 文档/描述与当前代码不一致（“需要 AITER”“自动选择”） | Low | 见 §7 📝【注释/文档】 |
| 依赖 CustomOp 私有属性 `_forward_method` | Low | 见 §7 📝【可维护性】 |
| 大 d 下寄存器压力 | Low | 见 §7 📝【性能】 |
| 兼容性：CUDA / 其他平台 | Low | 注册在 `is_rocm()` 下；RowWiseTorch 只在 ROCm 上可用；LoRA 包装的 linear 通过 `requires_unquantized_input` 自动回退 |

---

## 7. Review 意见 (Findings)

### 上一轮意见处理情况

| 上一轮意见（head `515eced60b`） | 状态 | 核对结果 |
|------|------|------|
| ⚠️ 融合只在非默认 `+gelu_and_mul` 下生效，基线也是非默认配置 | 已解决 | `docs/features/quantization/online.md:72-82` 新增启用说明；描述加了“Required flags”一段和默认配置 main 的对比（c1 −0.02%、c64 +0.97%、c256 +1.59%，单次运行）。作者保持 opt-in 并给出理由，可以接受。描述中“Selection is automatic”一句仍未改，归入下面的文档 📝 |
| ⚠️ gfx950 上 AITER per-token GEMM 作为 consumer 无端到端验证 | 部分解决 → 降为 📝 | Buildkite #109913 的 `(MI355) Miscellaneous Kernels` 运行了新的 kernel 测试并通过（gfx950、OCP 448）；融合输出布局与 AITER 量化器输出相同。仍没有 gfx950 上的 serving 或 GSM8K |
| ⚠️ GSM8K 0.26 原因不明，无 BF16 基线 | 部分解决 → 降为 📝 | 作者核对了评测配置；@simondanielsson 认为是 main 上的已有问题，建议后续排查。仍无 BF16 基线或 `--log_samples` |
| 📝 与 AITER 量化不逐位一致，单测容差过宽 | 已解决（引出新问题） | 测试改为对比 `GeluAndMul.forward_cuda` + `QuantFP8.forward_cuda`，scale `rtol=2e-7`、字节一致率 ≥99.5%、最多差 1 个 code（`tests/kernels/test_fused_quant_activation.py:105-132`）。但参考实现是 vLLM C++ 量化器而不是 AITER 量化器，引出本轮的 ⚠️ |
| 📝 两处用 `_forward_method` 私有属性判断是否走 HIP | 部分解决 | `fp8/pytorch.py` 中的那处已随 `6056a5e267` 删除；`fused_act_quant.py:262-263` 仍在 |
| 📝 整行留在寄存器中，大 d 时可能溢出；注释“nothing is padded”不准确 | 未处理 | `gelu_tanh_mul_fp8_quant.py:56,98,109` 未改 |
| （其他 reviewer）MI300 fnuz FP8 范围应为 224 | 已解决 | 第 16 行改为 `get_fp8_min_max()`，已核对 |
| （其他 reviewer）`input_quant_key()` 不应依赖 AITER | 已解决 | `fp8/pytorch.py:166-169` 只看 `activation_quant_key`；契约测试已加，已核对 |

### 本轮意见汇总

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性 | — | 1 | — |
| 测试 | — | — | 2 |
| 注释/文档 | — | — | 1 |
| 可维护性 | — | — | 1 |
| 性能 | — | — | 1 |

---

**⚠️【正确性】gfx942 上文档推荐配置的非融合路径用 AITER 量化（240），融合路径用 224，启用融合会改变 `down_proj` 的量化网格；而所有端到端数据都是改动前测的** `[已验证]`（新）

- **问题**: `gelu_tanh_mul_fp8_quant.py:16` 现在用 `get_fp8_min_max()`，gfx942 上为 224，与 vLLM C++ 量化器和 `QuantFP8.forward_native` 一致。但文档和描述推荐的配置是 `VLLM_ROCM_USE_AITER=1` + `+quant_fp8`，此时 `QuantFP8.forward_hip`（`input_quant_fp8.py:143-156`）对连续的 per-token 输入调用 `rocm_aiter_ops.per_token_quant` → AITER `dynamic_per_token_scaled_quant`，后者的 scale 是 `absMax / opus::finfo<fp8_t>::max()`，gfx942 上为 240（核对的是容器内 aiter 0.1.29.post1 源码 `quant_kernels.cu` 与 `opus.hpp`；vLLM 当前 pin 的是 v0.1.31.post1。作者在 `096e743354` 中“对齐 AITER FP8 最大值”时用的也是 240，kernel 微基准中与 AITER 非融合一侧的正确性比对也是在 240 下通过的）。新测试的参考实现是 `QuantFP8.forward_cuda`（`tests/kernels/test_fused_quant_activation.py:111-113`），即 vLLM C++ 量化器，不是这个配置下真正被替换掉的 AITER 量化器。描述中说 224 是“vLLM's production activation range”，这只对非 AITER 路径成立。另外，GSM8K（`096e743354`）和两组吞吐（`096e743354`、`515eced60b`）都是在 240 下测的，当前 head 只有 kernel 级测试。
- **影响**: 在 gfx942 + AITER 上，启用 `+gelu_and_mul` 后，`down_proj` 输入的 scale 变为原来的 240/224 ≈ 1.07 倍，FP8 字节与原来的非融合路径大约只有 31% 一致（按 @mawong-amd 给出的 240 与 224 对比）。按 @mawong-amd 的分析，224 是 vLLM 的统一约定，反量化值差距在一个 FP8 步长以内，预计不会造成精度回退；但这只是推断，当前 head 没有端到端精度数据，PR 描述中的 GSM8K 结论也不能直接沿用。gfx950 两边都是 448，不受影响。
- **行动**: 建议作者在当前 head 上用同一套命令在 gfx942 上重跑一次 GSM8K（默认配置 main 对比 PR + custom ops），并在描述中写明：gfx942 + AITER 时启用融合会把这一层的量化范围从 AITER 的 240 改成 vLLM 的 224，与非 AITER 路径一致。AITER 量化器与 vLLM 量化器在 fnuz 上使用不同范围，这是 main 上已有的不一致，可以单独开 issue，不需要在本 PR 中解决。

**📝【测试】gfx950 上 AITER per-token GEMM 作为 consumer 仍没有端到端验证** `[已验证]`（上一轮 ⚠️，部分解决，降级）

- **问题**: `fp8/aiter.py` 中的 hipBMM / preshuffled / per-token 三个 AITER kernel 在 ROCm 候选顺序中排在 RowWiseTorch 前面，gfx950 上 shape 已调优时会直接消费融合输出。本轮 Buildkite #109913 的 `(MI355) Miscellaneous Kernels` 运行了新的 kernel 测试并通过，融合输出的布局（(M, d) 连续 FP8 + (M, 1) fp32 scale）也与 AITER 量化器一致，因此风险已经较低；但仍没有 gfx950 上的 serving 或 GSM8K。
- **行动**: 建议作者有 MI355X 机器时补一次 GSM8K main/PR 对比，并在日志中确认 `down_proj` 选中的 linear kernel；不阻塞合入。

**📝【测试】GSM8K 绝对分数 0.26 仍没有 BF16 基线** `[已验证]`（上一轮 ⚠️，部分解决，降级）

- **问题**: 作者已核对评测配置并撤回“模型小所以分数低”的解释；@simondanielsson 认为这是 main 上已有的精度问题，建议后续排查。目前仍没有 BF16 基线，也没有 `--log_samples`。
- **行动**: 建议作者或 reviewer 开一个跟踪 issue，用同一命令补一个 BF16 分数，确认是评测设置问题还是 FP8 量化本身的问题；本 PR 只需要证明 main 与 PR 之间没有回退。

**📝【注释/文档】文档与描述中有两处与当前代码不一致** `[已验证]`（新）

- **问题**: ① `docs/features/quantization/online.md:74` 写的是“The optimized path requires BF16 inputs, AITER, and a compatible per-token consumer”，但 `6056a5e267` 之后 `RowWiseTorchFp8LinearKernel` 不再依赖 AITER，producer 也是纯 Triton，`VLLM_ROCM_USE_AITER=0` 加 `+gelu_and_mul` 同样会走融合路径（该组合没有任何测试或测量）；② PR 描述 Modifications 一节仍写“Selection is automatic”，与 Result 一节的“`+gelu_and_mul` 需要显式启用”矛盾。
- **行动**: 建议作者把文档改成“推荐使用 AITER，但不是必需”，或说明非 AITER 组合未经测量；并把描述中的“Selection is automatic”改为“opt-in via `+gelu_and_mul`”。

**📝【可维护性】`fused_act_quant.py` 中仍通过 CustomOp 私有属性 `_forward_method` 判断是否走 HIP** `[已验证]`（上一轮 📝，部分解决）

- **问题**: `fused_act_quant.py:262-263` 使用 `getattr(act_fn._forward_method, "__func__", None) is type(act_fn).forward_hip`。`GeluAndMul` 不带 `compile_native`，`_forward_method` 是普通 bound method，目前在 Dynamo 下可以正常工作；但作者在 `e944a8618f` 中已经因为同一写法用在 `QuantFP8`（`compile_native=True`）上而遇到 AMD CI 失败。如果以后 `GeluAndMul` 改为 compile_native 或 IR op，这里会静默返回 False，融合悄悄失效。
- **行动**: 建议作者改用 `type(act_fn).enabled()` 这类公开接口，或像 `_uses_native_relu_squared` 那样加注释说明为什么这种写法在 Dynamo 下是安全的。

**📝【性能】整行留在寄存器中，大 d 时可能溢出寄存器** `[已验证]`（影响程度 `[推测]`，上一轮 📝，未处理）

- **问题**: 支持检查允许 `d` 最大 16384，kernel 每行一个 program、num_warps 固定 4（`gelu_tanh_mul_fp8_quant.py:109`），整行直到 absmax 算完才写回。微基准只测了 d=10240。`B1 = next_pow2(d − B0)`（第 98 行）在 d 不是两个 2 的幂之和时仍有填充，与第 56 行注释“nothing is padded”不符。
- **行动**: 建议作者对其他 Gemma 4 dense 配置的 d 测一下融合与非融合的 kernel 时间，必要时按 d 调整 num_warps 或收紧上限，并修正注释。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

上一轮的主要意见基本都已处理：默认配置的对比数据已补，启用方式写进了文档，FP8 契约不再依赖 AITER，FP8 范围改为 vLLM 统一的 224，测试改为对比 vLLM 的非融合量化器并收紧了容差；Buildkite #109913 全部通过，包括 MI355 上的新 kernel 测试。剩下的一个问题是：在文档推荐的 gfx942 + AITER 配置下，被替换掉的非融合量化器用的是 AITER 的 240，启用融合会改变 `down_proj` 的量化网格，而所有端到端数据都是这一改动之前测的。建议在当前 head 上补一次 GSM8K、并在描述中写明这一点后合入。

**CI 状态**: Buildkite #109913（`b16e86f512`，2026-12-10）：215 项通过、0 项失败，1 项跳过（CodeRabbit）；`buildkite/ci/pr` 为“passed and blocked”。AMD 相关的 MI250 / MI300 / MI355 步骤全部通过，其中 `(MI355) Miscellaneous Kernels` 运行了 `tests/kernels/test_fused_quant_activation.py`，`(MI300 DPX) Quantized Fusions` 运行了 `tests/fusion/`。本轮没有失败项，不需要与 main 对比。之前 #109815 的两个 AMD 失败已由 `e944a8618f` 修复。PR 的 merge-base 比本地 upstream/main（`f24e976403`）落后 19 个提交，GitHub 显示可合并。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fusion/gelu_tanh_mul_fp8_quant.py:16` — ⚠️ comment

```text
Switching to get_fp8_min_max() makes the fused path match vLLM's own quantizers, but in the configuration the docs recommend (VLLM_ROCM_USE_AITER=1 with +quant_fp8), the unfused path this replaces is QuantFP8.forward_hip -> AITER dynamic_per_token_scaled_quant, which divides by opus::finfo<fp8_t>::max(), i.e. 240 on gfx942. So on MI300/MI325, enabling +gelu_and_mul moves the down_proj input from a 240 grid to a 224 grid. The new test compares against QuantFP8.forward_cuda (the C++ quantizer), so it cannot see this, and the GSM8K and throughput results were all measured before this change. I agree 224 is the right convention, but could you rerun GSM8K on the current head on gfx942 and mention the grid change in the description? The AITER-vs-vLLM range mismatch on fnuz is pre-existing and could be tracked in a separate issue.
```

**C2** `docs/features/quantization/online.md:74` — 📝 nit

```text
After 6056a5e, RowWiseTorchFp8LinearKernel no longer depends on AITER and the producer is pure Triton, so VLLM_ROCM_USE_AITER=0 with +gelu_and_mul also takes the fused path. "requires ... AITER" is no longer accurate; consider "AITER is recommended (the measured path uses it)" or noting that the non-AITER combination is unmeasured. The Modifications section of the PR description also still says "Selection is automatic", which contradicts the opt-in note in Result.
```

**C3** `vllm/model_executor/layers/fusion/fused_act_quant.py:262-263` — 📝 nit

```text
This is the same bound-method __func__ introspection that e944a86 moved out of the traced path for QuantFP8 to fix the AMD CI failures. It works here today because GeluAndMul is built without compile_native, so _forward_method is a plain bound method, but it would silently disable the fusion if that ever changes. Consider using type(act_fn).enabled(), or adding a short comment explaining why this form is Dynamo-safe, similar to _uses_native_relu_squared.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the quick follow-ups. The FP8 contract is now AITER-independent, the kernel uses get_fp8_min_max(), the test now checks against vLLM's unfused quantizer with tight tolerances, the required flags are documented, and the default-config comparison is in. One ask before merge: on gfx942 with VLLM_ROCM_USE_AITER=1, the unfused path this fusion replaces quantizes with AITER's per-token kernel at 240, so enabling the fusion moves down_proj inputs from a 240 to a 224 grid, and all end-to-end numbers predate that change. Please rerun GSM8K on the current head and note the grid change in the description. Approve after that.
```
