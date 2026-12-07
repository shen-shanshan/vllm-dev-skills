---
pr: 71277
repo: vllm-project/vllm
head_sha: ad1ccb9fd428f297bdc6cb75de6675ede8511e1c
verdict: needs-work
reviewed_at: 2026-12-07T03:08:44Z
skill: vllm-rocm-pr-review
---

# PR #71277: [ROCm][Perf][MoE] Quantize to MXFP4 before the naive DP all-gather for AITER MoE

> **Author**: @llying-001 | **State**: OPEN | **Date**: 2026-12-02
> **Branch**: `llying/rocm-moe-mxfp4-dispatch-main` → `main` | **Labels**: rocm, ready, quantization, verified
> **Changes**: +390 -9 lines across 6 files | **ROCm 相关性**: 完全相关（AITER MXFP4 W4A4 fused MoE + naive DP dispatch，gfx950 专属，默认关闭）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

在 DP + naive all-gather / reduce-scatter MoE dispatch（不走 EP all2all kernel）下，每个 MoE 层都要先 all-gather 所有 DP rank 的 BF16 hidden states，再由 AITER 的 MXFP4 W4A4 fused MoE 自己把聚合后的行量化为 MXFP4（per 1x32）。本 PR 新增 opt-in 开关 `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`：在 gfx950、汇总 token 数落在 (128, 2048] 窗口内时，每个 rank 先用 AITER 的 `per_1x32` HIP 量化把本地行量化成 packed FP4 + e8m0 scale，把它们以 BF16 view 的形式 all-gather，再 view 回原 dtype 交给 AITER。因为量化是逐行的，"先量化再 gather"与"gather 后再量化"的字节相同，而 gather 的数据量从 2K 字节/token 降到 K/2 + K/32 字节/token（K=6144 时 12,288 → 3,264 B）。

## 2. 背景与动机 (Background & Motivation)

- MI355X 上 DP decode 时，naive dispatch 的 all-gather 处于每层的关键路径上；作者以 GLM-5.2-MXFP4（DP4 × TP1、MTP3）为目标场景。
- AITER fused MoE 已有一条"输入已是 fp4x2 + 给了 a1_scale 就跳过量化、只排序 scale"的分支（MoRI FP4 dispatch 已在用），所以 vLLM 侧只需在 prepare 阶段提前量化即可复用，无需新的 AITER kernel。
- 作者给出的收益：长上下文 decode step p50 −1.9% ~ −3.1%（3 轮，交换 GPU 半区）；1k/1k c128 ITL −3.2% ~ −3.8%、输出吞吐 +1.4% ~ +2.1%；GSM8K 与 MTP 接受长度不变。仅在 GLM-5.2-MXFP4 / gfx950 上验证，因此默认关闭。
- PR 与 #69616（在同一 `prepare` 中本地化 fused shared-expert id）存在合并顺序依赖，后合入者需保证该调用在 MXFP4 路径上也被执行。
- PR 描述声明使用了 AI（Claude）辅助编写代码、测试和描述，并运行了验证。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py` (+68 −4) | 新增 `_num_dispatched_tokens()`（从 `dp_metadata.local_sizes` 求和）与 `_use_mxfp4_dispatch()` 门控；`MoEPrepareAndFinalizeNaiveDPEPModular.prepare` 新增 MXFP4 分支：量化 → BF16 view → all-gather → view 回 fp4x2 / e8m0；新增实例属性 `mxfp4_dispatch` |
| `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` (+50 −5) | 新增 token 窗口常量 `(128, 2048]`、`use_mxfp4_dispatch()`、`quantize_mxfp4_for_dispatch()`；`AiterExperts.workspace_shapes` 在开关开启且 `hidden_dim == 2K` 时把输出宽度按 packed 输入还原 |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` (+9) | `FusedMoEKernelModularImpl.__init__` 在 ROCm 上仅当 experts 是 `AiterExperts` 时设置 `prepare_finalize.mxfp4_dispatch = True` |
| `vllm/_aiter_ops.py` (+11) | `_MOE_FP4_DISPATCH` 类变量 + `refresh_env_variables` 同步 + `is_fused_moe_fp4_dispatch_enabled()`（AITER MoE 开启 且 开关开启 且 gfx950） |
| `vllm/envs.py` (+10) | 注册 `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`（默认 False） |
| `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py`（新增 242 行） | CPU mock 测试（打包/回退/窗口/workspace 宽度/modular kernel 接线）+ 一个 gfx950 GPU 测试（先量化再拼接 == 拼接后量化） |

### 3.2 架构 / 流程图

`prepare()` 的路径选择：

```mermaid
flowchart TD
    A[prepare a1 BF16] --> B{mxfp4_dispatch<br/>即 experts 是 AiterExperts?}
    B -- 否 --> Z[原 BF16 路径<br/>_quantize_and_setup_dispatch]
    B -- 是 --> C{无 LoRA 且 ROCm 且<br/>defer_input_quant 且 use_mxfp4_w4a4<br/>且 a1 为 2-D BF16?}
    C -- 否 --> Z
    C -- 是 --> D{dp_metadata.local_sizes 可用?}
    D -- 否 --> Z
    D -- 是 --> E{开关开启 且 gfx950 且<br/>hidden % 64 == 0 且<br/>128 < sum local_sizes <= 2048?}
    E -- 否 --> Z
    E -- 是 --> F[per_1x32 HIP 量化<br/>q: M x K/2 fp4x2, s: M x K/32 e8m0]
    F --> G[q, s 以 BF16 view 交给 all_gatherv]
    G --> H[view 回 fp4x2 / e8m0]
    H --> I[AiterExperts → rocm_aiter_fused_experts<br/>hidden_size *= 2, a1q_scale 透传]
    Z --> J[all_gatherv BF16]
    J --> K[AITER 在 kernel 内对聚合行量化]
```

数据流对比（每个 MoE 层）：

```mermaid
sequenceDiagram
    participant R as 每个 DP rank
    participant AG as all_gatherv (DP group)
    participant AI as AITER fused_moe (MXFP4 W4A4)
    Note over R,AI: 开关关闭 / 窗口外
    R->>AG: BF16 [m, K]（2K B/token）
    AG->>AI: BF16 [M, K]
    AI->>AI: fused_dynamic_mxfp4_quant_moe_sort
    Note over R,AI: 开关开启且在窗口内
    R->>R: per_1x32 量化（shuffle=False）
    R->>AG: fp4x2 [m, K/2] + e8m0 [m, K/32]（BF16 view）
    AG->>AI: fp4x2 [M, K/2] + e8m0 [M, K/32]
    AI->>AI: 跳过量化，仅 mxfp4_moe_sort_fwd 排序 scale
```

### 3.3 关键实现细节

- **跨 rank 一致性**：窗口判断只用所有 rank 都相同的值（`sum(dp_metadata.local_sizes)`、hidden 宽度），保证每个 rank 走同一路径，否则 all-gather 的张量形状会不一致。`local_sizes` 只在 `moe_runner._sequence_parallel_context` 里由 `sp_local_sizes` 设置，与 `AgRsAll2AllManager._get_sizes` 使用的是同一份尺寸，求和即为 AITER 看到的 M。
- **BF16 view 搬运**：packed FP4（K/2 字节）与 e8m0 scale（K/32 字节）都以 BF16 view 传给现有的 `all_gatherv`，因此要求 `K % 64 == 0`（scale 字节数为偶数）。
- **scale 截断**：`quantize_mxfp4_for_dispatch` 对 scale 做 `[:M].contiguous()`，防止 AITER 返回补齐后的 scale 行。
- **workspace 输出宽度**：`AiterExperts.workspace_shapes` 之前只对 MoRI 把 `K` 翻倍；现在在开关开启且 `moe_config.hidden_dim == 2K` 时同样翻倍。
- **专家门控**：`modular_kernel` 仅为 `AiterExperts` 打开 `mxfp4_dispatch`，其他 MXFP4 experts（如 Triton/CK monolithic）继续收 BF16。`_use_mxfp4_dispatch` 再要求 `defer_input_quant` 与 `use_mxfp4_w4a4`，所以 FP8/INT4/W4A16 的 AITER 子类不会误入。
- **AITER 侧复用**：`rocm_aiter_fused_experts` 原有的 `hidden_states.dtype == torch.float4_e2m1fn_x2 → hidden_size *= 2` 分支（MoRI 引入）直接复用；`a1q_scale` 透传为 AITER 的 `a1_scale`。
- **AITER 符号**：`aiter.get_hip_quant(QuantType.per_1x32)(x, shuffle=False)` 在镜像所 pin 的 AITER v0.1.29.post1 中存在，签名匹配；与 `prepare_finalize/mori.py` 的 FP4 dispatch 写法一致。

## 4. 涉及的技术原理 (Technical Principles)

- **naive DP/EP MoE dispatch**：DP 的 attention 各算各的 token，到 MoE 层时通过 all-gather 把所有 rank 的 token 汇总，每个 rank 用（TP 或 EP 切分的）专家处理全量 token，再 reduce-scatter 回去。gather 的数据量与 hidden 宽度 × dtype 字节数成正比，decode 时这次通信每层都在关键路径上。
- **MXFP4（OCP MX）**：每 32 个元素共享一个 e8m0（纯指数）scale，元素为 E2M1 4-bit，两个元素打包进一个字节（`float4_e2m1fn_x2`）。由于 scale 只依赖同一行内的 32 元素分组，量化是"逐行独立"的，这正是"先量化再 gather"等价的数学前提。
- **AITER 2-stage fused MoE 的 kernel 选择**：AITER 按 `nextPow2(M)` 作为 token 桶，在模型专属 tuned CSV（`configs/model_configs/*_tuned_fmoe.csv`）中按 `(cu_num, token, model_dim, inter_dim, expert, topk, ...)` 查找 stage1/stage2 kernel；查不到则用默认启发式（per_1x32 时 block_m 取 32/64/128）。部分 a4w4 kernel 是 "inline-quant"（名字带 `_f16in`，block_m 16），直接读取 BF16 输入，不能接收预量化的 FP4。
- **CUDA graph 与 Python 分支**：窗口判断是 host 侧 Python 分支，在 FULL_DECODE_ONLY 捕获时按（DP 对齐后的）batch 尺寸固定下来；由于 DP 下各 rank 被 pad 到相同尺寸，`sum(local_sizes)` 对同一 graph 尺寸是确定的。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有实质性的人工 review 评论：只有 github-actions 欢迎信息、作者自己触发的 `/ci run` / `/ci retry`，以及 claude[bot] 的"fork PR 不自动 review"提示。
- CI（Buildkite #108034，head `ad1ccb9fd4`）：307 pass / 4 fail / 1 skipping。失败项为 `(H100) Fusion E2E TP2 Quick`、`(H100) V1 Attention`、`Check every test ran` 以及汇总的 `buildkite/ci/pr`；AMD MI300/MI355 的作业全部通过。失败原因见 §7 的 CI 备注。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| token 窗口与 AITER 实际 kernel 选择不一致 | Medium | 见 §7 ⚠️【正确性/性能】token 窗口 |
| GPU 等价性测试不对照 AITER 自身的量化，且不在 AMD CI 中运行 | Medium | 见 §7 ⚠️【测试】 |
| 性能收益小（2–4%），且 c64 吞吐两轮都下降 | Medium | 见 §7 ⚠️【性能】 |
| 仅在 GLM-5.2 DP4（无 EP）验证，开关描述却是通用的 | Low | 默认关闭，影响面受控；合并在窗口 finding 的行动项中 |
| `workspace_shapes` 用 `hidden_dim == 2K` 隐式推断 packed 输入 | Low | 见 §7 📝【可维护性】 |
| 与 #69616 的合并顺序耦合 | Low | 作者已在描述中说明 |
| 默认关闭，对 CUDA / 其他 ROCm 路径无行为变化 | Low | 所有新分支都受 `is_rocm()` + 开关 + gfx950 门控 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性/性能 | — | 1 | — |
| 测试 | — | 1 | — |
| 性能 | — | 1 | — |
| 可维护性 | — | — | 1 |
| CI | — | — | 1 |

---

**⚠️【正确性/性能】token 窗口 (128, 2048] 是按 GLM-5.2 的 tuned 配置写死的，与 AITER 实际选中的 kernel 不绑定** `[已验证]`

- **问题**: `rocm_aiter_moe.py:107-113` 的注释和常量假设"≤128 token 用读 BF16 的 block_m 16 kernel，256–2048 用可接收预量化 FP4 的 block_m ≥ 32 kernel"。这只对 GLM-5 的形状成立。AITER v0.1.29.post1（Dockerfile.rocm_base 所 pin 的版本，也是 PR 的验证版本）自带的 tuned CSV 在 gfx950（cu_num 256）上，窗口内仍有多个 inline-quant 的 block_m 16 a4w4 行：`kimik2_fp4_tuned_fmoe.csv`（7168/512/384/8，token 256 → `flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt`）、`glm53_fp4`（4096/2048/288/8，token 256）、`glm53flash_fp4`（token 256/512）、`dsv41_fp4`（5120/640/384/6，token 256/512）、`kimik3_a4w4`（token 512）。反过来，GLM-5 在 inter 2048 时 token 128 选的是 bm32 的 afp4 kernel，下界本来也可以更低。AITER `fused_moe.py` 遇到非 BF16 输入的 inline-quant 配置时会拒绝（"inline GEMM1 reads BF16 and cannot accept … input"），打 warning 并回退默认启发式；其源码注释还写明，把预量化 FP4 交给 block_m 16 kernel 会触发 illegal address，所以目前的安全性完全依赖 AITER 侧这道拒绝检查。
- **影响**: 在 Kimi-K2 / GLM-5.3 等 MXFP4 W4A4 模型上开启开关，部署方式与 PR 验证一致（DP 无 `--enable-expert-parallel`，即不传 expert_mask），汇总 token 落在 129–256（或 512）桶时，会丢掉该桶专门 tune 的 kernel，换成未 tune 的默认 kernel，"省通信"可能变成净回退。以后 AITER 升级改动 tuned 行或拒绝逻辑时，这里会静默变慢，最坏情况下会出错。
- **行动**: 建议作者让资格判断跟随 AITER 实际解析出的配置（例如查询该 `(M 桶, model_dim, inter_dim, E, topk)` 的 block_m 或 inline-quant 属性，或请 AITER 暴露一个"是否接受预量化 FP4"的辅助函数）；如果做不到，至少把窗口限定在已验证的形状上，并在注释和 `envs.py` 的开关说明中写明"仅在 GLM-5.2 / gfx950 / DP 无 EP 上验证，窗口来自其 tuned 配置"。

**⚠️【测试】gfx950 GPU 测试只验证量化函数自身的逐行性，没有对照 AITER 的 kernel 内量化，且没有任何 AMD CI 作业运行该文件** `[已验证]`

- **问题**: `test_quantize_before_gather_matches_after`（测试文件 218-242 行）比较的是 `quantize_mxfp4_for_dispatch(cat(parts))` 和 `cat(quantize_mxfp4_for_dispatch(p))`，两边是同一个函数，只能证明逐行独立，证明不了 PR 的核心正确性声明：预量化字节 == AITER `fused_dynamic_mxfp4_quant_moe_sort` 在 kernel 内产生的字节。这个对比只在 PR 描述的离线 Numerics 中做过。另外，`test_areas/kernels.yaml` 中 AMD 侧 `(MI300 DPX) MoE Kernels` 只跑 `test_deepep_moe.py`，`(MI355 DPX) FP4 and INT4 MoE Kernels` 只跑 `test_ocp_mx_moe.py::test_rocm_mxfp4_moe_oracle` 和 `test_flydsl_moe.py`，所以这个 GPU 测试在 CI 中哪里都不会执行（CUDA L4 作业上会被 skip）。
- **影响**: AITER 升级时如果 kernel 内量化的舍入或 scale 规则变了（或 `per_1x32` HIP 量化的默认值变了），两条路径会出现分歧，造成静默数值偏差，而 CI 不会报警。CPU mock 测试也替换掉了量化与通信，同样覆盖不到。
- **行动**: 建议作者补一个 gfx950 端到端测试：对同一组 BF16 输入与路由，分别以 BF16 输入和预量化 FP4 + scale 调用 `rocm_aiter_fused_experts`（形状取窗口内，如 M=256、K=6144、E=257、topk=9），断言输出一致；并把该文件加入 `(MI355 DPX) FP4 and INT4 MoE Kernels` 的命令列表。

**⚠️【性能】收益幅度小，c64 吞吐两轮均下降，原因未用数据证实** `[已验证]`

- **问题**: PR 描述的 1k/1k 表中，c64 的输出吞吐两轮都下降（1536 → 1507、1539 → 1507，约 −1.9% / −2.1%），作者归因于 MTP 在随机 prompt 上的接受率波动，但没有给出这两组运行各自的接受长度。1k/1k 只报了 ITL p50，没有 p90。所有数字都只来自 PR 描述的表格，没有附原始日志。
- **影响**: c64 正好在窗口内（约 256 token/step），如果下降是真实的，说明在中等并发下开关不能稳定带来收益，和"仅通信量下降"的机制解释对不上。
- **行动**: 建议作者补充 c64 两组运行各自的 MTP 接受长度（或关闭 MTP 重跑 c64），并补充 ITL p90，以确认吞吐下降与开关无关。

**📝【可维护性】`workspace_shapes` 通过 `hidden_dim == 2K` 隐式推断 packed 输入** `[已验证]`

- **问题**: `rocm_aiter_moe.py:630-637` 在开关开启时用 `self.moe_config.hidden_dim == K * 2` 判断输入是否为 packed FP4，而不是依据 prepare 的实际决定。目前这个判断是对的：ROCm 上 `moe_runner._maybe_pad_hidden_states` 总会把激活 pad 到 `hidden_dim`（`skip_forward_padding` 只对 CUDA 的 FlashInfer TRT-LLM MXFP4 生效），BF16 路径的 K 永远等于 `hidden_dim`。但这是跨文件的隐式约定。
- **行动**: 建议作者加一行注释说明这个约定（ROCm 激活总是 pad 到 `hidden_dim`），或者由 prepare 把"本次是否 packed"显式传给 experts。

**📝【CI】3 个失败作业需要归因** `[推测]`

- **问题**: `(H100) Fusion E2E TP2 Quick`、`(H100) V1 Attention`、`Check every test ran` 失败。本 PR 的新分支都受 `current_platform.is_rocm()` 与开关门控，CUDA 上唯一的变化是 `naive_dp_ep.py` 多了一个模块级 import，因此两个 H100 失败大概率与本 PR 无关。Buildkite 日志无法公开读取，`Check every test ran` 是否和新增测试文件的 CI 归属有关，无法静态确认。
- **行动**: 建议 review 时追问作者：这 3 个作业在同一时间窗口的 main 上是否也失败，以及 `Check every test ran` 的具体报错。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

思路正确、实现克制：逐行量化保证了先量化再 gather 与后量化字节一致，门控只用各 rank 共享的值，路径默认关闭，并复用了 MoRI 已验证的 AITER 预量化分支。合入前希望作者：让 token 窗口跟随 AITER 实际选中的 kernel（或至少把开关的已验证范围写清楚），并补一个对照 AITER 自身量化、且真正在 MI355 CI 上运行的 GPU 测试。c64 吞吐下降也需要数据澄清。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py:107-129` — ⚠️ comment

```text
The (128, 2048] window encodes GLM-5.2's AITER tuning rather than AITER's actual kernel choice. The tuned CSVs shipped with AITER v0.1.29.post1 still pick inline-quant block_m 16 a4w4 kernels (`_f16in`, BF16-only) inside this window on gfx950, e.g. kimik2_fp4 (7168/512/384/8) at token 256, glm53_fp4 at 256, dsv41_fp4 at 256/512. For FP4 input, AITER rejects those rows with a warning and falls back to its untuned default heuristic, so on those models the switch can turn into a net slowdown, and safety relies on that AITER-side guard (its source notes that pre-quantized FP4 fed to the block_m 16 kernel faults). Could you derive eligibility from AITER's resolved config (block_m / inline-quant for this M bucket and shape), or at least restrict the window to validated shapes and say in the comment and the env-var doc that it was validated only on GLM-5.2 / gfx950?
```

**C2** `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py:218-242` — ⚠️ comment

```text
This GPU test compares `quantize_mxfp4_for_dispatch` with itself (before vs after concatenation), so it only proves row independence. It does not check the PR's key claim, which is that the pre-quantized bytes match what AITER's in-kernel `fused_dynamic_mxfp4_quant_moe_sort` produces. Also, no AMD CI step runs this file: the MI300 MoE Kernels mirror only runs test_deepep_moe.py, and the MI355 FP4/INT4 step lists specific files. Could you add a gfx950 test that calls `rocm_aiter_fused_experts` with BF16 input and with pre-quantized FP4 + scales for an in-window shape (e.g. M=256, K=6144, E=257, topk=9) and asserts equal outputs, and add the file to the MI355 FP4 and INT4 MoE Kernels step?
```

**C3** `vllm/envs.py:1509-1517` — ⚠️ comment

```text
In the 1k/1k table, output throughput at concurrency 64 drops in both rounds (1536 -> 1507, 1539 -> 1507), and c64 is inside the window (~256 tokens/step). The description attributes this to MTP acceptance on random prompts, but it does not report the acceptance length for those runs. Could you share the per-arm acceptance length for the c64 runs (or rerun c64 without MTP) and add ITL p90 for 1k/1k? That would show whether the switch is a consistent win at moderate concurrency. It would also help to mention the validated scope (GLM-5.2, DP without EP, gfx950) in this env-var comment.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the clear write-up. Quantizing per row before the naive DP all-gather is sound, it reuses the same per-1x32 quantizer MoRI already uses, and every rank takes the same path. Before merging I'd ask for two things. The 129-2048 token window is tuned to GLM-5.2, and AITER's shipped tuned configs pick BF16-only block_m 16 kernels inside it for other MXFP4 models (Kimi-K2, GLM-5.3). Please tie eligibility to AITER's resolved kernel or document the validated scope. Also add a GPU test against AITER's own fused quantization and run it on MI355 CI. Changes requested.
```
