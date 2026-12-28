---
pr: 75400
repo: vllm-project/vllm
head_sha: f37d9c94f5149cffa52f7ed0483c3b62652dc97e
verdict: needs-work
reviewed_at: 2026-12-28T07:26:04Z
skill: vllm-rocm-pr-review
---

# PR #75400: [Model][ROCm] Mistral5 nemochonk gfx950

> **Author**: @jamesETsmith | **State**: OPEN | **Date**: 2026-12-18
> **Branch**: `mistral5-nemochonk-gfx950` → `main` | **Labels**: documentation, rocm, …
> **Changes**: +5551 -75 lines across 36 files | **ROCm 相关性**: 完全相关（新增 `vllm/models/mistral/mistral5/amd/`、ROCm MXFP4 experts backend、ROCm router 与 indexer kernel）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `f37d9c94f5` 是 CI bot 把 main 合入分支后的 merge commit（merge base `16c850a33f`）；作者最后一个功能提交是 `7011b88324`，也就是 PR 描述中验证数据对应的提交。merge base 之后，main 上与本 PR 相关的改动只有 #71466（给 Mistral Large 4 的 indexer cache 加 `parallel_group`），它没有改到 Mistral 5 的文件。

---

## 1. 总结 (Summary)

#75326 已在 NVIDIA 上支持 Mistral 5 NemoChonk Flash（422B-A24B）和 Nano（95B-A7B）。本 PR 为 MI350X/MI355X（gfx950）新增一套独立的 AMD 实现，放在 `vllm/models/mistral/mistral5/amd/`，包括 Gated DeltaProduct（GDP）线性注意力、sparse MQA 及其 FP8 indexer、MTP draft，以及 packed MXFP4 routed experts。共享层的改动有两处：在 MXFP4 oracle 中注册新的 `RocmTritonMxfp4Mxfp8Experts` backend（MXFP4 权重 × MXFP8 激活，GEMM1 epilogue 融合 clamped ReLU²）；ROCm flat sigmoid top-k router 增加两个参数，`bias_on_logits` 和 `is_padding`。`mistral5/__init__.py` 在 ROCm 上统一走 `amd` 实现，`verify_device` 拒绝非 gfx950 设备，也拒绝 PP、DCP、KV connector 和 dense attention 层。作者在 MI355X 上的结果：Flash TP4 的 GSM8K 为 97.65%、GPQA Diamond 为 91.73%；Nano TP2 分别为 97.42% 和 90.47%；单元测试 156 passed。

## 2. 背景与动机 (Background & Motivation)

- Mistral 5 的结构是 GDP 线性注意力层和 DSA（sparse MQA + FP8 indexer）层交替排列，MoE 有 512 个专家、top-10、non-gated clamped ReLU²，routed experts 是 MXFP4 checkpoint。NVIDIA 实现依赖 FlashInfer/CUTLASS 的 MXFP4 kernel 和 SM100 专用路径，ROCm 无法直接复用。
- 作者选择把 AMD 与 NVIDIA 实现分开，以隔离两边的 kernel dispatch 和编译行为，同时复用 FLA 原语、共享的 ROCm sparse indexer 和 MXFP4 oracle。
- PR 历经多轮 review。主要变化有：experts 迁移到共享的 `rocm_triton_mxfp4_moe.py`；加载流程改为复用 `Mxfp4MoEMethod`；router 改为使用共享 Triton kernel；oracle 改为通过 priority list 选 backend；DCP 相关改动被移出本 PR。
- 同期的 #75856（@tao12345666333）走另一条路：直接放开 `nvidia/` 实现中 CUDA-only 的判断，在 gfx942（MI300X）上跑起了 Nano，GSM8K 为 0.9712。两个 PR 都修改了同一个 recipe 文件和 `platforms/rocm.py`。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 说明 |
|------|------|------|
| 模型入口 / 平台 | `mistral5/__init__.py`、`models/config.py`、`platforms/rocm.py`、`quant_config.py`、`config/compilation.py` | ROCm 上懒加载 `amd.*`；`verify_device` 设备与并行配置门禁；`supported_quantization` 加入 `mistral5`；ROCm 上 routed experts 改用 `MistralMxfp4Mxfp8MoEMethod`；新增 splitting op `mistral5_amd_gdp_attention` |
| AMD 模型（新增 11 个文件，约 3.6K 行） | `amd/model.py`、`mtp.py`、`gdp.py`、`indexer.py`、`sparse_mqa*.py`、`moe.py`、`mlp.py`、`mxfp4_routed_experts.py`、`wide_residual.py` | 完整的 gfx950 模型与 draft；checkpoint 加载时检查 expert 分片是否完整；MTP 纯文本场景下的 embedding 稳定地址 buffer |
| MoE experts | `fused_moe/experts/rocm_triton_mxfp4_moe.py`（新增） | 两次 `tl.dot_scaled(e4m3 × e2m1)` 分组 GEMM；GEMM1 epilogue 中做 tanh clamp + ReLU²，保留两次 BF16 舍入；GEMM2 中乘 router weight，再由 FP32 reduce 写入 BF16 输出 |
| MoE oracle | `fused_moe/oracle/mxfp4.py` | 新增 `ROCM_TRITON_MXFP4_MXFP8` 枚举；ROCm priority list 和 `triton` 别名都把它放在首位；新增 `require_native_activation` |
| Router | `fused_moe/router/rocm_sigmoid_bias_flat_topk.py` | 新增 `BIAS_ON_LOGITS`（bias 加在 logit 上，NaN 视为 -inf）和 `HAS_PADDING`（padding 行输出 id=-1、weight=0） |
| 共享 indexer | `v1/attention/ops/rocm_aiter_mla_sparse.py` | decode logits kernel 的 `row` 提升为 int64 |
| 测试 | `tests/models/mistral/mistral5/amd/*`（4 个新文件）、`test_mistral5.py`、`test_initialization.py`、`test_dcp_indexer_rocm.py`、`modular_kernel_tools/*` | GDP、sparse MQA、router、MoE 参考实现、MTP 图重放；mk harness 支持 MXFP4/MXFP8 + clamp limit |
| CI / recipe / 文档 | `models_basic.yaml`、两个 recipe、`moe_kernel_features.md` | MI355 Mistral step 增加 `fused_moe/` 和初始化测试；recipe 标注 mi350x/mi355x 为 supported |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[加载 Mistral5ForConditionalGeneration] --> B{current_platform.is_rocm?}
    B -- 否 --> N[nvidia/model.py]
    B -- 是 --> C[models/config.py: verify_device]
    C --> D{on_gfx950?}
    D -- 否 --> X[NotImplementedError<br/>gfx942 / RDNA4 均被拒绝]
    D -- 是 --> E{PP / DCP / KV connector / dense 层?}
    E -- 有 --> X2[NotImplementedError]
    E -- 无 --> F[amd/model.py]
    F --> G[MistralMxfp4Mxfp8MoEMethod]
    G --> H[select_mxfp4_moe_backend<br/>require_native_activation=True]
    H --> I[RocmTritonMxfp4Mxfp8Experts]
```

```mermaid
flowchart LR
    X[BF16 hidden] --> Q1[mxfp8_e4m3_quantize]
    Q1 --> G1[GEMM1 dot_scaled<br/>e4m3 × e2m1]
    G1 --> EP[epilogue: bf16 → tanh clamp → bf16 → ReLU²]
    EP --> Q2[mxfp8_e4m3_quantize]
    Q2 --> G2[GEMM2 dot_scaled<br/>× router weight, route<0 置 0]
    G2 --> R[_reduce_expert_output<br/>FP32 求和 top-k → BF16]
```

### 3.3 关键实现细节

- **experts kernel**：
  - `moe_align_block_size` 先把 `topk_ids.clamp_min(0)` 的结果分桶，padding 路由会落到 expert 0，由 GEMM2 显式置零。
  - `block_m` 的取值：tokens ≤ 64 或开启 batch-invariant 时为 16，否则为 32。
  - `NUM_ROUTES` 设为 `do_not_specialize`，避免服务过程中重新编译。
  - workspace2 按 BF16 申请，按 FP32 view 使用。
  - `_validate_pair` 要求权重和 scale 是连续的 uint8，形状为 `(E, N, K/2)` 和 `(E, N, K/32)`。
- **oracle**：
  - `require_native_activation=True` 时，拒绝把激活 override 成其他量化格式，也剔除 EMULATION 和激活 key 不匹配的 backend。
  - 对 `ROCM_TRITON_MXFP4_MXFP8` 不对 hidden/intermediate 做 round-up。
- **router**：
  - `bias_on_logits=True` 时，选 top-k 用 `x + b`，权重仍用不带 bias 的 sigmoid。
  - `is_padding` 行输出 `id=-1, w=0`。
  - 默认参数下的行为与原来一致，所以 `_aiter_ops.py` 中的现有调用方不受影响。
- **加载**：
  - `check_packed_expert_load` 在每次 `load_weights` 期间，为 4 个 packed 参数记录已加载的 expert id，结束时如果有缺失就报错。
  - `_checked_weight_loader` 在 TP 切分前先校验 dtype 和形状。
- **MTP**：
  - 纯文本 target 时，speculator 传入的 `inputs_embeds=None`。此时把 embedding 拷进一个按 `max_num_batched_tokens` 预分配的持久 buffer，保证 piecewise graph 重放时地址不变（回应了 okorzh-amd 的意见）。
  - 用非 donating 的 `fused_add_rms_norm` 保留 Nano latent shortcut 所需的原始 residual。

## 4. 涉及的技术原理 (Technical Principles)

- **MX 微缩放格式（OCP MX）**：每 32 个元素共享一个 E8M0 指数 scale。MXFP4 是 E2M1，每字节放两个值；MXFP8 是 E4M3（gfx950 为 OCP e4m3fn，最大值 448）。gfx950 的 `v_mfma_scale_*` 指令直接接收 scale，在 Triton 中通过 `tl.dot_scaled` 使用。gfx942 没有这类指令，所以这个 backend 只支持 gfx950。
- **non-gated clamped ReLU²**：`act = relu(L·tanh(x/L))²`。没有 gate×up 乘法，所以 w13 只有 N=I 一份，不是 2I。PR 在 epilogue 中保留 GEMM 输出和 clamp 之后两次 BF16 舍入，使结果与 eager 参考 bit 对齐。
- **DSA / sparse MQA + FP8 indexer**：indexer 用 FP8 K cache 给历史 token 打分，选出 top-2048 个位置，attention 只在这些位置上做 MQA。上下文为 1M 时，logits 的 stride × 行数会超出 int32，所以要把偏移提升为 int64。
- **Gated DeltaProduct（GDP）**：线性注意力的一种变体，prefill 走 FLA 的 chunked kernel，decode 走递推 state。它以 custom op 的形式注册为 splitting op，所以 piecewise CUDA graph 会在这里切开。
- **piecewise CUDA graph 地址稳定性**：`CUDAGraphWrapper` 不会拷贝输入。图外新分配的 tensor 在重放时会读到捕获时的旧地址，所以 MTP 纯文本路径需要持久 buffer。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@akii96**：
  - 指出 `BIAS_ON_LOGITS` 路径下 NaN 会抢到 top-k 槽位，已在 MI355X 上复现。作者改为把 NaN 映射成 -inf，并补了回归测试。
  - 指出 mk harness 没有传 `activation_clamped_relu2_limit`，作者已修复。
- **@simondanielsson**：
  - 建议复用 #75064 或 `Mxfp8NativeTritonExperts`。作者认为两者的 MoE 不同（MXFP8 + SwiGLU，或面向 gfx1250），坚持保留独立的 packed MXFP4 backend。
  - 建议 oracle 改用 priority list，作者已采纳。
  - 指出 DCP 改动不必放在本 PR，作者已移出。
  - 提醒 #75718（MTP residual），作者认为已经保留了 pre-attention residual，不需要这个修复。
- **@okorzh-amd**：
  - 发现 MTP 纯文本路径的 piecewise graph 地址问题，已修复。
  - 发现 `NUM_ROUTES` 特化会导致服务中编译，已加 `do_not_specialize`。
  - 发现 #75716 改名后会有 4 处静默失效，已修复。
  - 指出评分运行没有覆盖超过 2048 token 的 prefill top-k，作者已补 32K/128K NIAH。
  - 要求在 rebase 后的 head 上重跑 GSM8K 和测试，作者已更新 PR 描述。
- **@tao12345666333**：在 #75856 中提供 gfx942 的独立数据，并说明 gfx942 上 AITER 的 `fp8_mqa_logits` 不支持 4 个 head，只能走 Triton indexer。这与本 PR 的 gfx950-only 门禁直接相关，见 §7 第 1 条。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 与 #75856 的平台路由冲突 | Medium | 见 §7「ROCm 一律路由到 amd/ 且只放行 gfx950」 |
| 部分权重 reload 会报错 | Medium | 见 §7「每次 load_weights 都要求收齐所有 expert 分片」 |
| 共享 oracle 的 ROCm 优先级变化 | Low | 新 backend 在所有 ROCm MXFP4 模型的候选列表中排第一，但只在 MXFP8 激活 + clamped ReLU² 时满足条件；GPT-OSS 等模型会被激活 key 过滤掉 |
| 共享 router kernel | Low | 新参数默认关闭，`_aiter_ops.py` 中的现有调用方行为不变 |
| 1M 上下文的数值正确性 | Low | int64 偏移已覆盖 indexer 和 sparse MQA；NIAH 的 32K/128K 有个别 miss，作者解释为评分规则和不可复现的单次失败 |
| 测试覆盖 | Low | AMD 单测比较全面；MI355 Mistral step 在本 head 上通过；真实权重的 serving 不在 CI 中 |
| 可维护性 | Medium | AMD 与 NVIDIA 各有约 3.6K 行实现，后续 NVIDIA 修复需要人工同步（例如 #75718 这类修复） |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【兼容性】 | 1 |
| 【正确性】 | 1 |
| 【性能】 | 2 |
| 【测试】 | 1 |
| 【设计】 | 1 |

> 本 PR 整体质量较高。前几轮 review 的意见（NaN 路由、MTP 地址、NUM_ROUTES 特化、int64 偏移、改名残留）都已在本 head 上修复。FP8 常量与 gfx950 OCP e4m3fn 一致（448、`float8_e4m3fn`）；custom op 已注册，GDP op 已加入 splitting ops；EP 被 `_supports_parallel_config` 拒绝，所以 expert 分片检查中 global/local id 不一致的问题不会触发。AMD 侧 CI（含 (MI355) Mistral Large 4、FusedMoE、Quantized MoE、Batch Invariance）在本 head 上全部通过。

**⚠️【兼容性】ROCm 一律路由到 `amd/`，且只放行 gfx950，与 #75856 的 gfx942 路径冲突** `[已验证]`
- **问题**：
  - `vllm/models/mistral/mistral5/__init__.py:27` 在任何 ROCm 设备上都选 `amd` 实现。
  - `vllm/models/mistral/mistral5/amd/__init__.py:14-15` 的 `verify_device` 对非 gfx950 直接抛 `NotImplementedError`，由 `models/config.py` 在 ROCm 上无条件调用。
  - `quant_config.py` 在 ROCm 上也固定使用 `MistralMxfp4Mxfp8MoEMethod`。
  - #75856 正是通过 `nvidia/` 实现在 gfx942 上跑通 Nano（GSM8K 0.9712）。两者无论谁先合入，后合入的一方都会让 gfx942 在配置校验时失败，并且只会在 MI300X 上表现出来。
- **影响**：两个 PR 都合入后，MI300X 用户无法启动 Mistral 5。#75856 给 recipe 加的 `mi300x: supported` 也会随之失效。
- **行动**：建议作者与 #75856 协调，二选一：(a) 只在 gfx950 上路由到 `amd/`，其余 ROCm 设备回落到 `nvidia/`，同时把 `verify_device` 和 `quant_config` 的判断改为按架构分支；(b) 明确 gfx942 不在支持范围内，并在 #75856 中说明。在 PR 描述中写明合并顺序。

**⚠️【正确性】每次 `load_weights` 都要求收齐所有 expert 分片，部分 reload 会直接失败** `[已验证]`（代码路径，未实测）
- **问题**：
  - `vllm/models/mistral/mistral5/amd/mxfp4_routed_experts.py:22-47` 的 `check_packed_expert_load` 包住了 `amd/model.py:690-696` 和 `amd/mtp.py:445-446` 中的每次 `load_weights` 调用。
  - 退出时，4 个 packed 参数中只要有一个没收到全部 E 个 expert 分片，就抛 `ValueError("Incomplete Mistral 5 experts")`。
  - `reload_weights(..., is_checkpoint_format=True)`（`model_loader/reload/inplace.py:149`）会对调用方传入的迭代器直接调用一次 `model.load_weights`。RL 权重同步按 bucket 分批推送，或者只更新 attention/dense 权重时，这一次调用里 expert 是不全的。
  - NVIDIA 实现没有这个检查，这是 AMD 专有的行为差异。仓库中也没有单测覆盖这个报错路径，PR 描述里只有手工验证。
- **影响**：在 ROCm 上用 Mistral 5 做部分或分批的权重热更新时，会直接报错。完整 checkpoint 的 reload 不受影响，也就是作者验证过的场景。
- **行动**：建议作者只在初始加载时做完整性检查，或者只检查本次迭代器中实际出现过 expert 张量的参数。另外补一个触发 "Incomplete" 的单测，以及一个不报错的部分 reload 用例。

**📝【测试】`test_mistral5_published_checkpoint_quantization` 不依赖本 PR 的非测试代码** `[推测]`
- **问题**：`tests/models/mistral/test_mistral5.py` 中新增的这个用例，前身是 `test_ml5_published_checkpoint_quantization`。@okorzh-amd 验证过它在回退本 PR 所有非测试文件后仍然通过；作者去掉了 rocm 参数轴，但保留了用例。本 review 没有重新验证当前版本。
- **行动**：建议 review 时追问它覆盖的是本 PR 的哪段逻辑。如果只是对 main 已有行为的回归保护，可以在描述中注明，或者移到单独的 PR。

**📝【性能】BF16 indexer 在 1M 上下文时每块只处理 4 个 token** `[已验证]`
- **问题**：`amd/indexer.py:626-629` 中 `bf16_chunk_tokens = (4 << 20) // max_model_len`，在 recipe 默认的 1M 上下文下等于 4。一个 8K prefill 在每个 indexer 层要跑约 2048 次 Python 循环，每次都要 `fill_` 一个 4×1M 的 buffer、调用 kernel、再做 `topk`。只有在 `dsa_fp8_indexer=false` 时才会触发，FP8 路径不受影响。
- **行动**：建议作者给 chunk 设一个下限，或者按实际序列长度而不是 `max_model_len` 来分块；也可以在不支持的配置下直接拒绝 BF16 indexer。

**📝【性能】`_prefill_chunks` 的缓存在混合 batch 中逐层失效** `[已验证]`
- **问题**：`amd/gdp.py:94-116` 的 `tensor_cache` 以对象 identity 为 key。去掉 padding 时，`prefill_starts[: n+1]`（`:430-433`）在每层都会生成一个新的 view，所以每个 GDP 层都要重新用 Python 构造 chunk 列表，并做一次 H2D 拷贝。
- **行动**：建议在 metadata 构建阶段算好切片，各层共用同一个对象。

**📝【设计】ROCm 的 MXFP4 priority list 无条件把新 backend 放在首位** `[已验证]`
- **问题**：`oracle/mxfp4.py:451-452, 491-492` 在所有 ROCm 设备上（包括 gfx942），都把 `ROCM_TRITON_MXFP4_MXFP8` 插入到 `auto` 和 `triton` 候选的最前面。当前因为激活 key（`kMxfp8Dynamic`）和激活函数（clamped ReLU²）的过滤，其他模型不会选中它；但只要将来有模型同时满足这两个条件，它就会抢在 AITER 之前被选中，而用户不会知道。
- **行动**：建议在描述或代码注释中说明这个排序的理由，或者只在 gfx950 上插入，避免 gfx942 的 unsupported 日志里出现一个注定不支持的候选。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：kernel 和模型实现扎实，前几轮 review 意见都已落实，AMD CI 全绿。合入前需要先解决与 #75856 在 gfx942 上的路由冲突，并让 expert 完整性检查不影响部分 reload。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/mistral/mistral5/amd/__init__.py:14-15` — ⚠️ comment

```text
This rejects every non-gfx950 ROCm device, and mistral5/__init__.py now routes all of ROCm to amd/, so it collides with #75856, which runs Nano on gfx942 through the nvidia/ package (GSM8K 0.9712). Whichever PR lands second, MI300X will fail in config validation. Could you route only gfx950 to amd/ and let other ROCm archs fall back to nvidia/ (including the quant_config method choice), or agree with #75856 on a merge order?
```

**C2** `vllm/models/mistral/mistral5/amd/mxfp4_routed_experts.py:22-47` — ⚠️ comment

```text
This check wraps every load_weights call, so any call that does not carry all expert slices raises "Incomplete Mistral 5 experts". A checkpoint-format reload_weights passes the caller's iterator straight to model.load_weights, so a bucketed RL weight sync or an attention-only update now fails on ROCm, while the NVIDIA path accepts it. Could you enforce completeness only on the initial load (or only for params that received expert tensors in this call), and add a test for both the error and a partial reload?
```

**C3** `vllm/models/mistral/mistral5/amd/indexer.py:626-629` — 📝 nit

```text
With the recipes' default 1M max_model_len, (4 << 20) // max_model_len is 4 tokens, so an 8K prefill runs about 2048 Python iterations per indexer layer when the BF16 indexer is used. Consider a minimum chunk size or sizing by the actual sequence lengths.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the thorough port. The packed MXFP4 experts keep both BF16 rounding points of the eager activation, the earlier review items (NaN routing, MTP graph addresses, Triton specialization, int64 offsets) are all addressed, and AMD CI is green at this head. Two things before merge: routing all of ROCm to amd/ with a gfx950-only gate will break the gfx942 path from #75856, so please route only gfx950 here or coordinate the order; and the expert completeness check makes partial or bucketed weight reloads fail. Happy to approve once those are settled.
```
