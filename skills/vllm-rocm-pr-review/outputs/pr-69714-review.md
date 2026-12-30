---
pr: 69714
repo: vllm-project/vllm
head_sha: 1bc711595b9b8b7195b84810289db1b4158d7ba5
verdict: needs-work
reviewed_at: 2026-12-30T03:29:20Z
skill: vllm-rocm-pr-review
---

# PR #69714: [ROCm][Model] Beam DFlash2: model-local split-KV sliding-window drafter attention

> **Author**: @jamesETsmith (James E T Smith) | **State**: OPEN | **Date**: 2026-11-24
> **Branch**: `rocm/beam-dflash2-splitkv-backend` → `main` | **Labels**: rocm, ready, ci/build, dflash, beam
> **Changes**: +1311 -10 lines across 8 files | **ROCm 相关性**: 完全相关（新 backend 只在 ROCm gfx950 上被选中；共享文件 `selector.py` / `registry.py` 只有重构与注册）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

Beam DFlash2 drafter 有 5 层非因果滑动窗口注意力（window 4096），每个请求只有约 6 个 query token，却要对很长的上下文做 attention。在 ROCm 上它原本走 `ROCM_ATTN` 的 prefix-prefill kernel：每个 (request, head) 一个 program，串行扫描整个可见窗口，decode 批量下 GPU 大部分空闲，每次调用约 225–266 µs，与上下文长度无关。本 PR 在 Beam AMD 模型目录下新增一个 model-local 的 split-KV attention backend `BEAM_DFLASH2_SPLIT_KV`：两个 Triton kernel，先把可见窗口切成多个 segment 并行计算 partial (O, m, l)，再用 log-sum-exp 合并。drafter 在 gfx950 上、且用户没有显式指定 backend 时默认使用它。作者在 MI350X 上测得 kernel 加速 10.7–27.5×，端到端吞吐 +2.9% 到 +13.2%。

## 2. 背景与动机 (Background & Motivation)

- **瓶颈**：drafter 的 attention 形状是「少量 query × 长上下文 × 非因果窗口」。`ROCM_ATTN` 的 grid 只有 `num_reqs × num_heads` 个 program，batch 1 时 TP8 每卡只有 5 个 query head，几百个 CU 中只有几个在工作。
- **为什么不复用通用 kernel**：共享的 Triton unified attention 已有 3D split-KV 路径，但 dispatch 排除了非因果 attention。若要复用，需要为所有使用者推广并验证其非因果可见窗口的切分逻辑。作者选择把改动限制在 Beam 模型目录内（PR 描述称这是此前被要求的 vendor-local 放置方式），避免改变通用 kernel 的行为。
- **历史**：同一作者此前的 common 代码合并方案 #63510 已被放弃。本版本直接基于 main 重写，除了注册 backend 之外不依赖 #63510。
- **相关 PR**：okorzh-amd 指出 #65643、#67773、#67875 都修改 `get_attn_backend`，与本 PR 的拆分冲突，后合入者需要把新的 selector 输入加到 `get_attn_selector_config` 中。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| Kernel | `vllm/models/beam/amd/dflash2_attention_ops.py`（新增 341 行） | split-KV partial kernel + LSE merge kernel、workspace 分配、segment 数选择 |
| Backend | `vllm/models/beam/amd/dflash2_attention.py`（新增 296 行） | `BeamDFlash2AttentionBackend` / `MetadataBuilder` / `Impl`：UNIFORM_BATCH 图支持、fp8 KV、通过 workspace manager 分配持久 scratch、gfx950 门控 |
| 模型 | `vllm/models/beam/amd/dflash2.py`（+64 -1） | `_default_dflash_attention_backend()`：无显式 backend 且校验通过时，给 drafter 的 `Attention` 传入新 backend |
| 模型 | `vllm/models/beam/amd/attention_ops.py`（+2 -2） | fused QK-norm/RoPE/KV-insert 写入地址的 head offset 改为 int64；一处 `noqa` 注释 |
| 选择器 | `vllm/v1/attention/selector.py`（+38 -6） | 把 `get_attn_backend` 的前半段抽成 `get_attn_selector_config()`，供 Beam 用同一份输入做校验 |
| 注册 | `vllm/v1/attention/backends/registry.py`（+3） | 注册 `BEAM_DFLASH2_SPLIT_KV` |
| 测试 | `tests/models/test_beam_dflash2_attention.py`（新增 560 行） | kernel vs 参考实现、fp8、图重放、大 head stride、默认选择逻辑、Impl 防误用、workspace 复用 |
| CI | `.buildkite/test_areas/models_basic.yaml`（+7 -1） | 新测试加入 Basic Models (Initialization)，AMD mirror 在 MI355 DPX 上运行 |

### 3.2 架构 / 流程图

backend 选择流程：

```mermaid
flowchart TD
    A[DFlash2BeamAttention 构造] --> B{draft 配置中 sliding_window 的<br/>per-kind backend 或全局 backend 已设置?}
    B -- 是 --> C[返回 None<br/>走正常自动选择 / 用户指定]
    B -- 否 --> D[get_attn_selector_config<br/>构造与正常选择相同的能力输入]
    D --> E{BeamDFlash2AttentionBackend<br/>.validate_configuration}
    E -- 有不支持的原因 --> F[info_once 记录原因<br/>返回 None, 自动选择]
    E -- 通过（ROCm + gfx950, bf16, head 64/128/256 ...） --> G[Attention attn_backend=BEAM_DFLASH2_SPLIT_KV]
    G --> H{Impl 构造: model_tag == dflash_head<br/>且 draft 架构是 DFlash2BeamDraftModel?}
    H -- 否 --> I[ValueError: 只能用于 Beam DFlash2 draft 层]
    H -- 是 --> J[分配/复用持久 workspace]
```

kernel 数据流：

```mermaid
flowchart LR
    Q[query: tokens x heads x hs] --> P
    KV[paged KV cache<br/>blocks x kv_heads x page x 2hs] --> P
    P["partial kernel<br/>grid = (seq x q_block, kv_head, segment)<br/>同一 KV head 的 query heads 打包进 MMA 行"] --> W[(workspace<br/>PART_O / PART_M / PART_L, fp32)]
    W --> M["merge kernel<br/>grid = (token, head)<br/>log-sum-exp 合并各 segment"]
    M --> O[output bf16]
```

### 3.3 关键实现细节

- **可见窗口裁剪**：对一个 query block，`lo = ctx_len + first_tok - WINDOW + 1`；非因果时 `hi = min(seq_len, ctx_len + last_tok + WINDOW)`，因果时 `hi = ctx_len + last_tok + 1`。只在 `[lo, hi)` 内按 `TILE_N=64` 切 tile，再均分给 segment。逐元素 mask 使用 `dist < WINDOW` 与（非因果时）`dist > -WINDOW`。
- **GQA 打包**：`BLOCK_M = min(128, max(16, next_pow2(max_query_len × queries_per_kv)))`，`BLOCK_Q = BLOCK_M // queries_per_kv`。TP8 下每卡 5 个 query head 对应 1 个 KV head，6 个 query token 正好填满 30/32 行。
- **segment 数**：`choose_num_segments` 取最小的 2 的幂，使 partial program 数达到 `2 × CU 数`，上限 64，并受 workspace 行数（`num_tokens × segments ≤ rows`）约束。
- **workspace**：`rows = max(16384, min(max_num_seqs × num_lookahead_tokens, max_num_batched_tokens))`，按 `(rows, num_heads, head_size, device)` 作为 key，通过 `get_persistent_resource` 在模型加载时分配，所有 drafter 层共享，图捕获后地址固定。
- **fp8 KV**：cache view 成 `current_platform.fp8_dtype()`，K/V 转成 bf16（无损），`k_scale` 乘进 logits 系数，`v_scale` 乘到 partial O 上。fused KV-insert 只在 bf16 cache 时启用，fp8 走 `triton_reshape_and_cache_flash`。
- **CUDA graph**：builder 声明 `UNIFORM_BATCH`（grid 和 BLOCK_M 由 host 侧 `max_query_len` 决定），`supports_draft_decode_metadata_update = True`，`update_draft_decode_metadata` 为空操作（metadata 只引用 speculator 的持久 tensor）。
- **防误用**：`supports_compute_capability` 只接受 ROCm 上的 (9,5)；Impl 拒绝非 `dflash_head` 层、非 Beam DFlash2 draft、ALiBi/sink/softcap、非 decoder。
- **int64 地址**：kernel 中 `kv_head * stride_kvh` 与 fused insert 中 `(head - Q_HEADS) * CACHE_HEAD_STRIDE` 都改为 int64（review 中指出的 head-major 布局 >2^31 溢出）。

## 4. 涉及的技术原理 (Technical Principles)

- **Split-KV / Flash-Decoding**：query 很少时按 KV 维度切分，各 segment 独立算出局部的 max `m`、分母 `l` 与未归一化输出 `O`，再按 `O = Σ O_s·2^(m_s−m) / Σ l_s·2^(m_s−m)` 合并。它用额外一次 merge kernel 和一块 fp32 scratch 换来足够的并行度。
- **DFlash2 drafter**：一次前向用 block 内的 `num_speculative_tokens + 1` 个 query 并行生成全部 draft token，context K/V 由 target hidden states 预先写入 drafter 自己的 KV cache。query 之间非因果、对上下文用滑动窗口。drafter 只影响 acceptance，不影响贪心验证后的输出。
- **CUDA/HIP graph 与 host 常量**：kernel 的 grid、constexpr（BLOCK_M、NUM_SEGMENTS、WINDOW）在捕获时固定，所以只能在每个请求 query 长度相同的 uniform batch 上重放。DFlash speculator 每步恰好 `num_query_per_req` 个 token，满足这一条件。
- **Paged KV 的 stride 与溢出**：ROCM_ATTN 偏好的 head-major 布局中，单层 view 的 head stride = `num_blocks × page × 2 × hs`。Triton 会把能放进 i32 的 stride 参数当作 i32，`kv_head × stride` 在大 cache 下会回绕。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **giuseppegrossi**：
  - 测试中 `head_size` 硬编码为 128，而 backend 声明支持 `[64, 128, 256]`，建议参数化。作者回复“adding the parametrization over all three values”，但当前 head 尚未落地（见 §7）。
  - `logger.info_once` 在 8 个 rank 上各打一次，建议 `scope="local"`，作者同意（当前未改，见 §7）。
  - 建议使用引擎的 workspace manager 分配 scratch，已在 `758801101b` 中采纳。
- **okorzh-amd**：
  - 指出 `kv_head * stride_kvh` 是 32 位乘积，TP1/TP2 时 head-major cache 超过约 5 GiB 就会回绕，已改为 int64。
  - 指出描述中所有数字来自已不在分支中的 `4b4f164`，并要求在 MI355 上补 pytest 和一次 serve smoke。作者补了 MI355X 数据（SPUR job 426375/426251），基于 `4bc6e0d` + `7588011`。
  - 列出与 #65643/#67773/#67875 的 selector 冲突。
- **tjtanaa**：
  - 指出 fused insert 中 `(head - Q_HEADS) * CACHE_HEAD_STRIDE` 的 int32 问题在 main 上已存在（NVIDIA 副本同样存在），本 PR 使其在 ROCm 上可达。作者在 `c06b4c1618` 修复了 AMD 副本。
  - 指出 backend 进入全局 registry 却没有架构门控，用户也能在无 spec decode 的模型上显式选择它。作者在 `a260e0e37b` 加了 gfx950 门控和 Impl 防误用。
- **CI**：Buildkite #112395（head `1bc711595b`）全部通过，包括运行新测试的 `(MI355 DPX) Basic Models (Initialization)`。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 声明支持的 head size 未测试 | 中 | 64/256 可通过校验，但测试只覆盖 128，见 §7「head size」一条 |
| 验证数据与当前 head 不一致 | 中 | 性能/精度来自旧候选提交，门控逻辑在之后才加入，见 §7「PR 描述」一条 |
| 共享 selector 重构 | 低 | 行为等价（`attn_type` 归一化后再算 kind），但与 3 个在途 PR 冲突 |
| 精度 | 低 | 两组 GSM8K 对比都略低（-1.0 / -0.6 pt）；贪心验证下 drafter 不改变输出，更可能是 target 非 batch-invariant |
| gfx942 | 低 | 未验证，但门控只放行 (9,5)，gfx942 自动回退 |
| 可维护性 | 低 | 又一套 model-local 的 split-KV kernel，与 unified attention 的 3D 路径功能重叠 |
| 显存 | 低 | workspace 下限 16384 行；TP8 约 42 MB，TP1 约 340 MB，每卡一份、各层共享 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| ⚠️ 建议修复 | 2 |
| 📝 建议/备注 | 4 |

**⚠️【测试】声明支持 head size 64/256，但测试只覆盖 128，评论中答应的参数化没有落地** `[已验证]`
- **问题**：`dflash2_attention.py:151-153` 的 `get_supported_head_sizes()` 返回 `[64, 128, 256]`，`validate_configuration` 会据此放行。但测试的 `_inputs()`（`test_beam_dflash2_attention.py:164`）把 `head_size` 写死为 128，图重放、fp8、Impl 测试也都只用 128。作者在 12-15 回复 giuseppegrossi 的评论时表示会参数化三个值，当前 head 中没有这项改动。
- **影响**：head 256 时 partial kernel 的单个 program 要放下 `BLOCK_M(≤128) × 256` 的 fp32 累加器，加上同宽的 q/k/v tile，寄存器和 LDS 压力远高于 128，是否能在 gfx950 上编译、是否溢出寄存器、数值是否正确都没有覆盖。只要将来有 head 256 的 drafter 用到这段代码，第一次运行就是首次验证。
- **行动**：建议作者要么按承诺把 kernel 测试参数化到三个 head size，要么把 `get_supported_head_sizes()` 收窄到 Beam 实际使用的 `[128]`；后者更简单，也与“只为 Beam drafter 服务”的定位一致。

**⚠️【注释/文档】PR 描述与当前 head 不一致，MI355X 验证早于门控逻辑的改动** `[已验证]`
- **问题**：
  - 描述写的 current head 是 `006c3f8028`，实际 head 是 `1bc711595b`；描述说“seven intended files”，实际改了 8 个文件（`selector.py` 也在内）。
  - MI355X 的 pytest（116 passed）和 serve smoke 基于 `4bc6e0d` + `7588011`，之后的 `a260e0e37b`（gfx950 门控、Impl 防误用、fused insert int64）和 `9edfde1aca`（按 draft 配置校验）改变了 backend 的选择路径。
  - 所有性能与精度表格来自 MI350X 上的历史候选 `4b4f164`，该提交已不在分支中。
- **影响**：当前 head 上“drafter 确实选中 `BEAM_DFLASH2_SPLIT_KV`”这一点只由单元测试覆盖（CI 中 MI355 Basic Models 已通过），没有端到端确认。若门控或 draft 配置校验有偏差，drafter 会静默回退到 `ROCM_ATTN`，功能正常但收益消失，不会报错。
- **行动**：建议作者更新描述中的 head 和文件数，并在当前 head 上补一次 MI355X serve smoke，贴出启动日志中 5 个 draft 层选中 `BEAM_DFLASH2_SPLIT_KV` 的那一行。

**📝【可维护性】`info_once` 的 scope 没有按评论修改** `[已验证]`
- **问题**：`dflash2.py:106` 的回退日志仍是默认 scope。giuseppegrossi 指出 8 个 rank 会各打一条，作者回复“making this change too”，但当前代码未改。
- **影响**：只是 TP8 下重复 8 条 info 日志，无功能影响。
- **行动**：建议作者加上 `scope="local"`，或回复说明保留的理由。

**📝【正确性】fused insert 的 int64 修复只改了 AMD 副本** `[已验证]`
- **问题**：`vllm/models/beam/amd/attention_ops.py:175` 已改为 `(head - Q_HEADS).to(tl.int64) * CACHE_HEAD_STRIDE`，`vllm/models/beam/nvidia/attention_ops.py:174` 仍是 int32 乘积（tjtanaa 的评论已指出两份都有）。
- **影响**：两份 twin 代码在这一行出现分叉。NVIDIA 侧是否可达取决于其 KV 布局，不属于本 PR 的 ROCm 范围。
- **行动**：建议作者在本 PR 中顺手同步 NVIDIA 副本（同为一行），或在描述里注明留给后续 PR。

**📝【性能】端到端收益不只来自 kernel，且数据来自旧提交** `[已验证]`
- **问题**：作者自己的拆分显示，并发 1 时 kernel 只解释 1.60 ms 步长缩短中的约 1.09 ms，并发 32 时只解释 2.21 ms 中的约 1.20 ms；其余归因于 in-place draft metadata 更新和 fused insert（`ROCM_ATTN` 基线没有启用后者）。MI355X 上唯一的 A/B 只是并发 1 的 smoke，且两组 acceptance 不同。
- **影响**：+2.9% 到 +13.2% 是「新 backend + 它解锁的两项已有优化」的合计，不能全部归功于 split-KV kernel。
- **行动**：建议 review 时追问是否能在描述中把这一拆分放到吞吐表旁边，避免读者把全部收益归于 kernel。

**📝【设计】与 unified attention 的 3D split-KV 路径功能重叠** `[已验证]`
- **问题**：PR 自述 unified attention 已有 3D split-KV，只是 dispatch 排除了非因果。本 PR 另写了一套 model-local 实现。
- **影响**：今后其他非因果 drafter（DFlash/DSpark 系列）在 ROCm 上会遇到同样的瓶颈，届时会有两套实现需要维护。
- **行动**：不阻塞本 PR。建议作者在描述或 issue 中记录“推广 unified attention 3D 路径到非因果”这一后续工作。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**。kernel 实现清晰，窗口裁剪与 LSE 合并正确，int64 地址、gfx950 门控与 Impl 防误用都已按 review 意见补齐，CI（含 MI355）全部通过。合入前建议处理两点：一是收窄或测试声明支持的 head size，二是在当前 head 上补一次确认 drafter 选中新 backend 的 serve smoke，并更新描述。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/beam/amd/dflash2_attention.py:151-153` — ⚠️ comment

```text
This still advertises head sizes 64, 128 and 256, but every test uses 128 (`_inputs()` hardcodes it), and the parametrization mentioned earlier in this thread did not land. Head 256 with BLOCK_M up to 128 is a very different register/LDS footprint on gfx950, so it is effectively unvalidated. Could you either parametrize the kernel tests over all three sizes or narrow this to [128], which is all the Beam drafter uses?
```

**C2** `vllm/models/beam/amd/dflash2.py:173` — ⚠️ comment

```text
The MI355X pytest and serve smoke in the description predate a260e0e and 9edfde1, which changed how this default is gated and validated, and the description still lists 006c3f8 as the head and seven changed files. If the gate rejected the config, the drafter would silently fall back to ROCM_ATTN. Could you run one serve smoke on the current head, paste the log line showing BEAM_DFLASH2_SPLIT_KV for the draft layers, and refresh the head/file count?
```

**C3** `vllm/models/beam/amd/dflash2.py:106` — ⚠️ comment

```text
Nit: this still logs once per rank. Earlier in the review you agreed to add `scope="local"` here; it looks like that change did not make it in.
```

**C4** `vllm/models/beam/amd/attention_ops.py:175` — ⚠️ comment

```text
The int64 widening here is not mirrored in `vllm/models/beam/nvidia/attention_ops.py`, which still computes `(head - Q_HEADS) * CACHE_HEAD_STRIDE` in int32. Could you apply the same one-line change there, or note in the description that it is left for a follow-up?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The split-KV kernel is clean: the visible-window bounds and the log-sum-exp merge are correct, the int64 offsets, gfx950 gate and draft-only guard address the earlier comments, and CI including MI355 passes. Two things before merge: the backend advertises head sizes 64 and 256 that no test covers, so please parametrize the tests or narrow the list to 128; and the MI355X validation predates the gating changes, so please add one serve smoke on the current head showing the drafter selects BEAM_DFLASH2_SPLIT_KV and refresh the description. Approve after those.
```
