---
pr: 61985
repo: vllm-project/vllm
head_sha: acdd7d874bfbfc16ef42af2868a3ae9ac01789c4
verdict: needs-work
reviewed_at: 2026-12-28T02:37:58Z
skill: vllm-rocm-pr-review
---

# PR #61985: [ROCm][Perf] MXFP4 indexer K cache for GLM-5 / DeepSeek-V3.2 DSA

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-10-16
> **Branch**: `rocm-glm-fp4-indexer-cache` → `main` | **Labels**: rocm, ready, needs-rebase, deepseek, glm
> **Changes**: +544 -43 lines across 7 files | **ROCm 相关性**: 完全相关
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> Review 基于 head `acdd7d874b`（CI bot 把 main `8cd19a63a6` merge 进分支后的提交），对比基准为 `8cd19a63a6`。

---

## 1. 总结 (Summary)

这个 PR 把 #58671 / #60834 已经给 DeepSeek-V4/V4.1 用上的 ROCm paged MXFP4 indexer K cache，推广到 DeepSeek-V3.2 和 GLM-5（`GlmMoeDsaForCausalLM`）的 DSA indexer 上，只在 gfx950 + AITER 上生效，并且需要显式打开（`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`），默认仍是 FP8。

做法是：在已有的 `fused_norm_rope`（K 路径）和 `fused_q`（Q 路径）两个 Triton 融合 kernel 中直接完成 MXFP4 量化，并把 K 按 AITER `cache_format()` 描述的页内顺序写入；打分和 top-k 复用 DSv4 已有的 `RocmSparseAttnIndexer` 和 `RocmMxfp4IndexerMetadataBuilder`。每个 key 从 132 字节降到 68 字节，长上下文下 KV 容量和打分带宽都会受益。

## 2. 背景与动机 (Background & Motivation)

- 在长上下文下，DSA indexer 的 FP8 K cache（每 token 128 B 数值 + 4 B scale）同时占显存、占打分带宽。DSv4/V4.1 在 ROCm 上已经有 MXFP4 paged indexer（#57517、#56834、#60834），但 V3.2 系列模型（DeepSeek-V3.2、GLM-5.x）还停留在 FP8。
- 不能直接复用 AITER 的 `k_norm_rope_mxfp4_cache`，因为它是为 DSv4 写的：最后几维做 RMSNorm + RoPE。V3.2/GLM 的 indexer key 用的是带 bias 的 LayerNorm，再在前 64 维上做 interleaved RoPE。所以 PR 选择在 vLLM 自己的融合 kernel 中自行量化，scale 规则和页内顺序都与 AITER 对齐。
- 相关 PR：
  - #48558：CUDA sm_100 的 GLM-5.2 FP4 indexer，走的是旧 flag，不涉及 ROCm。
  - #72480：@llying-001 的后续 PR，叠在本 PR 之上，新增 `draft_indexer_kv_dtype`，可以让 MTP draft 保持 FP8。
- 作者报告的收益：
  - GLM-5.3 MI355X TP4、128K/1K c8：TPOT -2.6%/-3.8%，KV 容量 +3.1%。
  - 旧 base 上的 GLM-5.2 128K c8/c16：TPOT -5.4%/-5.9%。
  - DeepSeek-V3.2 128K c8：TPOT -12.5%。
  - 8K/4K 短上下文：变化都在噪声范围内。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|---|---|---|
| 模型（ROCm） | `vllm/models/deepseek_v32/amd/rocm.py` | `DeepseekV32ROCmIndexerCache` 按 `dsa_indexer_uses_fp4` 把 head_dim 改为 68 B 并返回 MXFP4 backend；`DeepseekV32MLAAttention` 换用 `RocmSparseAttnIndexer`，把 cache layout 传给 `fused_norm_rope`，并给 `fused_q` 打开 `index_q_mxfp4` |
| 融合 kernel | `vllm/models/deepseek_v32/common/kernels.py` | 新增 `_mxfp4_quantize`（gfx950 的 `v_cvt_scalef32_pk_fp4_f32` 内联汇编）和 `_mxfp4_quant_and_cache_write`；`_fused_norm_rope_kernel` 和 `_fused_q_kernel` 各加一个 MXFP4 constexpr 分支；`fused_q` 在 MXFP4 下返回 `(values, int32 scales)` 并跳过 CuTeDSL |
| Indexer 选择 | `vllm/v1/attention/backends/mla/indexer.py` | `dsa_indexer_uses_fp4` 的 ROCm 白名单在 V4/V4.1 的 `model_type` 之外，再按 `architectures` 放行 `DeepseekV32ForCausalLM` / `GlmMoeDsaForCausalLM` / `DeepseekV32MTPModel` |
| Backend | `vllm/v1/attention/backends/mla/rocm_paged_mxfp4_indexer.py` | 新增 `DeepseekV32RocmMxfp4IndexerBackend`（kernel block size 只能是 64/128，复用 `RocmMxfp4IndexerMetadataBuilder`） |
| 测试 | `tests/kernels/test_fused_deepseek_v32_norm_rope.py` | gfx950 下的 K 写入：逐字节比对页内布局，并用 AITER kernel 回读打分；另有 Q 量化测试 |
| 测试 | `tests/v1/attention/test_rocm_paged_mxfp4_indexer_plan.py` | 白名单参数化测试，确认 `DeepSeekMTPModel` 被拒绝 |
| 测试 | `tests/model_executor/layers/test_mla_short_prefill_indexer.py` | short-prefill 跳过 indexer 时，MXFP4 Q 量化也被跳过 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A["--attention-config indexer_kv_dtype=mxfp4"] --> B{"dsa_indexer_uses_fp4()"}
    B -->|"非 ROCm"| B0["原 Blackwell/XPU 检查"]
    B -->|"ROCm: 架构不在白名单"| E1["ValueError: only supported for ..."]
    B -->|"ROCm: 非 CDNA4 / AITER 未开"| E2["ValueError"]
    B -->|"通过"| C["DeepseekV32ROCmIndexerCache<br/>head_dim = 64 + 4 = 68 B (uint8)"]
    C --> D["get_attn_backend → DeepseekV32RocmMxfp4IndexerBackend<br/>block size 64/128"]
    D --> M["RocmMxfp4IndexerMetadataBuilder<br/>(拒绝 DCP/PCP)"]
    C --> L["DeepseekV32MLAAttention<br/>indexer_op = RocmSparseAttnIndexer"]
```

```mermaid
sequenceDiagram
    participant Attn as DeepseekV32MLAAttention._fused_attention
    participant NR as fused_norm_rope (Triton)
    participant FQ as fused_q (Triton)
    participant IDX as RocmSparseAttnIndexer.forward_hip
    participant AITER as aiter pa_mqa_logits_mxfp4 + top-k

    Attn->>Attn: rocm_paged_mxfp4_cache_layout(n_head, 128, page) → (n_per_tile, d_per_tile, scale_lanes)
    Attn->>NR: index_k + indexer_cache_mxfp4=layout
    NR->>NR: LayerNorm(+bias) → interleaved RoPE → _mxfp4_quantize
    NR-->>NR: 按 [chunk, token, byte] / [scale%lanes, token, scale//lanes] 写页（slot<0 跳过）
    Attn->>FQ: index_q_mxfp4=True
    FQ-->>Attn: (q e2m1 [T,H,64], q scale int32 [T,H]), weights（不再乘 q scale）
    Attn->>IDX: forward_hip(q_c, (q, q_scale), None, weights)
    IDX->>AITER: 原地打分 paged MXFP4 K cache → top-k
```

### 3.3 关键实现细节

- **量化规则**：`_mxfp4_quantize` 以每 32 个值为一块，scale 取 `2^ceil(log2(amax/6))`。实现是 `(bits(ratio) + 0x7FFFFF) >> 23`，与 AITER `quant.py` 中 ceil 模式的 e8m0 规则一致，因此不会饱和。packing 用 gfx950 专用指令 `v_cvt_scalef32_pk_fp4_f32`，偶数元素放在低 nibble。
- **页内布局**：`(n_per_tile, d_per_tile, scale_lanes)` 只从 `rocm_paged_mxfp4_cache_layout()`（即 AITER 的 `cache_format()`）读取。writer 中的偏移公式与 AITER `k_norm_rope_mxfp4_cache` 里的写法完全相同。
- **Q 路径**：MXFP4 下 Q 的 4 个 e8m0 字节被 view 成每个 head 一个 int32，要求 `index_head_dim == 128`（有 assert）。block scale 直接交给 scorer，所以 `index_weights` 不再乘 q scale，只乘 softmax_scale 和 head_scale。
- **K 写入**：MXFP4 分支在 kernel 内跳过 `slot_idx < 0` 的 padding 行；FP8 分支保持原样。`indexer_slot_mapping` 的语义与 FP8 一致，即 HiSparse 下可以与 MLA 的 slot 不同。
- **白名单**：按 `architectures` 判断而不是 `model_type`，因为 MTP draft 的 `model_type` 会被改写为 `deepseek_mtp`。`DeepSeekMTPModel`（V3 的 MTP）会被拒绝。
- **启动期限制**（在 `RocmMxfp4IndexerMetadataBuilder.__init__` 中检查）：
  - 不支持 DCP/PCP。PCP 下 `skip_k_cache_insert=False` 会触发 `forward_hip` 的 assert，但启动期已经拒绝 PCP，所以走不到那一步。
  - page 只能是 64/128 token。

## 4. 涉及的技术原理 (Technical Principles)

- **DSA indexer**：DeepSeek-V3.2 / GLM-5 每个 decode token 先用一个轻量 indexer 对历史所有 K 打分，公式为 `Σ_h w_h · ReLU(q_h·k)`，取 top-k（`index_topk=2048`），主 MLA 只对这 2048 个 token 做稀疏 attention。indexer 的 K cache 读取量随上下文线性增长，是长上下文 decode 的主要带宽消耗之一。
- **MXFP4（OCP MX）**：每 32 个元素共享一个 e8m0（纯指数）scale，元素本身是 e2m1（4 bit）。对 128 维 key 来说是 64 B 数值 + 4 B scale = 68 B，而 FP8 是 128 B + 4 B。scale 取 ceil 时块内最大值不会超过 6，所以不饱和；代价是量化步长略大。
- **paged 原地打分**：AITER 的 `pa_mqa_logits_mxfp4` 按页内固定的 tile 布局直接读 paged cache，不需要先把 K gather 成连续张量，这也是 prefill 端收益的来源。writer 必须严格按 kernel 期望的字节顺序写入，所以 PR 从 `cache_format()` 读取布局，并用逐字节测试锁定。
- **top-k 对全局正缩放不敏感**：fused_q 里 softmax_scale 和 head_scale 对所有 key 是同一个正系数，不影响 top-k 排序；真正影响结果的是 Q/K 量化误差导致的排序翻转。这类误差只有当候选数大于 `index_topk` 时才会体现出来（见 §7 第一条）。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@llying-001（12-01、12-09）下游验证**：在 8×MI355X 上用 PD 分离 + MTP4 跑 GLM-5.2-MXFP4，GSM8K 0.97，MTP AL gate 通过；104 路 64K-in/4K-out 并发零失败。
- **MTP draft 精度可选**：@llying-001 提出 draft 层应能保持 shipped 精度，作者决定本 PR 中 draft 跟随 target，可选能力放到 #72480，默认行为不变。
- **作者 12-04 的自述**：那次 merge 只在 Windows 上做了 ruff 和 AST 校验，GPU 结果来自旧 revision。之后 PR body 更新为在 `979bef9d7` 上重新做的 MI355X 验证（374 passed / 69 skipped + GLM-5.3 serving）。
- **CI**：@whx-sjtu 于 12-21 触发 Buildkite #112270（在 merge 提交 `acdd7d874b` 上）。12-22 retry 了 2 个失败 job，目前 124 项全部通过。其中 `(MI355) Miscellaneous Kernels`（包含 `test_fused_deepseek_v32_norm_rope.py`）和 `(MI355 DPX) V1 Attention`（包含 plan 测试）都通过。
- **目前没有 maintainer 的实质 review**，只有 claude[bot] 的 "fork 已禁用" 提示。12-27 起 mergify 再次标记冲突。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 长上下文精度证据不足 | Medium | 当前 head 的精度只有 gsm8k，而 gsm8k 用不到 indexer，见 §7「GSM8K 验证不到 indexer 量化」 |
| 合并冲突 | Medium | `needs-rebase`，PR 当前状态为 CONFLICTING；PR body 中的 commit 描述已过时 |
| 短上下文 decode 开销 | Low | 4K、8 行时每步 230 → 263 us；功能是 opt-in，影响可控 |
| 与 AITER 写入逻辑重复 | Low | 量化和偏移公式与 AITER 的 kernel 完全相同，AITER 一改就可能分叉；现有逐字节测试可以兜底 |
| CUDA 回归 | Low | 所有新增分支都由 constexpr 或 `index_q_mxfp4` 守卫；CUDA 只是在 MXFP4 时跳过 CuTeDSL，而这个组合在 CUDA 上走不到 |
| 文档 | Low | `AttentionConfig.indexer_kv_dtype` 的 docstring 没有提到这条新的 opt-in 路径 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---|---|
| ⚠️【测试】 | 1 |
| ⚠️【兼容性】 | 1 |
| 📝【注释/文档】 | 1 |
| 📝【性能】 | 1 |
| 📝【可维护性】 | 2 |

**⚠️【测试】GSM8K 验证不到 indexer 量化，当前 head 缺少长上下文精度证据** `[已验证]`
- **问题**：
  - GLM-5.2 的 `config.json` 中 `index_topk=2048`（本地 `/shared/models--zai-org--GLM-5.2-FP8` 已核对；DeepSeek-V3.2 同样是 2048）。
  - GSM8K 5-shot 的 prompt 加生成通常远少于 2048 token，此时 indexer 会选中全部历史 token，Q/K 的 MXFP4 量化误差根本影响不到 top-k。
  - 所以 PR body 中当前 head 的唯一精度数据（GLM-5.3 gsm8k 0.904 → 0.901），以及 @llying-001 的 GSM8K 0.97，都不能说明这个改动是安全的。
  - 真正覆盖 indexer 的只有旧 base 上 GLM-5.2 的 passkey 26/26（32K–120K）。DeepSeek-V3.2 没有任何超过 2K 上下文的精度数据，而它的每一层都有 indexer。
- **影响**：MXFP4 的 Q 和 K 都只有 4 bit，长上下文下 top-k 排序翻转导致的召回下降，目前的测试矩阵完全观察不到。用户在 128K 场景打开这个 flag 后，可能出现静默的质量回退。
- **行动**：建议作者在当前 head 上补一组长上下文精度对比（FP8 vs MXFP4），例如：
  - 现有 passkey（32K/64K/120K）在 GLM-5.3 和 DeepSeek-V3.2 上各跑一次；
  - 或者 RULER / LongBench 中 ≥32K 的子集。
  - 同时在 PR body 中说明 gsm8k 只是 sanity check。

**⚠️【兼容性】分支与 main 冲突，PR body 的提交描述已过时** `[已验证]`
- **问题**：
  - 12-27 起 mergify 标记冲突，`gh pr view` 显示 `mergeable=CONFLICTING`。
  - PR body 写的是 "Rebased onto main `979bef9d7` as one commit (`0ba55e4e5`)"，但当前 head `acdd7d874b` 是 CI bot merge 进 main 的提交，共 2 个 commit。
- **影响**：合并前一定要再解决一次冲突。冲突区域很可能还是 `fused_norm_rope` 的参数列表或测试文件（前几次都是这些地方）。
- **行动**：作者应当 rebase 到最新 main，重跑 `(MI355) Miscellaneous Kernels` 和 `V1 Attention` 两个 step，并把 PR body 中的 base/commit 描述更新为最新值。

**📝【注释/文档】`indexer_kv_dtype` 的 docstring 没有覆盖新的 ROCm V3.2/GLM opt-in 路径** `[已验证]`
- **问题**：`vllm/config/attention.py:116-122` 只写了 "mxfp4 for DeepSeek-V4 on ROCm CDNA4 with aiter"（这是 auto 的默认值）。没有提到 V3.2/GLM-5 可以显式打开 mxfp4，也没有提到 64/128 page 的限制。PR body 中写的这几条限制，在用户能看到的文档里都找不到。这些限制是：
  - 需要 gfx950 + AITER；
  - page 只能是 64/128；
  - 不支持 DCP/PCP；
  - MTP draft 跟随 target。
- **影响**：用户用默认 `--block-size` 或 PCP 打开 flag 时，只能从启动报错中了解这些限制。
- **行动**：建议作者在该 docstring 中补一句，说明 DeepSeek-V3.2 / GLM-5 在 ROCm gfx950 上可以 opt-in mxfp4，以及 page 和 CP 的限制。

**📝【性能】短上下文 decode 有固定开销，最好在文档中给出建议的使用区间** `[已验证]`
- **问题**：
  - PR body 的 per-step 数据显示，4K 上下文、8 行时 230 → 263 us（+14%）。
  - DeepSeek-V3.2 4K/1K c16 的 TPOT +2.1%（作者归因于一次离群 run，去掉后为 +0.5%）。
  - 这部分开销来自 MXFP4 path 每步的 decode schedule（作者估计 8–16 行约 25 us）。
- **影响**：功能是 opt-in，不影响默认行为；但短上下文负载打开后收益为零甚至略负。
- **行动**：建议作者在 docstring 或 PR body 中给出建议使用区间，例如上下文 ≥32K 时才打开。

**📝【可维护性】writer 与 AITER 的 `k_norm_rope_mxfp4_cache` 是同一段逻辑的两份拷贝** `[已验证]`
- **问题**：`_mxfp4_quant_and_cache_write` 的 `value_off` / `scale_off` 公式，与 AITER `k_norm_rope_mxfp4_cache.py` 中 `scale_off` 的写法逐项相同。`_mxfp4_quantize` 的 ceil e8m0 规则也与 AITER `quant.py` 中的 helper 等价。
  - 布局参数已经从 `cache_format()` 读取，并且有逐字节测试兜底，这一点做得好。
  - 但如果 AITER 改动 scale 规则（例如对 Inf/NaN 加饱和），或者新增 `scale_mode`，vLLM 这份拷贝不会自动跟上。
- **影响**：目前没有正确性问题。未来 AITER 升级时，两份逻辑可能分叉。
- **行动**：建议在 `_mxfp4_quantize` 的 docstring 中注明它对应的 AITER 源（文件和函数名），方便以后 bump AITER 时对照。

**📝【可维护性】`fused_norm_rope` 的 MXFP4 分支去掉了 `slot_mapping` 非空断言** `[已验证]`
- **问题**：FP8 分支（`kernels.py:682-684`）有 `assert slot_mapping is not None`；MXFP4 分支（`kernels.py:670-681`）没有。如果 `indexer_slot_mapping` 和 `slot_mapping` 同时为 None，kernel 中 `indexer_slot_mapping_ptr is not None` 不成立，K 就会被静默跳过不写。
- **影响**：目前所有调用方都会传 slot，所以不会触发；但一个防御性检查在两个分支之间不一致了。
- **行动**：建议在 MXFP4 分支中保留同样的断言，或者改为 `assert indexer_slot_mapping is not None or slot_mapping is not None`。

> 已核对、无问题的项：
> - CUDA 路径：新分支全部由 constexpr 或 `index_q_mxfp4` 守卫。
> - `forward_hip` 的 `skip_k_cache_insert` 断言：非 PCP 时为 True，PCP 在 builder 中被拒绝。
> - q scale 的 int32 view 是连续的：`new_empty` 后只做了 `squeeze`。
> - `_fused_attention` 位于 `eager_break_during_capture` 内，`functools.cache` 的 layout 查询不会进入 dynamo 图。
> - 白名单测试覆盖了 `DeepSeekMTPModel` 被拒绝的情况。
> - CI 中 MI355 kernel 和 V1 Attention step 实际跑了新测试并通过。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**：实现本身扎实，布局从 AITER 读取并有逐字节测试，默认行为不变，CI 全绿；但合并前需要先解决冲突，并补一组能真正覆盖 indexer 量化的长上下文精度数据，因为现有的 gsm8k 在 `index_topk=2048` 下验证不到这项改动。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/v1/attention/backends/mla/indexer.py:92-95` — ⚠️ comment

```text
GSM8K does not exercise this change: with index_topk=2048 (GLM-5.2 and DeepSeek-V3.2 configs), prompts plus generations stay below 2048 tokens, so the indexer keeps every token and the MXFP4 Q/K error never affects top-k. The only accuracy evidence that covers the indexer is the GLM-5.2 passkey run on an older base, and DeepSeek-V3.2 has none above 2K even though every layer has an indexer. Could you add an FP8 vs MXFP4 long-context accuracy comparison on the current head, e.g. the passkey set at 32K/64K/120K or a RULER/LongBench subset at 32K or more, for GLM and DeepSeek-V3.2?
```

**C2** `vllm/v1/attention/backends/mla/indexer.py:85-87` — ⚠️ comment

```text
The user-facing doc for this opt-in is missing: the AttentionConfig.indexer_kv_dtype docstring still only says "mxfp4 for DeepSeek-V4 on ROCm CDNA4 with aiter". Consider adding a sentence that DeepSeek-V3.2 / GLM-5 can opt in to mxfp4 on gfx950 with aiter, with 64- or 128-token pages and no DCP/PCP. Given the per-step decode overhead at 4K, a hint that the gain shows up at long contexts (32K and above) would also help users decide.
```

**C3** `vllm/models/deepseek_v32/common/kernels.py:670-674` — ⚠️ comment

```text
The FP8 branch below asserts `slot_mapping is not None`, but the MXFP4 branch drops it. If both `indexer_slot_mapping` and `slot_mapping` are None, the kernel silently skips the K cache write. No caller hits this today, but could you keep the same guard here, e.g. `assert indexer_slot_mapping is not None or slot_mapping is not None`?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for extending the paged MXFP4 indexer cache to DeepSeek-V3.2 and GLM-5. The writer reads its page layout from aiter's cache_format and is locked by byte-exact tests, the scale rule matches aiter's ceil e8m0 rule, the default stays FP8, and CI is green including the MI355 kernel tests. Before merge: please rebase onto current main (the branch conflicts again), and add a long-context FP8 vs MXFP4 accuracy check on the current head, since GSM8K stays below index_topk=2048 and never exercises the quantized indexer. The docstring note is optional.
```
