---
pr: 77432
repo: vllm-project/vllm
head_sha: f0c39efbdccc92a357fccc2b86040ac47bae0d9d
verdict: lgtm
reviewed_at: 2026-12-28T07:45:52Z
skill: vllm-rocm-pr-review
---

# PR #77432: [ROCm][Perf] HY4.1 Flash: fuse M-RoPE and the Q/KV RMSNorms in the MLA prep

> **Author**: @ZhengGong-amd | **State**: OPEN | **Date**: 2026-12-24
> **Branch**: `hyperloom/e044f0dcc4be-flash-rocm-fused-mrope` → `main` | **Labels**: rocm
> **Changes**: +174 -19 lines across 3 files | **ROCm 相关性**: 完全相关（只改 `vllm/models/hy_v4_flash/amd/`，只有 ROCm 上的 `HYV4FlashForConditionalGeneration` 走这段代码）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。
> 静态 review，未运行任何 PR 代码。PR head `f0c39efbdc`，merge base `00c47f9b52`；与当前 main（`c1697d115a`）无冲突。

---

## 1. 总结 (Summary)

在 ROCm 上，HY4 Flash 的 42 层 MLA attention 准备 Q/K 时，要分别做两次 `RMSNorm` 和一次 `MRotaryEmbedding.forward`；在默认 `custom_ops` 下，后者是一串小 tensor 算子，decode 32 token 时每次 forward 合计 4.2 ms。本 PR 把 NVIDIA 路径（#68770）已经在用的平台无关 Triton helper（`vllm/models/hy_v4/common/mrope.py` 中的 `set_token_rope` / `fused_mrope_norm` / `rope_into`）接到 AMD 路径：每次 forward 先为每个不同的 rotary 模块构建一次 per-token cos/sin 行，各层再用一个 kernel 完成 Q/KV 两个 RMSNorm 和 K 的旋转，并单独旋转 Q 的 rope 部分。

## 2. 背景与动机 (Background & Motivation)

- HY4.1 Flash 是多模态模型，所有请求都用 3 轴 M-RoPE 位置（`positions` 形状 `[3, T]`）。原 AMD 路径对每层调用 `self.rotary_emb(positions, q_pe, k_pe)`，在默认 `custom_ops`（不含 rotary）下展开成 gather、split、mul、cat 等十几个小 kernel。
- NVIDIA 路径在 #68770 中已经改成“每次 forward 建一次行，各层复用”的形式，相关 helper 全是 Triton，并且已被 `hy_v4/amd/model.py` 的基类 forward 使用（只为第一层的 rotary 模块建行）。
- HY4 Flash 的 SWA 层和 sparse 层 `rope_theta` 不同（10000 vs 10000000），`get_rope` 会返回两个不同的 rotary 模块，所以需要为每个模块各建一份行。
- 作者给出的收益（TP2，MI355X）：decode TPOT 降低 9–17%，吞吐提升 4–21%；prep 本身在 CUDA graph 下从 4231 µs 降到 335 µs（32 token）。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/models/hy_v4_flash/amd/attention.py` | `forward` 在 `positions.ndim == 2` 时调用 `fused_mrope_norm`（Q/KV RMSNorm + K rope）和 `rope_into`（Q rope，原地写）；1-D 位置保持原来的 norm + `rotary_emb` 路径 |
| `vllm/models/hy_v4_flash/amd/model.py` | `__init__` 按 `id()` 去重收集各层的 rotary 模块到 `self.rotary_embs`；`forward` 先做 embedding，再对每个 rotary 模块调用 `set_token_rope`（无 Engram 时跳过第一个，由基类 forward 负责） |
| `tests/models/hy_v4_flash/test_rocm_modules.py` | 新增 `test_attention_prepares_normed_rotated_qkv`：一个 SWA 层 + 一个 sparse 层，text / M-RoPE 位置，1 和 37 个 token，拦截 `_indexer_and_attn` 的输入与 FP32 参考比较（gfx950 only） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[HYV4FlashModel.forward] --> B[embed_input_ids]
    B --> C{engram_hash?}
    C -->|None| D[为 rotary_embs 1: 建行<br/>set_token_rope]
    D --> E[HYV4Model.forward<br/>为第一层 rotary 建行]
    C -->|有 Engram| F[为全部 rotary_embs 建行]
    E --> G[各层 HYV4FlashAttention.forward]
    F --> G
    G --> H{positions.ndim == 2?}
    H -->|是| I[fused_mrope_norm<br/>q_c/kv_c RMSNorm + k_pe rope<br/>一个 Triton kernel]
    I --> J[q_b_proj]
    J --> K[rope_into: Q rope 原地]
    H -->|否| L[q_a_layernorm / kv_a_layernorm<br/>+ rotary_emb 原路径]
    K --> M[_indexer_and_attn]
    L --> M
```

### 3.3 关键实现细节

- `set_token_rope` 用 `cache[positions].gather(...)` 为本次 forward 生成 `[T, rot_dim]` 的 cos/sin 行，并把 `(arange(T), rows)` 挂到 rotary 模块上；之后各层的 fused kernel 把它当作 1-D 位置的 cos/sin cache 使用。行的绑定通过 `eager_break_during_capture` 处理 breakable CUDA graph。
- `fused_mrope_norm` 复用 DeepSeek V3.2 的 `fused_norm_rope`（`has_indexer=False`），内部固定按 `[512, 64]` 切分 `kv_lora`，HY4 Flash 的 `kv_lora_rank=512`、`qk_rope_head_dim=64` 满足。
- 无 Engram 分支现在把已算好的 `hidden` 作为 `inputs_embeds` 传给基类，基类不会重复 embedding；基类只给 `layers[start_layer]` 的 rotary 建行，Flash 子类负责其余模块。该模型 `supports_pp = False`，所以 `start_layer == 0`，`rotary_embs[0]` 就是第一层的模块。
- AMD 实现与 `nvidia/attention.py`、`nvidia/model.py` 的同名函数逐行对照一致，差别只在 AMD 侧没有 `fused_qkv_a_proj`、没有 PP 分支和 NVIDIA 专属的 gate/allreduce 融合。

## 4. 涉及的技术原理 (Technical Principles)

- **M-RoPE（多维旋转位置编码）**：每个 token 有 T/H/W 三个位置，rope 的 32 个频率通道按 `mrope_section=[12,10,10]` 交错地取不同轴的位置。对文本 token 三轴相同，退化成普通 RoPE。因为 cos/sin 只依赖位置，一次 forward 内所有同一 theta 的层可以共享同一份“每 token 的 cos/sin 行”。
- **MLA 的 Q/K 准备**：`q_c = RMSNorm(q_a_proj(x))`，`kv = kv_a_proj(x)` 切成 512 维 `kv_c`（再做 RMSNorm）和 64 维 `k_pe`（做 RoPE）；Q 经 `q_b_proj` 后只对每个 head 的后 64 维做 RoPE。这些都是小的 element-wise 操作，decode 小 batch 时 kernel launch 开销占主导，因此融合收益显著。
- **CUDA graph 与 per-forward 状态**：行张量在 graph 捕获时也会被记录，`_bind_token_rope` 作为 eager break，保证 replay 时各层读到的是本次 forward 的行。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有 reviewer 评论或 review。
- PR 描述自己的数据较完整：15 组吞吐/TPOT（每组 4 次取后 3 次中位数，区间不重叠）、GPQA Diamond / GSM8K 精度（Welch p 0.21 / 1.00）、`VLLM_GPU_SYNC_CHECK=error` 下无同步错误，以及 FP8 checkpoint 的结果。命令都在 `<details>` 中，可以追溯。
- 作者自己指出：8192 token 的 prefill 下，“分开的 norm + `apply_mrope`”比本 PR 的路径更快（2009 vs 3044 µs），但为了与 NVIDIA 路径保持同一结构没有采用；16384/256/32 的中位 TTFT 高 18%，均值和 p99 不变。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 复用 NVIDIA 已上线的 helper；新测试覆盖两种层、text/M-RoPE；随机输入与 main 最多差 1 个 BF16 ULP |
| 性能 | Low | 长 prefill 下 prep 比另一种可选实现慢约 1 ms/forward，但仍比 main 快 4 倍；见 §7 |
| 兼容性 | Low | 只影响 ROCm 上的 HY4 Flash；gfx942 上该层尚不可用（依赖 #73233） |
| 测试覆盖 | Low | 新测试在 MI355 的 Basic Models 步骤中运行，但本 head 尚未跑过 Buildkite |
| 可维护性 | Low | “基类为第一层建行、子类为其余建行”的分工依赖 `supports_pp = False`，见 §7 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 数量 |
|---------|------|
| 【可维护性】 | 1 |
| 【性能】 | 1 |
| 【测试】 | 1 |

**📝【可维护性】`rotary_embs[1:]` 依赖“基类只为第一层建行”的隐式约定** `[已验证]`
- **问题**：`amd/model.py:104-108` 无 Engram 时跳过 `self.rotary_embs[0]`，因为 `hy_v4/amd/model.py` 的 `HYV4Model.forward` 会为 `self.layers[self.start_layer]` 的 rotary 模块建行。这只有在 `start_layer == 0`（模型 `supports_pp = False`）且 `rotary_embs[0]` 恰好是第一层的模块时才成立；NVIDIA 版本也是同样写法。
- **影响**：目前正确。如果以后开启 PP、或基类改成不再建行，`token_rope` 会在某些层触发 “set_token_rope must run before the layers” 断言，或读到上一次 forward 的行。
- **行动**：可选。建议作者在两个分支都对全部 `rotary_embs` 调用 `set_token_rope`（第一层重复建一次，代价是一次 gather），或者在注释里写明依赖 `supports_pp = False`。

**📝【性能】长 prefill 下仍有更快的实现** `[已验证]`
- **问题**：描述的 Details 中，8192 token 时分开的 norm + `apply_mrope` 为 2009 µs，本 PR 为 3044 µs；16384/256/32 的中位 TTFT 上升 18%（均值 +0.6%）。
- **影响**：相对 main 仍是净收益（12454 → 3044 µs），只是在 prefill 为主的负载下没有拿到全部收益。
- **行动**：不阻塞合入。建议作者在后续 PR 中考虑按 token 数选择路径，或在 NVIDIA 和 AMD 两边一起评估。

**📝【测试】本 head 尚未跑过 Buildkite** `[已验证]`
- **问题**：只跑了 pre-commit、DCO 等轻量检查。新测试 `test_attention_prepares_normed_rotated_qkv` 在 `models_basic.yaml` 的 MI355 步骤中，只有 gfx950 会执行。
- **行动**：建议 maintainer 合入前 `/ci run`，至少确认 `:amd: (MI355) Basic Models` 步骤通过。

## 8. 结论 (Verdict)

✅ **LGTM**：AMD 实现与 NVIDIA 路径逐行对应，复用的都是已在 NVIDIA 和 AMD 基类中使用的 Triton helper；性能和精度证据完整且可追溯。上述三条都是可选建议，合入前需要跑一次 MI355 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/models/hy_v4_flash/amd/model.py:104-108` — 📝 nit

```text
Skipping rotary_embs[0] here relies on HYV4Model.forward building the rows for layers[start_layer], which only matches rotary_embs[0] because this model has supports_pp = False. Consider calling set_token_rope for every module in both branches (one extra gather per forward), or noting the dependency in the comment, so a later PP or base-class change cannot leave a layer reading stale rows.
```

**C2** `tests/models/hy_v4_flash/test_rocm_modules.py:610-671` — 📝 nit

```text
No Buildkite job has run on this head yet. Could a maintainer trigger /ci run so the new attention test runs in the MI355 Basic Models step before merge?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. The AMD forward now mirrors the NVIDIA path line for line, reusing the shared set_token_rope, fused_mrope_norm and rope_into helpers, and the benchmark, accuracy and sync-check evidence is complete. Optional: build the rows for every rotary module instead of relying on the base forward to cover the first one, and consider a token-count switch for long prefills in a follow-up. Please run the MI355 CI before merge.
```
