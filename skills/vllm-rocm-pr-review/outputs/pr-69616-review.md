---
pr: 69616
repo: vllm-project/vllm
head_sha: 5f9942fe0f70246a8babf3cd701c36b46f9760a9
verdict: needs-work
reviewed_at: 2026-12-07T03:05:22Z
skill: vllm-rocm-pr-review
---

# PR #69616: [ROCm][Bugfix][MoE] Keep fused shared experts computed once per token under DP + EP with AG/RS dispatch

> **Author**: @llying-001 | **State**: OPEN | **Date**: 2026-11-24
> **Branch**: `u17-aiter-fused-shared-ep-main` → `main` | **Labels**: bug, rocm, ready, verified
> **Changes**: +90 -2 lines across 3 files | **ROCm 相关性**: 完全相关（AITER fused shared experts + EP，ROCm 专属路径；改动落在 CUDA/ROCm 共用的 `naive_dp_ep.py`，但有平台门控）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

在 ROCm 上开启 AITER fused shared experts（`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`）并以 DP + `--enable-expert-parallel` + AllGather/ReduceScatter（AG/RS）dispatch 运行时，shared expert 的“由哪个 EP rank 计算”标记按**源 rank 的本地行号**生成，被 all-gather 之后与聚合后的行号不再对应，于是一个 token 的 shared expert 要么在所有 rank 上被算（combine 后被加 `ep_size` 次），要么一个 rank 都不算——输出完全是乱码。本 PR 新增 `localize_fused_shared_expert_ids()`，在 naive DP/EP 的 dispatch 之后，用本 rank 的 meta buffer 对**聚合后行号**重新打标，保证每个 token 的 shared expert 恰好由一个 rank 计算。作者在 MI355X 上用 GLM-5.2-MXFP4 DP4 + EP 验证：main 冒烟 0/5（乱码），本 PR 5/5、GSM8K 0.9682。

## 2. 背景与动机 (Background & Motivation)

- AITER 的 fused shared experts 把 shared expert 当作额外的“专家列”拼进 `topk_ids`/`topk_weights`，由同一个 fused MoE kernel 一并计算，省掉一次独立的 shared-expert MLP。`init_aiter_topK_meta_data(is_EP=True)` 预先分配一块全局 meta buffer（所有层共用），在 shared-expert 列上只给 `row % ep_size == ep_rank` 的行填真实 id，其余行填 sentinel（被 expert mask 屏蔽）。
- 这一设计假设“每个 EP rank 看到的是同一批 token、同样的行号”，在 TP + EP（无 DP）下成立。但在 DP 下，naive dispatch 会 all-gather 各 DP rank 的 `topk_ids`（其中 shared 列已经按**源 rank**打过标），聚合后的第 r 行带着的是“源 rank 在源本地行号上的标记”，与聚合行号无关。
- MoRI 后端在 `config.py` 中已经直接禁止 fused shared experts（assert），AG/RS 路径此前没有任何检查，因此在 main 上会静默产出错误结果。作者在 Details 中讨论了替代方案——像 MoRI 一样直接拒绝 fused shared experts——但那会损失 fusion 收益（作者称每个 decode step 约 2.4 ms，见 §7 数字出处备注）。
- 相关 PR：#71277（MXFP4 naive DP dispatch）改动同一个 `prepare`，作者说明谁后合入谁需保留本 PR 的 localize 调用。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` (+30/-1) | 新全局 `aiter_topK_ep_shared_cols`（EP 下 = `n_shared_experts + 1`，否则 0），在 `init_aiter_topK_meta_data` 末尾赋值；新函数 `localize_fused_shared_expert_ids(topk_ids)`：用 meta buffer 的 `[:rows, -cols:]` 原地覆盖聚合后 `topk_ids` 的 shared 列 |
| `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py` (+13/-1) | 新私有 helper `_localize_shared_expert_ids`（`current_platform.is_rocm()` 门控 + 函数内 lazy import）；在 `MoEPrepareAndFinalizeNaiveDPEPModular.prepare` 与 `MoEPrepareAndFinalizeNaiveDPEPMonolithic.prepare_routed` 的两个返回分支调用 |
| `tests/kernels/moe/test_rocm_aiter_topk.py` (+46) | 新增 `test_fused_shared_expert_rows_owned_once_after_ep_dispatch`（ep_size ∈ {2, 4}）：模拟 2/4 个源 rank 的 gathered ids，断言不 localize 时“恰好一个 owner”不成立、localize 后成立 |

### 3.2 架构 / 流程图

修复前后，单个 token 的 shared expert 归属：

```mermaid
flowchart TD
    A[各 DP rank 路由<br/>router 返回 meta buffer 视图<br/>shared 列按 本地行号 % ep_size 打标] --> B[AG/RS dispatch<br/>all_gatherv topk_ids]
    B --> C{本 PR 之前}
    C -->|聚合行 r 保留源 rank 的标记| D[某 token 在所有 rank 都算 shared expert<br/>combine 后放大 ep_size 倍]
    C -->|或| E[某 token 在任何 rank 都不算 shared expert]
    D --> X[输出乱码]
    E --> X
    B --> F[本 PR：localize_fused_shared_expert_ids]
    F --> G[用本 rank meta buffer 的 前 rows 行<br/>覆盖 shared 列 → 按 聚合行号 % ep_size 打标]
    G --> H[所有 rank 看到同一聚合顺序<br/>每个 token 恰好一个 owner]
    H --> Y[combine 后结果正确]
```

naive DP/EP 中三条入口的处理差异：

```mermaid
graph LR
    N1[Modular.prepare<br/>dispatch topk_ids] -->|ROCm: localize| K[AITER fused MoE]
    N2[Monolithic.prepare_routed<br/>dispatch topk_ids] -->|ROCm: localize 两个分支| K
    N3[Monolithic.prepare<br/>dispatch router_logits] -->|接收端再路由，行号已是聚合行号，无需处理| K
```

### 3.3 关键实现细节

- `localize_fused_shared_expert_ids` 的三道 no-op 守卫：meta 未初始化或非 EP（`cols == 0`）；`topk_ids` 非 2 维或列宽不等于 meta 列宽（即该层没有 fused shared 列）。随后断言聚合行数 ≤ meta 行数，再执行 `topk_ids[:, -cols:] = meta_ids[:rows, -cols:]`（原地写入 all-gather 的输出张量，`all_gatherv` 返回新张量，不会写坏 meta buffer）。
- meta buffer 行数沿用 main 已有的 `max_num_batched_tokens * dp_size`（`expert_map_manager._init_aiter_shared_experts_topK_buffer`，本 PR 未改动）。
- 只覆盖 id 列，不动权重列：masked 行由 sentinel id 屏蔽，权重无影响。
- 平台门控放在 `naive_dp_ep.py` 的 helper 中，CUDA 路径直接返回；ROCm 上若未开启 fused shared experts，`aiter_topK_meta_data is None` 直接返回。
- 走到 `naive_dp_ep` 的入口有三个（`all2all_utils.py`）：DP 无 EP 的回退（此时 `is_EP=False`，`cols==0`，no-op）、非 XPU 的 `alltoall_batched`、以及 `allgather_reducescatter`，后两者都会受益。

## 4. 涉及的技术原理 (Technical Principles)

- **Shared expert 融合**：DeepSeek/GLM 类 MoE 每个 token 除 top-k 路由专家外还经过 1 个（或多个）shared expert。AITER 把 shared expert 拼成额外的“专家 id 列”，权重固定（或由 gate 注入），使 fused MoE kernel 一次完成 routed + shared 计算。
- **EP 下的 shared expert 去重**：EP 下每个 rank 持有 shared expert 的完整副本；若所有 rank 都对同一 token 计算 shared expert，combine（求和）后结果会被放大 `ep_size` 倍。因此 meta buffer 用“行号取模”把每个 token 分给唯一一个 rank，其余 rank 用 sentinel id 跳过。
- **AG/RS（naive）DP/EP dispatch**：各 DP（或 SP 下的 EP）rank 把本地 hidden states 与 `topk_ids/weights` all-gather 成一个全局 batch，各 rank 计算本地专家，再 reduce-scatter 回去。所有 rank 看到的聚合顺序一致——这正是 PR 能“用聚合行号重新打标”的前提。
- **Sequence-parallel MoE**：AG/RS + EP + TP>1 + DP>1 时启用（`use_sequence_parallel_moe`），每个 TP rank 只持有 `ceil(N/tp)` 个 token（`sequence_parallel_chunk` 会把 N 补齐到 tp 的倍数），dispatch 在整个 EP 组上 gather，聚合行数为 `dp * tp * ceil(N/tp)`。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 暂无人工 reviewer 的代码评论；Claude bot 因 fork PR 未执行自动 review。
- 作者在 CI 评论中归因：Buildkite #107670 剩余失败为 `(B200) FusedMoE Layer Kernels` 的 `nixl_ep` 与 `allgather_reducescatter` 两个用例（`NIXL_ERR_BACKEND`），并给出 main 上同一 job 在 build #107723 以相同方式失败的对照；`Check every test ran` 随之失败。该归因与本 PR 改动（CUDA 上 no-op）一致，可信。
- AMD CI 全部通过，含 `(MI300 DPX) MoE Kernels`、`(MI355) FusedMoE Layer Kernels`、`(MI355) DeepSeek V4 MoE Integration`、`(MI355) MoRI EP Numerics` 等；但没有任何 CI job 覆盖“多卡 DP + EP + fused shared experts”的端到端场景（作者在 Details 中已说明）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：SP（TP>1）下聚合行数可能超出 meta buffer | Medium | 见 §7 ⚠️【正确性】，新增断言把“静默错”变成“直接崩” |
| 测试覆盖：只测 helper，不测 naive DP/EP 的三处调用 | Medium | 见 §7 ⚠️【测试】 |
| 测试覆盖：端到端仅验证 DP4×TP1，未验证 TP>1（SP）与 DBO | Medium | 修复逻辑在这些拓扑下推导成立，但无实测 |
| 兼容性：CUDA / 其他 all2all 后端 | Low | `is_rocm()` 门控 + `cols==0` no-op，已核对 |
| 可维护性：依赖模块级全局单例 + 列宽启发式 | Low | 与既有 meta buffer 设计一致；与 #71277 合入顺序需协调 |
| 性能：每层每步一次小拷贝 + 函数内 import | Low | 见 §7 📝 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性 | — | 1 | — |
| 测试 | — | 1 | — |
| 性能 | — | — | 1 |
| 注释/文档 | — | — | 1 |

**⚠️【正确性】sequence-parallel（TP>1）下聚合行数可超过 meta buffer，新断言会在满批时崩溃** `[已验证]`（触发频率 `[推测]`）

- **问题**: `rocm_aiter_moe.py:129-133` 断言 `rows <= meta_ids.shape[0]`，meta 行数为 `max_num_batched_tokens * dp_size`（`expert_map_manager.py:273`）。但 AG/RS + EP + TP>1 + DP>1 时会启用 sequence-parallel MoE（`config/parallel.py: use_sequence_parallel_moe`），`sequence_parallel_chunk` 把每个 DP rank 的 N 个 token 补齐到 tp 的倍数后切分，dispatch 在 EP 组上 gather，聚合行数为 `dp * tp * ceil(N / tp)`。当 `max_num_batched_tokens` 不是 TP 的倍数且某个 DP rank 跑满批时，聚合行数 > `max_num_batched_tokens * dp_size`。具体触发：`--max-num-batched-tokens 8190 -tp 4 -dp 2 --enable-expert-parallel` + fused shared experts，满批 prefill 时聚合 2×4×2048 = 16384 行 > 16380。
- **影响**: main 上该场景虽然 shared expert 归属是错的，但不会崩；本 PR 之后会在满批 step 直接 AssertionError 使 engine 退出。默认值（2 的幂）不触发，但用户自定义 `max_num_batched_tokens` 时可能遇到。另外作者只验证了 DP4×TP1，SP 拓扑下的修复本身没有端到端证据。
- **行动**: 建议作者把 meta buffer 行数改为按聚合上界分配（例如 `cdiv(max_num_batched_tokens, tp_size) * tp_size * dp_size`，或直接按 EP 组聚合上界计算），并在 PR 描述中补一条 TP>1（SP 启用）的 DP + EP 冒烟结果。

**⚠️【测试】新单测只验证 helper，不覆盖 naive DP/EP 中的三处调用点** `[已验证]`

- **问题**: `test_rocm_aiter_topk.py:714-757` 直接调用 `localize_fused_shared_expert_ids`，而真正的修复依赖 `naive_dp_ep.py` 中 `Modular.prepare`（第 255 行）与 `Monolithic.prepare_routed` 两个返回分支（第 386、391 行）都调用 helper。任何一处调用被后续重构（例如作者提到的 #71277 改同一 `prepare`）漏掉，现有测试仍然全绿。此外，“main 上 2 个用例失败”只是因为 main 上没有 `localize_fused_shared_expert_ids` 这个符号，并不能证明测试捕获了原始 bug 的调用路径。
- **影响**: 本次修复的是“静默乱码”类 bug，回归同样是静默的；多卡 DP + EP + fused shared 没有 CI 覆盖，回归只能靠用户发现。
- **行动**: 建议作者在 `tests/kernels/moe/test_naive_dp_ep_dbo.py`（已有 mock EP group 的框架）中补一个用例：mock `get_ep_group().dispatch` 返回拼接后的 gathered ids，分别走 modular `prepare`（有/无 extra tensors）与 monolithic `prepare_routed`（有/无 scales），断言输出 shared 列已按本 rank 重新打标。

**📝【性能】`_localize_shared_expert_ids` 每次调用都执行函数内 import** `[已验证]`

- **问题**: `naive_dp_ep.py:67-74` 在每层每次 `prepare` 时执行 `from ...rocm_aiter_moe import localize_fused_shared_expert_ids`。
- **影响**: 开销仅为 `sys.modules` 查找，在 CUDA graph 回放中不出现；但 eager（prefill）路径下每层每步都多一次 Python import 语句，属于可避免的小开销。
- **行动**: 建议作者在首次调用时缓存函数引用（或在 ROCm 分支下模块级导入），保持 CUDA 侧零依赖即可。

**📝【注释/文档】描述中的 meta buffer 尺寸与 2.4 ms 收益需说明来源** `[已验证]`

- **问题**: PR 描述 Modifications 一节写“The meta buffer is sized `max_num_batched_tokens * dp_size` rows”，读起来像本 PR 的改动，实际上是 main 已有逻辑（本 PR 未改 `expert_map_manager.py`）；Details 中“fusion 每 decode step 节省 2.4 ms”没有给出测量命令或 profile 出处 `[unverified]`。
- **影响**: 前者可能让 reviewer 误以为 buffer 尺寸已为聚合场景专门调整；后者是选择“localize”而非“像 MoRI 一样直接拒绝”的主要论据，缺少出处会削弱方案取舍的说服力。
- **行动**: 建议作者把尺寸描述改为“existing sizing”，并补上 2.4 ms 的测量方式（profile / bench 命令与配置）。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — 根因分析清晰、修复最小且正确（所有 EP rank 共享同一聚合顺序，按聚合行号取模可保证唯一归属；CUDA 与其他后端无影响，AMD CI 全绿）。合入前建议修正 SP（TP>1）下 meta buffer 尺寸与新断言的冲突，并为 naive DP/EP 的调用点补上回归测试。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py:129-133` — ⚠️ comment

```text
I think this assert can fire in a valid configuration. With AG/RS + EP + TP>1 + DP>1, sequence-parallel MoE is enabled, so each DP rank pads its N tokens to a multiple of tp before chunking and the dispatch gathers over the whole EP group: the gathered size is dp * tp * ceil(N / tp). The meta buffer is only max_num_batched_tokens * dp_size rows (expert_map_manager), so e.g. --max-num-batched-tokens 8190 with tp=4, dp=2 gathers 16384 rows into a 16380-row buffer on a full batch and the engine crashes. Could you size the buffer for the gathered upper bound (e.g. cdiv(max_num_batched_tokens, tp_size) * tp_size * dp_size), and add a TP>1 DP+EP smoke run to the description, since only DP4xTP1 was validated?
```

**C2** `tests/kernels/moe/test_rocm_aiter_topk.py:714-757` — ⚠️ comment

```text
This test checks the helper in isolation, but the fix depends on the three call sites in naive_dp_ep.py (Modular.prepare and both return branches of Monolithic.prepare_routed). If one of them is dropped in a later refactor (e.g. when #71277 touches the same prepare), this test stays green and the output silently turns into garbage again, with no multi-GPU DP+EP CI to catch it. Could you add a case in tests/kernels/moe/test_naive_dp_ep_dbo.py that mocks get_ep_group().dispatch to return gathered ids and asserts the shared-expert columns are re-marked on each prepare path (with and without extra tensors / scales)?
```

**C3** `vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:67-74` — ⚠️ comment

```text
Minor: this runs a function-level import on every prepare() call, i.e. once per MoE layer per step in eager mode. It is cheap, but consider caching the function reference on first use (or importing it at module level under the ROCm branch) so the hot path only does the platform check and the call.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the clear root-cause analysis. Re-marking the gathered rows from the local meta buffer is a minimal, correct fix: every EP rank sees the same gathered order, so each token's shared experts now run on exactly one rank, and CUDA and other backends are untouched. Two asks before merge: size the meta buffer for the sequence-parallel padded gather (TP > 1), where the new assert can otherwise crash on a full batch, and add a regression test that exercises the naive DP/EP prepare paths, not only the helper. Changes needed before merge, but close.
```
