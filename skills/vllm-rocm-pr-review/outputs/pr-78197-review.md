---
pr: 78197
repo: vllm-project/vllm
head_sha: 72fa3631287296b8c61d8e327b1311687da530d1
verdict: needs-work
reviewed_at: 2026-12-29T03:36:58Z
skill: vllm-rocm-pr-review
---

# PR #78197: [DSv4.1][Spec Decode] Skip the SWA-replay-trimmed rows in the final norm and the drafter context K/V

> **Author**: @whx-sjtu | **State**: OPEN | **Date**: 2026-12-27
> **Branch**: `dsv41-replay-kept-rows` → `main` | **Labels**: speculative-decoding, deepseek, mrv2, dflash
> **Changes**: +128 -3 lines across 6 files | **ROCm 相关性**: 部分相关（ROCm 专属的 DSv4.1 `amd/` 模型与 model state + CUDA/ROCm 共享的 `decoder_replay_layers.py`、MRV2 `ModelState` 接口、DFlash speculator）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

DeepSeek-V4.1 开启 decoder SWA bounded replay 后，最后一个 KV source 层之后的层在 eager prefill step 中只对每个 prefill 的最后 `window`（V4.1-Flash 为 128）行计算，其余行的输出被 scatter 成 0。但 eager prefill step 仍然对这些"被裁掉的行"做了三件无用功：按 `[tokens, hc_mult, hidden]` 形状零填充 scatter、最终 hc collapse + RMSNorm 跑满所有行、以及 DFlash 系 drafter 在"不出 draft 的 step"里对所有行做 aux 合并 GEMM + context K/V 投影与写入。本 PR 新增两个钩子来消除这些开销：`DecoderReplayLayers.finalize`（在 scatter 之前只对 replay 行做 collapse + norm），以及 `ModelState.draft_context_rows()`（让 DFlash speculator 在 K=0 的 step 只存 replay 行的 context K/V）。两个钩子只在 ROCm 的 DSv4.1 模型 / model state 中启用，NVIDIA 路径行为不变。

## 2. 背景与动机 (Background & Motivation)

- `CacheConfig.swa_bounded_replay` 对 DeepSeek-V4.1 默认开启：cut 层（`max(kv_source_layer_ids)`）先为每一行写 KV，之后的层只在 replay batch（每个 prefill 的最后 `window` 行；离 prompt 末尾较远的 chunk 只保留 1 行）上运行，结果按行 scatter 回整个 batch。
- 作者在 MI355X 上的 DSv4.1-Flash P/D prefill 实例（DEP4，每 rank 16,384 tokens）用 eager trace 测得这部分浪费约为 ~200 ms forward 中的 1.6–1.8 ms：drafter cat + combine GEMM + 3 个 K/V 投影/写入 ~1.25 ms，零填充 + scatter ~0.3 ms，collapse + norm ~0.24 ms。
- 在 `prefill_context_kv_only` 的 P 实例上，drafter 从不出 draft，只为 decode 实例准备 context K/V，而 decode 实例只读取每个请求最后一个窗口内的位置，因此其余行的 K/V 是纯开销。
- PR 描述报告：每个 prefill forward −1.65..−1.9 ms（`vllm bench forward`，DEP4 eager）；12 个短 prompt 上 target aux / final hidden / drafter K/V 与 main 逐位一致；GSM8K-400 AL 3.522 → 3.512（同配置波动 ±0.02）。另有一组端到端 AgentX PD 数字（TTFT −21.3% 等）来自叠加了 #78188 与 UMBP node pool 的组合栈，作者明确说明本改动没有单独跑过端到端。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/models/deepseek_v41/decoder_replay_layers.py` (+21 −3，CUDA/ROCm 共享) | 新增可选 `finalize(hidden_states, pre_mix)` 钩子：eager replay batch（不在 PIECEWISE graph break 中）时把 replay 行的 `(hidden, pre_mix)` 变成最终 hidden，返回 `(final, None, *aux)`；scatter 对 `None` 输出透传 |
| `vllm/models/deepseek_v41/amd/model.py` (+19，ROCm 专属) | 新增 `_finalize_replay_rows`（`hc_collapse_triton` + `self.norm`），作为 `finalize=` 传入；有 MTP hidden buffer 或非 last PP rank 时返回 `None`（拒绝）；`forward` 在 `pre_mix is None` 时提前返回 |
| `vllm/models/deepseek_v41/amd/model_state.py` (+11，ROCm 专属) | `DeepseekV41RocmModelState.draft_context_rows()` 返回 `decoder_replay_layers.replay_batch.rows`，无 replay batch 时返回 `None` |
| `vllm/v1/worker/gpu/model_states/interface.py` (+10，共享) | `ModelState.draft_context_rows()` 默认实现返回 `None`（= 所有行） |
| `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` (+33，共享) | 新增 `_store_context_rows`：按 rows `index_select` aux hidden / positions / context slot mapping，只对这些行做 combine + `precompute_and_store_context_kv`；`propose` 在 K=0 且非 dummy run 时走这条路 |
| `tests/models/test_deepseek_v41_decoder_replay_layers.py` (+34) | `test_finalize_runs_on_the_replay_rows[declines]`：finalize 只看到 replay 行、被裁行为 0、拒绝时输出不变 |

### 3.2 架构 / 流程图

eager prefill step 的数据流（PR 之后，ROCm DSv4.1）：

```mermaid
flowchart TD
    A[prepare_attn: _prepare_replay_batch<br/>设置 layers.replay_batch.rows] --> B[layers 0..cut-1 全 batch]
    B --> C[DecoderReplayLayers.__call__<br/>cut 层 write_batch_kv 写全部行 KV]
    C --> D{in_piecewise_cudagraph?}
    D -- 是 --> E[_run_in_graph_break → _run<br/>不调用 finalize，旧路径]
    D -- 否 --> F[_run: index_select replay 行<br/>run_layers / run_graph / run_parts]
    F --> G{finalize 非空?}
    G -- 是 --> H[_finalize_replay_rows<br/>hc_collapse + RMSNorm 仅对 replay 行]
    H --> I{返回 None?<br/>MTP buffer / 非 last rank}
    I -- 否 --> J["输出 (final, None, *aux)<br/>scatter 零填充 [T, hidden]"]
    I -- 是 --> K["输出 (hidden, pre_mix, *aux)<br/>scatter 零填充 [T, hc, hidden]"]
    G -- 否 --> K
    J --> L[forward: pre_mix is None → 直接返回]
    K --> M[forward: collapse + norm 全部行]
    E --> M
```

DFlash speculator 在不出 draft 的 step（K=0）：

```mermaid
sequenceDiagram
    participant R as GPUModelRunner.sample_tokens
    participant S as DFlashSpeculator.propose
    participant MS as DeepseekV41RocmModelState
    participant D as Drafter (DSpark)
    R->>S: propose(..., num_speculative_tokens=0)
    S->>S: prepare_dflash_inputs → context_positions / context slot mapping（按 target 行对齐）
    S->>MS: draft_context_rows()
    alt replay batch 存在且非 dummy run
        MS-->>S: replay_batch.rows
        S->>S: _store_context_rows: index_select aux / positions / slots
        S->>D: combine_hidden_states(n 行) + precompute_and_store_context_kv(n 行)
    else None（NVIDIA、无 replay、dummy run）
        S->>D: 旧路径：全部 num_target_tokens 行
    end
```

### 3.3 关键实现细节

- `DecoderReplayLayers._run`：`finalize` 只在 `not in_piecewise_cudagraph()` 时调用，判断发生在 `override_forward_context(replay_batch.forward_context)` 之外，因此看的是外层 step 的 cudagraph 模式；PIECEWISE 的 graph break（`_run_in_graph_break`）不会看到 `None` 输出。
- replay batch 可能来自 replay 自身的 PIECEWISE graph（`run_graph`）或 gfx942 monokernel 的分段执行（`run_parts`）；`finalize` 对 `row_outputs[...][:num_rows]` 运算，padding 行不参与。
- 被裁行的最终 hidden 仍为 0：旧路径下 `hc_collapse(0)=0`、`RMSNorm(0)=0`，因此被裁行逐位不变；scatter 缓冲从 `[T, hc_mult, hidden]` 缩到 `[T, hidden]`。
- `forward` 中 `pre_mix is None` 成为"replay 已 finalize"的隐式标记，替代原先的 `assert pre_mix is not None`。
- `_store_context_rows` 依赖 `context_positions` / `_context_slot_mappings` 与 target batch 行一一对齐（`_prepare_dflash_inputs_kernel` 在 `ctx_start + j` 写入，`ctx_start = target query_start_loc`），因此 `index_select(0, rows)` 取到的正是被保留行的位置与 slot；PAD slot（被拒或已驱逐的块）原样保留。
- `draft_context_rows()` 返回 `self._kept_rows[:num_tokens]` 的视图；`_prepare_replay_batch` 每个 step 开头都把 `replay_batch` 重置为 `None`，`execute_model_state` 单槽保证 `sample_tokens(N)` 先于 `execute_model(N+1)`，所以不会读到下一步的 rows。
- NVIDIA 的 `DeepseekV41ModelState` 保持默认 `None`、NVIDIA 模型不传 `finalize`，共享文件改动对 CUDA 无行为变化。

## 4. 涉及的技术原理 (Technical Principles)

- **SWA bounded replay**：只用 sliding-window attention 的层，最后一个 token 的输出只依赖最后 `window` 个位置的 KV。cut 层为所有行写好 KV 后，后续层只对每个请求末尾 `window` 行计算，即可得到正确的采样 hidden。DSv4.1-Flash 的 window 为 128。
- **Hyper-connection（hc_mult）**：DSv4 系的残差流有 `hc_mult` 份拷贝（`[T, hc, H]`），最后要用 `pre_mix` 做 collapse 得到 `[T, H]`，再做 RMSNorm。本 PR 把这一步提前到 scatter 之前，只在 replay 行上执行。
- **DFlash / DSpark drafter 的 context K/V**：drafter 用 target 的 aux hidden（若干层）经 `main_proj + main_norm` 合并后，为每个 context 位置投影出 K/V 写入自己的 sliding-window cache；查询阶段只读当前位置往前 `draft_window` 个位置。`_decoder_replay_supported` 要求 drafter 全部是 sliding attention 且 window ≤ target window，这是"被裁行的 K/V 不会被读"的前提。
- **跳过 draft 的 step（K=0）**：`prefill_context_kv_only` 的 P 实例永远 K=0；共置实例上，当所有 DP rank 的所有请求都"产出的 draft 必然用不上"（非最后一个 prefill chunk，或本步是最后一个输出 token）时，scheduler 置 `skip_drafts`，runner 也以 K=0 调 `propose`。
- **Breakable PIECEWISE cudagraph**：大 PIECEWISE graph 在 replay 层处打一个 eager break，break 的输出写入固定缓冲（`_break_outputs`），因此 break 内不能返回 `None` 或改变输出个数，这也是 `finalize` 只允许在 eager 外层 step 中运行的原因。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 暂无人工 review 或 inline 评论；仅 mergify 在 2026-12-28 提示过合并冲突，作者随后 merge 了 main（head `72fa363`），`gh` 显示当前 `MERGEABLE`、`REVIEW_REQUIRED`。
- PR 描述自述：head `47015f8b5c` 把 `draft_context_rows()` 从共享的 `DeepseekV41ModelState` 挪到 `DeepseekV41RocmModelState`，ROCm 实测基于之前的 `71a3e01124`（同一方法体，通过继承生效）；作者也承认"an NVIDIA CI run is still worth having"。
- PR 描述末尾带 Claude Code 生成署名，checklist 勾选了 AI assistance；但描述对机制（为什么只改 K=0 路径、覆盖性论证、bitwise 范围）解释充分，不属于只讲动作的描述。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| speculator 只存 rows 的路径没有单测 | Medium | 见 §7 ⚠️【测试】`_store_context_rows` 无覆盖 |
| 新路径在共置实例上也会激活，但只在 P/D 上验证过 | Medium | 见 §7 ⚠️【测试】共置实例 skip_drafts 路径 |
| 未跑任何 Buildkite（CUDA / AMD）CI | Medium | 见 §7 ⚠️【测试】CI 未运行 |
| `pre_mix is None` 作为隐式 finalize 标记 | Low | 见 §7 📝【可维护性】 |
| drafter window ≤ replay window 的前提只在模型侧检查 | Low | 见 §7 📝【设计】 |
| 端到端数字来自组合栈 | Low | 见 §7 📝【注释/文档】 |
| 兼容性：NVIDIA / 其他模型 | Low | 接口默认 `None`，NVIDIA 不传 `finalize`，已验证无行为变化 |
| 性能：kept 行上的 GEMM 换了 M，tile 选择可能变化 | Low | 作者已说明末位差异只在长 prompt 的 MoE 噪声范围内 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 3 | — |
| 可维护性 | — | — | 1 |
| 设计 | — | — | 1 |
| 注释/文档 | — | — | 1 |
| 性能 | — | — | 1 |

---

**⚠️【测试】`_store_context_rows` / `draft_context_rows` 的行选择路径没有任何单测** `[已验证]`

- **问题**: 新测试 `test_finalize_runs_on_the_replay_rows` 只覆盖 `DecoderReplayLayers.finalize`。`DFlashSpeculator._store_context_rows`（`speculator.py:502-529`）与 `DeepseekV41RocmModelState.draft_context_rows`（`amd/model_state.py:123-132`）完全没有测试；仓库中 `tests/v1/spec_decode/` 下也没有任何测试调用 K=0 的 `_store_hidden_states` / `_precompute_context_kv` 路径。
- **影响**: 这条路径占了 PR 声称收益的大头（~1.25 ms）。它依赖"context 行 = target 行"的布局约定（`_prepare_dflash_inputs_kernel` 在 `ctx_start + j` 写入，ROCm mono glue 的 `draft_prepare` 也要遵守）。只要这个约定以后变了（例如 context 行改为压缩布局），或者 `_layer_group_idx` 的多 group 分支写错，drafter K/V 会被静默写到错误的 slot，只会表现为接受长度下降，CI 抓不到。
- **行动**: 建议作者补一个 CPU 可跑的单测：用 stub drafter 记录 `combine_hidden_states` / `precompute_and_store_context_kv` 的输入，对比 rows 路径与全行路径在被保留行上的 `(hidden, position, slot)` 完全一致，并覆盖 `_layer_group_idx` 为 `None` 与多 group 两种情况。

**⚠️【测试】新路径在共置（非 P/D）实例的 skip-drafts step 上也会激活，但只在 P/D 上验证过** `[已验证]`

- **问题**: `propose` 的 K=0 分支（`speculator.py:700-706`）不仅在 `prefill_context_kv_only` 下触发。在共置实例上，当所有 DP rank 的请求都满足 `Scheduler._drafts_unused`（非最后一个 prefill chunk，或本步产出最后一个 token）时，runner 也会以 `num_spec_tokens_to_schedule=0` 调用 `propose`。而 ROCm model state 只要本步有 replay batch 就返回 rows。PR 描述把适用范围写成"the P/D prefill instance"，功能验证（hash 对比、GSM8K AL）也只在 P DEP4 + D DEP4 上做过。
- **影响**: 按代码推导，共置场景同样正确：每个 chunk 保留其最后 `window` 行（或 skip-tail 之外只保留 1 行），prompt 最后 `window` 个位置总能被覆盖，drafter window ≤ target window。但这条路径从未在 drafter 自己查询的场景（最后一个 chunk 那一步出 draft，并读取更早 chunk 写入的 context K/V）中实测过。如果覆盖论证有遗漏，表现会是共置 DSpark 的接受长度下降，而不是报错。
- **行动**: 建议作者在描述里注明共置实例的 skip-drafts step 也走这条路径，并补一次共置 DSv4.1-Flash + DSpark、长 prompt 多 chunk 的接受长度对比（main vs PR）。

**⚠️【测试】PR 未跑任何 Buildkite CI（AMD 与 NVIDIA 都没有）** `[已验证]`

- **问题**: 当前 checks 只有 pre-commit、DCO、docs 等，没有任何 Buildkite job（PR 没有 `ready` 标签）。改动涉及 `vllm/models/deepseek_v41/`，按 `.buildkite/test_areas/models_basic.yaml` 会触发 `:amd: (MI355) Basic Models (Other)`（包含 `test_deepseek_v41_decoder_replay_layers.py` 与 `test_deepseek_v41_amd_replay_forward.py`）以及对应的 NVIDIA job。共享的 `decoder_replay_layers.py` 也被 NVIDIA 模型使用。
- **影响**: 作者的单测结果来自本地 MI355X 跑的旧 head `71a3e01124`；最新 head 包含一次 merge main，以及 `draft_context_rows` 挪到 ROCm 子类的改动，这些都没有经过 CI 验证。作者自己也说 NVIDIA 后端的 replay-layer 测试需要 NVIDIA CI。
- **行动**: 建议作者请 maintainer 加 `ready` 标签，确认 AMD MI355 与 NVIDIA 的 Basic Models (Other) 两个 job 在当前 head 上都通过后再合入。

**📝【可维护性】`pre_mix is None` 被用作"replay 已 finalize"的隐式标记** `[已验证]`

- **问题**: `amd/model.py:1188-1193` 用 `if pre_mix is None: return hidden_states` 替代了原先在 collapse 前的 `assert pre_mix is not None`。此外，`DecoderReplayLayers._run_in_graph_break` 对输出调用 `torch.empty_like(out)` / `buf.copy_(out)`，不能处理 `None`；目前它之所以安全，只是因为 `_run` 里另有一个 `in_piecewise_cudagraph()` 判断。
- **影响**: 今后任何让 `pre_mix` 在末端为 `None` 的新路径，都会静默跳过 collapse + norm，返回 `[T, hc, H]` 的未归一化 hidden，不再像过去那样被 assert 拦下。
- **行动**: 建议作者用显式标志表达 finalize 状态（例如 replay 层返回或设置 `finalized`，`forward` 里 `assert pre_mix is not None or finalized`），并在 `_run_in_graph_break` 中断言输出不含 `None`。

**📝【设计】`draft_context_rows` 的正确性前提（drafter window ≤ replay window）只在模型侧检查** `[已验证]`

- **问题**: 共享接口 `ModelState.draft_context_rows`（`interface.py:291-299`）的契约是"sliding-window drafter whose window fits that subset"，但 `DFlashSpeculator` 无条件信任返回的 rows。目前这个前提只由 `DeepseekV4Model._decoder_replay_supported` 保证（drafter 全部为 sliding attention 且 window ≤ target window，否则不建 replay 层）。
- **影响**: 今天是安全的。但如果以后别的模型 state 实现了这个钩子，或者 `_decoder_replay_supported` 的条件放宽了，drafter 会静默缺少 context K/V。
- **行动**: 建议作者在 `DeepseekV41RocmModelState.draft_context_rows` 的注释里指向 `_decoder_replay_supported` 的具体条件；或者在 speculator 首次拿到非 `None` rows 时断言 drafter 配置满足 sliding window 条件。

**📝【注释/文档】性能数字的来源与归因** `[已验证]`

- **问题**: 核心数字（每个 prefill forward −1.65..−1.9 ms）来自 `vllm bench forward`，但描述没有给出完整命令行和日志；AgentX 端到端数字（prefill −7.9%、TTFT −21.3% / p90 −26.1%）来自叠加了 `prefill_context_kv_only`、UMBP node pool 与 #78188 的组合栈，作者也写明本改动没有单独跑过端到端。
- **影响**: 读者容易把组合栈的 TTFT 收益算到本 PR 头上；目前这些数字只能视为未经核实。
- **行动**: 建议作者附上 `vllm bench forward` 的完整命令与原始输出，并把组合栈的端到端数字单独放到"context"小节，或者删掉。

**📝【性能】`_store_context_rows` 对每个 aux 层分别 `index_select` 后再拼接，多了一次拷贝** `[已验证]`

- **问题**: `speculator.py:514` 写的是 `_concat_columns([h.index_select(0, rows) for h in aux_hidden_states])`。`_concat_columns` 本身在 aux 是同一缓冲的相邻列切片时零拷贝，但先逐层 `index_select` 会产生 L 个临时张量，之后再 `torch.cat` 一次。
- **影响**: 只作用于被保留的行（每个请求约 128 行），开销很小，但与本 PR 省开销的目标不一致。
- **行动**: 可以考虑改为 `_concat_columns(aux_hidden_states).index_select(0, rows)`，只拷贝一次。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

数据流经核对是正确的：被裁行在旧路径下的最终 hidden 本来就是 0，context 行与 target 行一一对齐，replay rows 能覆盖 drafter 窗口会读到的全部位置，PIECEWISE graph break 与 NVIDIA 路径都不受影响，未发现阻塞性问题。需要补的是验证：speculator 只存 rows 的路径缺单测，共置实例的 skip-drafts 场景没有实测，当前 head 也没有跑过 AMD / NVIDIA CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:502-529` — ⚠️ comment

```text
`_store_context_rows` is where most of the claimed saving comes from, but it has no unit test; the new test only covers `DecoderReplayLayers.finalize`. Its correctness relies on context rows being laid out exactly like target rows (`ctx_start + j` in `_prepare_dflash_inputs_kernel`, and the same in the ROCm `draft_prepare` glue), so a later layout change would silently write drafter K/V to the wrong slots and only show up as lower acceptance. Could you add a CPU test with a stub drafter that checks the rows path and the all-rows path pass the same (hidden, position, slot) for the kept rows, for both the single-group and the `_layer_group_idx` cases?
```

**C2** `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:700-706` — ⚠️ comment

```text
This branch is not limited to `prefill_context_kv_only`: on a co-located instance the runner also proposes with K=0 whenever the scheduler sets `skip_drafts` (every scheduled request on every DP rank is a non-final prefill chunk or at its last token), and the ROCm model state returns rows whenever a replay batch exists. By my reading the coverage argument still holds there, but the functional and GSM8K validation was P/D only. Could you mention this in the description and run one co-located DSv4.1-Flash + DSpark acceptance comparison with long, multi-chunk prompts?
```

**C3** `vllm/models/deepseek_v41/amd/model.py:1188-1193` — ⚠️ comment

```text
`pre_mix is None` now silently means "the replay batch already collapsed and normed", where it used to hit `assert pre_mix is not None`. Any future path that ends with `pre_mix` None would return un-normed `[T, hc, H]` hidden states without an error. Also, `_run_in_graph_break` cannot handle a None output, and it is only safe because `_run` checks `in_piecewise_cudagraph()` separately. Consider an explicit `finalized` flag (asserted here) and an assertion in `_run_in_graph_break` that no output is None.
```

**C4** `vllm/models/deepseek_v41/amd/model_state.py:123-132` — ⚠️ comment

```text
This is only correct because `_decoder_replay_supported` refuses replay unless the drafter is all sliding attention with a window no larger than the target's; the speculator trusts these rows unconditionally. Could you reference that condition explicitly here (or assert it once when rows are first returned), so a later relaxation of `_decoder_replay_supported` cannot silently drop context K/V the drafter reads?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, the data flow checks out: trimmed rows were already zero after collapse and norm, context rows map one-to-one to target rows, the kept rows cover every position the drafter's window reads, and the PIECEWISE break and NVIDIA paths are untouched. Before merging, please add a unit test for the rows-only context K/V store in the DFlash speculator, validate the co-located skip-drafts case (it also takes this path, not only prefill_context_kv_only), and get the AMD MI355 and NVIDIA Basic Models CI green on the current head. Approve once these are done.
```
