---
pr: 77194
repo: vllm-project/vllm
head_sha: d9cf38c58970f49e5723aab51f6faab23b8a083d
verdict: lgtm
reviewed_at: 2026-12-28T07:32:26Z
skill: vllm-rocm-pr-review
---

# PR #77194: [Bugfix][Multimodal] Sort modality sets in MultiModalBudget for deterministic TP order

> **Author**: @pbhfcycssjlmm | **State**: OPEN | **Date**: 2026-12-23
> **Branch**: `fix/mm-budget-deterministic-modality-order` → `main` | **Labels**: bug, multi-modality, batch-invariance
> **Changes**: +60 -4 lines across 2 files | **ROCm 相关性**: 不相关（多模态通用代码，CUDA / ROCm 行为一致，无 ROCm 专属路径）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见。
> 静态 review，未运行任何 PR 代码。PR head `d9cf38c589`，merge base `cbf4ad9817`；merge base 之后 main 上没有改动 `encoder_budget.py` 或它的测试文件。

---

## 1. 总结 (Summary)

`MultiModalBudget.__init__` 用 set comprehension 构造 `tower_modalities` 和 `embed_only_modalities`，然后据此生成 `mm_max_toks_per_item` 等按 modality 索引的 dict。Python 对字符串的 hash 是按进程随机化的，所以 `spawn` 启动的各个 TP worker 中，这些 dict 的 key 顺序可能不同。凡是按这个顺序逐个 modality 运行 encoder 的地方，各 rank 可能在同一时刻跑不同的 modality，导致 TP collective 的形状不一致，进而崩溃或卡住。本 PR 在构造这些 dict 之前，把三个 modality 集合各排序一次，并补了一个单测。

## 2. 背景与动机 (Background & Motivation)

- `vllm serve` 用 `spawn` 启动 worker。每个子进程的 `PYTHONHASHSEED` 是随机的，所以 `{"image", "video"}` 的迭代顺序在不同 rank 之间可能不一样。reviewer @wguo7 实测：20 个 spawn 进程中，12 个是一种顺序，8 个是另一种；fork 进程则全部一致。
- 依赖这个 dict 顺序并且会运行 encoder 的循环有三处：
  - `get_dummy_encoder_profile_modality_inputs`：会跳过已经 profile 过的 modality，所以至少要有三种 modality 才会出现分歧，例如 Qwen2.5-Omni。
  - `kernel_warmup._run_flashinfer_autotune_mm_encoder`：默认关闭。
  - `encoder_output_width._measure_on_worker`：encoder cache producer 使用。
- 另外，`encoder_cache_manager.py:543` 的 `max(..., key=...)` 在 token 数相同时取迭代中第一个出现的 modality，本 PR 之后这个结果也变成确定的了。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/multimodal/encoder_budget.py` | `active_modalities` 改为 `sorted(...)`；新增 `sorted_tower_modalities`、`sorted_embed_only_modalities`；`mm_counts`、日志和 `tower_mm_max_toks_per_item` 都改用排序后的序列 |
| `tests/multimodal/test_encoder_budget.py` | 新增 `test_multimodal_budget_sorts_modality_order_deterministically`：mock `get_mm_max_toks_per_item`，让它按逆序返回，断言 `mm_counts` 和三个 dict 的 key 顺序都是 `["audio", "image", "video"]` |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[supported_mm_limits<br/>dict, 顺序确定] --> B[set comprehension<br/>tower / embed_only]
    B -->|main: 顺序随进程 hash 种子变化| C[mm_max_toks_per_item]
    B -->|本 PR: sorted| C2[mm_max_toks_per_item<br/>字母序]
    C2 --> D1[get_dummy_encoder_profile_modality_inputs]
    C2 --> D2[kernel_warmup 自动调优]
    C2 --> D3[encoder_output_width 测量]
    D1 & D2 & D3 --> E[各 TP rank 按相同顺序运行 encoder<br/>collective 对齐]
```

### 3.3 关键实现细节

- 排序只在 `__init__` 中做一次，不影响运行时开销。
- `active_mm_max_toks_per_item` 原本就按 `active_modalities` 迭代，现在 `active_modalities` 是排好序的 list，所以 `compute_mm_encoder_budget` 的输入顺序也固定了。不过该函数只取 max/sum，结果本来就与顺序无关。
- 新的顺序是字母序，不是模型在 `supported_mm_limits` 中声明的顺序，见 §7。

## 4. 涉及的技术原理 (Technical Principles)

- **Python hash 随机化**：从 3.3 开始，`str` 的 hash 按进程加盐（`PYTHONHASHSEED`）。`set` 的迭代顺序取决于 hash，`dict` 则保持插入顺序。所以从 set 构造的 dict，顺序会继承 set 在当前进程里的随机顺序。
- **TP collective 的对齐要求**：TP 下的 encoder forward 每个 rank 都要做 all-reduce/all-gather。如果各 rank 在同一步跑的是不同 modality，张量形状或 collective 次数就对不上，会表现为卡住或报形状错误。
- **spawn 与 fork**：fork 出的子进程继承父进程的 hash 种子，所以顺序一致；spawn 是新解释器，每个进程各自重新加盐。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **@wguo7（APPROVED）**：
  - 在 CPU 上实测：main 上，Qwen3-VL-4B 的 `mm_max_toks_per_item` 出现 2 种顺序，Qwen2.5-Omni-7B 出现 4 种；本 PR 后都只剩 1 种。
  - 新测试在 main 的 `encoder_budget.py` 上用 4 个种子都会失败，本 PR 上通过。
  - 指出描述不够准确：只有 image + video 两种 modality 时，dummy profile 路径不会分歧，至少需要三种；另外两处会运行 encoder 的循环在两种 modality 时就可能分歧，本 PR 同样修复了它们。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性 | Low | 只是给原本不确定的顺序定了一个确定顺序；下游只依赖 key 集合或 max/sum，不依赖某个特定顺序 |
| 兼容性 | Low | 在 token 数相同时，`encoder_cache_manager` 选中的 modality 会从“随机”变成“字母序靠前的那个”，属于更好的行为 |
| 测试覆盖 | Low | 单测是 mock 的；没有多 GPU 的端到端复现；本 PR 尚未跑 Buildkite |
| ROCm | 无 | 通用代码，ROCm 与 CUDA 行为相同 |

---

## 7. Review 意见 (Findings)

非 ROCm 相关，已跳过 ROCm 专项规则。

| 意见类型 | 数量 |
|---------|------|
| 【可维护性】 | 1 |
| 【注释/文档】 | 1 |
| 【测试】 | 1 |

**📝【可维护性】直接按 `supported_mm_limits` 的声明顺序构造 list，可以省掉三个排序变量** `[已验证]`
- **问题**：`encoder_budget.py:76-88` 的 set comprehension 遍历的就是 `supported_mm_limits` 这个顺序确定的 dict，问题只是出在把结果放进了 set。现在的改法是先建 set，再排序成三个新变量（`:90-92`），并在三处改用新变量名，`tower_modalities` 和 `embed_only_modalities` 这两个 set 仍留在作用域内，后续代码容易误用。
- **行动**：建议作者把两个 set comprehension 改成 list comprehension（两者互斥，`active_modalities = tower + embed_only` 不会重复），这样既能去掉三个新变量，又能保留模型声明的 modality 顺序。如果坚持用字母序，也可以直接 `sorted({...})`，原地覆盖原变量名。

**📝【注释/文档】PR 描述夸大了两种 modality 时的影响，也漏列了真正受影响的路径** `[已验证]`
- **问题**：描述说 image + video 两种 modality 时 dummy profile 就会出现 collective 不一致。实际上该函数会跳过已经 profile 过的 modality，所以至少要三种才会分歧（@wguo7 已指出）。只有两种 modality 时会分歧的是 `kernel_warmup` 的 autotune 循环和 `encoder_output_width._measure_on_worker`，描述里没有提到。描述中 “100% backward compatibility” 这类说法也缺少依据。
- **行动**：建议作者按 reviewer 的结论更新描述，列出这三处受影响的循环和各自的触发条件（模型、flag），方便日后追溯问题。

**📝【测试】尚未跑过任何 Buildkite job** `[已验证]`
- **问题**：本 head 上只跑了 DCO、mergify 等轻量检查，没有 pre-commit，也没有 Buildkite。新单测依赖 `SchedulerConfig(...)` 的构造参数，是否与当前 main 一致，还需要 CI 确认。
- **行动**：建议 maintainer 在合入前 `/ci run`，至少跑一次多模态相关的 step（例如 Multimodal Processor）和 pre-commit。

## 8. 结论 (Verdict)

✅ **LGTM**：修复方向正确，改动小，零运行时开销，已有 reviewer 在真实 processor 上验证。上面三条都是可选建议，只是合入前需要先跑一次 CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/multimodal/encoder_budget.py:90-92` — 📝 nit

```text
The set comprehensions above already iterate supported_mm_limits, which has a fixed order, so the nondeterminism comes only from collecting into a set. Consider building tower_modalities and embed_only_modalities as lists (they are disjoint, so active_modalities = tower + embed_only has no duplicates). That keeps the model's declared modality order and avoids keeping both the original sets and three sorted copies in scope.
```

**C2** `tests/multimodal/test_encoder_budget.py:49-100` — 📝 nit

```text
Nit: no Buildkite job or pre-commit has run on this head yet. Could a maintainer trigger /ci run, at least for the multimodal steps, so the new test's SchedulerConfig construction is checked against current main before merge?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
LGTM. Sorting the modality sets once in MultiModalBudget makes mm_max_toks_per_item identical across spawned TP workers, which fixes the per-rank order divergence in dummy encoder profiling, the FlashInfer encoder autotune loop and the encoder output width measurement, at no runtime cost. Optional: build the modality lists from supported_mm_limits instead of sorting sets, and update the description to list the affected loops (two modalities are not enough to diverge in dummy profiling). Please run CI before merge.
```
