---
pr: 77710
repo: vllm-project/vllm
head_sha: 98c5b2a96567abd663a8be36f283174c9bc7426f
verdict: needs-work
reviewed_at: 2026-12-28T04:09:36Z
skill: vllm-vit-cg-pr-review
main_sha: 54247c01c8
---

# PR #77710: [Bugfix][MM][CUDAGraph] Clean up EncoderCudaGraphManager on capture failure and add recapture tests

> **Author**: @jiangkuaixue123 | **State**: OPEN（非 draft，无 `ready` 标签，上游 GPU CI 未运行） | **Date**: 2026-12-25
> **Branch**: `fix/encoder-cudagraph-capture-cleanup-and-recapture` → `main` | **Labels**: bug, multi-modality, nvidia
> **Changes**: +233 -10 lines across 3 files | **ViT CG 相关性**: 完全相关 | **类型**: Bugfix（框架：`EncoderCudaGraphManager`）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ViT CUDA graph review 意见（对照 vllm main `54247c01c8`）。

---

## 1. 总结 (Summary)

本 PR 修改 `EncoderCudaGraphManager.capture()` 的生命周期处理：capture 开始时先调用 `clear()`，并把捕获循环包进 `try/except BaseException`，失败时再 `clear()` 后重新抛出，避免中途失败后残留 `graph_pool`（使 `is_captured()` 误报为 True）、部分 `budget_graphs` 和共享前缀 buffer。另外新增两个 manager GPU 单测（中途失败后的清理与重试、`clear()` 后重捕获与不经 `clear()` 的直接重捕获），以及一个 120 行的 E-only e2e 测试：用 Qwen3.5-0.8B 在同一个 runner 上清理并重新捕获，通过 merger 上的 forward hook 在图内累加计数器，证明新录制的图确实被 replay。manager 改动正确且很小；主要问题是 e2e 测试覆盖的是 main 上没有生产调用方的路径，且实现依赖较多内部结构，CI 成本与价值不成比例。

## 2. 背景与动机 (Background & Motivation)

作者把本 PR 定位为 encoder CUDA graph 生命周期安全的前置工作，关联三个 RFC：#73184（engine 热重载与计划内热重启）、#75179（EPD 场景下多模态 encoder 与 ECConnector 的热重载，作者本人提出）、#77119（Model Runner V2 的 CUDA graph 生命周期）。三者在本报告时均为 OPEN。

描述中的问题：`capture()` 在捕获任何 budget 前就设置 `self.graph_pool`，而 `is_captured()` 只检查 `graph_pool is not None`。如果在捕获了至少一个 budget 后失败，manager 会处于"半捕获"状态；不经 `clear()` 直接再次 `capture(new_pool)` 时，`_capture_budget_graph` 会复用上一个 pool 下分配的共享前缀 buffer。

验证：1× H20-3e，PyTorch 2.14 + CUDA 13.0。修复前两个新单测失败，修复后 `test_encoder_cudagraph.py` 全部 203 个通过，新 e2e 用例在 46.9 s 内通过。本 PR 不涉及性能声明。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/v1/worker/encoder_cudagraph.py` (+15 -10) | `capture()`：模态检查后先 `self.clear()`；budget 循环包进 `try ... except BaseException: self.clear(); raise` |
| `tests/v1/cudagraph/test_encoder_cudagraph.py` (+98) | `test_clear_releases_graphs_and_pool` 增加 `is_captured()` 与 `_shared_*` 已清空的断言；新增 `test_capture_failure_cleans_up_partial_state_and_allows_retry`（第二个 budget 注入失败 → 全部清空 → 重试后与 eager 一致）与 `test_recapture_after_clear_and_direct_recapture`（clear 后重捕获、保留的旧输出不被改写、直接重捕获时共享 buffer 被替换）；`SimpleMockViTModel` 增加 `get_max_frames_per_video()` |
| `tests/models/multimodal/generation/test_vit_cudagraph.py` (+120) | 新增 `_check_eonly_recapture` 与 `test_eonly_encoder_recapture_replays_fresh_image`（`core_model`、Qwen3.5-0.8B、`mm_encoder_only=True`、budget `[64, 160]`） |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[capture graph_pool] --> B{config.modalities 为空?}
    B -- 是 --> R[记录日志并返回]
    B -- 否 --> C[本 PR 新增: self.clear<br/>丢弃旧图 / graph_pool / 共享前缀 buffer]
    C --> D[self.graph_pool = graph_pool]
    D --> E[try: 按 path → budget 从大到小 → capture_axes<br/>_capture_budget_graph]
    E -- 全部成功 --> F[日志: capture complete<br/>is_captured = True]
    E -- 任意异常 --> G[本 PR 新增: except BaseException<br/>self.clear 后 raise]
    G --> H[is_captured = False<br/>budget_graphs / _shared_* 为空]
```

```mermaid
sequenceDiagram
    participant T as e2e 测试 (_check_eonly_recapture)
    participant ER as EncoderRunner
    participant M as EncoderCudaGraphManager
    T->>ER: encode(old) 走首次捕获的 64 档图
    T->>ER: encoder.clear()
    T->>ER: eager 计算 fresh/larger/oversized 参考输出
    T->>ER: 在 visual.merger 上挂 hook 后 runner.capture_model()
    Note over M: hook 仅在 capturing 时执行，<br/>把 replays[slot].add_(1) 录进新图
    T->>ER: encode(fresh) → replays == [1,0]
    T->>ER: encode(old) 命中 encoder cache → 计数不变
    T->>ER: encode(larger) → replays == [1,1]
    T->>ER: encode(oversized 192 token) → eager，graph_misses+1
    T->>ER: finally: synchronize + clear，再释放计数器张量
```

### 3.3 关键实现细节

- 入口处的 `clear()` 放在模态检查之后，因此不支持任何模态的模型调用 `capture()` 时不会清掉已有状态（此时本来也没有状态）。
- `except BaseException` 覆盖 `KeyboardInterrupt` 等，清理后原样重新抛出，不吞异常。
- `graph_pool` 赋值与"捕获图数量过多"的 warning 位于 `try` 之外；这两步实际不会抛异常，不影响正确性。
- 单测的失败注入覆盖 `prepare_encoder_cudagraph_capture_inputs`：`_BUDGETS[-1]` 先捕获成功，填充 `budget_graphs` 与共享 buffer，`_BUDGETS[0]` 再抛出，正好构造出修复前的"半捕获"状态。
- e2e 测试的计数器思路很巧妙：hook 只在 `torch.cuda.is_current_stream_capturing()` 时把 `add_(1)` 录进图，所以只有 replay 新录制的图才会让计数增加，encoder cache 命中、旧图和 eager 都不会。

## 4. 涉及的技术原理 (Technical Principles)

**Encoder CUDA graph 的 manager 状态**：`EncoderCudaGraphManager` 为每个 path、每个 token budget、每组 capture axis 键录制一张图，所有图共享 `capture()` 传入的私有 memory pool。#65084 之后，同一 `(path, axis_keys)` 下的各 budget 图共享一组前缀输入/输出 buffer（`_shared_input_buffers` / `_shared_output_buffers` / `_shared_input_keys`）：按 budget 从大到小捕获，第一张（最大的）图分配 buffer，较小的图复用其前缀。因此这些 buffer 的生命周期与 pool 绑定。若换了新 pool 却复用旧 buffer，新图会读写旧 pool 之外分配的张量；旧 pool 释放后这些地址的归属就不确定了。

**main 上的重捕获路径**：V2 runner 启动时，若 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`（默认）且需要捕获，`profile_cudagraph_memory()` 会先以 `profile_only=True` 走一遍 `capture_model()`（含 encoder 图），然后 `_teardown_profiling_state()` 调用 `encoder_runner.clear()`，再进行正式捕获。所以对完整 runner 来说，"clear 后重捕获"在每次启动时都会发生，现有的 graph-vs-eager e2e 测试已间接覆盖。`MMEncoderModelRunner`（E-only）的 `needs_cudagraph_capture()` 返回 False；在 `cudagraph_mode=NONE` 下 profiling 直接返回 0，所以 E-only 实例在 main 上只捕获一次，没有重捕获路径。

**捕获失败后能否继续**：main 上 `capture_model()` 的调用方都不会捕获异常后继续运行，worker 初始化会直接失败。因此"半捕获的 manager 被 `execute_mm_encoder()` 当作可用"在当前 main 上不可达，只有未来的热重载 / 重试逻辑（#75179、#77119）会触发。本 PR 的价值在于为这些工作提供一个"capture 要么完整成功，要么不留状态"的不变式。

## 5. 评论区讨论亮点 (Discussion Highlights)

截至本报告，PR 没有任何评论或 review。上游只跑了 pre-commit / DCO / readthedocs 等轻量检查（全部通过）；没有 `ready` 标签，GPU CI（`cuda.yaml` 中的 manager 单测、`models_multimodal.yaml` 中的 `core_model` 多模态用例）尚未运行。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：manager 改动 | 低 | 只在 capture 入口与异常路径调用已有的 `clear()`，稳态 `execute()` / `_run_budget_graph()` 不变，没有新增 host 同步 |
| 测试/CI：e2e 用例的范围与成本 | 中 | 见「E-only 重捕获 e2e 测试覆盖的是 main 上没有调用方的路径」 |
| 可维护性：e2e 依赖内部结构 | 中 | 同上；依赖 `model_state.encoder_runner.encoder_cache`、`model.visual.merger`、`path_token_budgets` 等内部名称 |
| 兼容性：入口 `clear()` 与在途 replay | 低 | 入口 `clear()` 会在不同步的情况下销毁旧图并释放旧 pool。main 上 `clear()` 本来就是这个语义，且现有调用点（profiling teardown 先 `synchronize()`，`EncoderRunner.capture()` 在 `graph_capture` 内）都在空闲时调用，不是本 PR 引入的问题；后续热重载调用方需要保证先同步 |
| PR 定位 | 低 | 见「描述把防御性加固写成了 bugfix」 |

---

## 7. Review 意见 (Findings)

对照 vllm main `54247c01c8`（PR 只有两个提交，与 main 无冲突；协议与 manager 接口与 main 一致）。

| 意见类型 | 数量 |
|---------|------|
| 【测试】 | 1 |
| 【注释/文档】 | 1 |
| 【可维护性】 | 1 |

### ⚠️ 建议修复

**⚠️【测试】E-only 重捕获 e2e 测试覆盖的是 main 上没有调用方的路径，CI 成本与维护成本偏高** `[已验证]`
- **问题**：`tests/models/multimodal/generation/test_vit_cudagraph.py:1184-1301` 新增 120 行的 `core_model` 用例，额外启动一个 Qwen3.5-0.8B E-only 引擎（作者本地 46.9 s）。它手动调用 `encoder.clear()` 和 `runner.capture_model()`，但 main 上 E-only runner 从不重捕获（`needs_cudagraph_capture()` 为 False，`cudagraph_mode=NONE` 时 profiling 直接返回）。完整 runner 的"clear → 重捕获"每次启动都会经过 profiling teardown，已有的 graph-vs-eager e2e 测试已经覆盖。本 PR 实际修改的 manager 行为（入口清理、失败清理、直接重捕获换 buffer）已由新增的两个 GPU 单测完整覆盖。此外，该用例深度依赖内部结构：`runner.model_state.encoder_runner.encoder_cache.add_request/remove_request`、`model.visual.merger` 的输出行数等于 budget、`path_token_budgets == {"default": [64, 160]}`，以及在图内录制计数器张量并手动管理其生命周期。
- **影响**：每次多模态 `core_model` CI 都要多一次模型加载，验证的却是目前没有生产调用方的生命周期；任何 encoder cache / runner / Qwen3.5 视觉塔的内部重构都可能让它失败，维护负担落在无关 PR 上。
- **行动**：建议作者把这个 e2e 用例从本 PR 移除，等 #75179 / #77119 的实际热重载或重捕获入口落地时，再随该入口一起加入，并且通过公开的生命周期 API 驱动，而不是直接操作 `encoder_runner` 内部。如果 maintainer 希望现在就保留，至少应复用 `test_eonly_vit_cudagraph_outputs` 已有的骨架，删掉与 manager 修复无关的断言（encoder cache 命中、oversized eager 回退在现有测试中已覆盖）。

### 📝 建议 / 备注

**📝【注释/文档】描述把防御性加固写成了 bugfix** `[已验证]`
- **问题**：描述称失败后的半捕获状态会让 `EncoderRunner.execute_mm_encoder()` 把 manager 当成可用。但 main 上没有任何调用方会在 `capture_model()` 抛异常后继续运行；所有重捕获路径（`_teardown_profiling_state()`、shutdown）在 `capture()` 之前都已经调用 `encoder_runner.clear()`。
- **影响**：reviewer 可能会去找一个在当前 main 上并不存在的线上故障；`[Bugfix]` 标签也会让这个改动在 release note 里被误读。
- **行动**：建议作者在描述中说明这是为 #75179 / #77119 的重捕获和重试场景提供的不变式（"capture 要么完整成功，要么不留状态"），说明当前 main 上不可触发，并考虑把标题前缀改为 `[MM][CUDAGraph]` 或 `[Misc]`。代码本身可以照现在的样子合入。

**📝【可维护性】`SimpleMockViTModel.get_max_frames_per_video()` 的必要性没有说明** `[推测]`
- **问题**：第二个提交给 `SimpleMockViTModel`（`tests/v1/cudagraph/test_encoder_cudagraph.py:552-553`）加了 `get_max_frames_per_video()`，提交信息说是为了让失败注入子类"满足 `SupportsEncoderCudaGraph`"。但该 mock 显式继承协议类，会继承协议里的默认方法；main 上的同一个 mock 没有这个方法，并且能通过现有测试。
- **影响**：给 mock 加了一个当前测试未必需要的方法；如果它是为某个类型检查器服务，原因应该写进提交信息。
- **行动**：建议 review 时追问是哪个检查（运行时 `isinstance` 还是 mypy）要求加这个方法；如果去掉后新测试仍能通过，建议删除。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK** — manager 改动正确、最小：入口与失败路径都复用已有的 `clear()`，稳态路径不变；两个新单测精准地构造出修复前的半捕获状态和跨 pool 复用共享 buffer 的场景。需要处理的是 120 行 E-only e2e 用例：它验证的是 main 上没有调用方的重捕获路径，又依赖大量内部结构，建议移到真正引入重捕获入口的 PR。同时把描述改成防御性加固的定位。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/models/multimodal/generation/test_vit_cudagraph.py:1254-1258` — ⚠️ comment

```text
I suppose this e2e case is better left to the PR that actually adds an encoder recapture entry point. On main the E-only runner never recaptures (`needs_cudagraph_capture()` is False and profiling returns early with `cudagraph_mode=NONE`), and the full runner already goes through clear + recapture on every startup via `_teardown_profiling_state()`, which the existing graph-vs-eager tests cover. The manager behavior changed here is fully covered by the two new unit tests in `test_encoder_cudagraph.py`. Meanwhile this case adds one more model load to the multimodal core_model CI and depends on many internals (`encoder_runner.encoder_cache`, `visual.merger`, an in-graph counter). Could we drop it from this PR and add it together with #75179 / #77119, driven through the public lifecycle API?
```

**C2** `vllm/v1/worker/encoder_cudagraph.py:335` — 📝 comment

```text
The change itself looks good to me. QQ: on current main, is there any caller that keeps running after `capture()` raises, or that recaptures without calling `clear()` first? As far as I can see, every recapture path (`_teardown_profiling_state()`, shutdown) already clears first, so this is hardening for the upcoming recapture/retry work rather than a reachable bug. Could you mention that in the description, so the "capture either fully succeeds or leaves no state" invariant is clear to reviewers?
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the cleanup. Clearing at the start of capture() and on failure reuses the existing clear(), leaves the steady-state path untouched, and the two new unit tests reproduce the half-captured state and the cross-pool shared-buffer reuse precisely. The main ask is to drop the E-only recapture e2e case: main has no E-only recapture path yet, the full runner already recaptures after profiling, and the case adds a model load to CI while relying on many internals. Please also describe this as hardening for the recapture work in #75179 / #77119. LGTM on the manager change once the test scope is settled.
```
