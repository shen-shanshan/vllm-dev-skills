---
pr: 65923
repo: vllm-project/vllm
head_sha: 9c69fd2b17042199f3a09ab0b0f17b5870b9ca75
verdict: needs-work
reviewed_at: 2026-12-09T09:54:11Z
skill: vllm-rocm-pr-review
---

# PR #65923: [ROCm][MORI IO]Moriio hybrid load failure

> **Author**: @amd-weisun（另有 @AndreasKaratzas 推送的 12 个提交） | **State**: OPEN（MERGEABLE） | **Date**: 2026-11-05（head 于 2026-12-08 合并 main）
> **Branch**: `amd-weisun:moriio-hybrid-load-failure` → `main` | **Labels**: rocm, cpu, kv-connector, mrv2, verified, scheduler, kv-cache-manager
> **Changes**: +1105 -165 lines across 23 files（21 个提交加一次 main 合并，全部属于本 PR；#65690 已于 12-03 合入 main，不再混在 diff 中）| **ROCm 相关性**: 部分相关（MoRIIO connector 为 ROCm 专属；scheduler / KVCacheManager / Request / outputs / connector 基类 / MRv2 与 CPU worker 为全后端共享路径）
> **第三次 review 说明**：上次（第二次）review 的 head 是 `be30829fbb`（2026-12-07，结论 needs-work）。之后只有 12-08 的一次 main 合并（`9c69fd2b17`），PR 自身的净 diff 逐行未变，上次的意见全部保留，只更新了行号。合并带进的 main 改动中，#70994（12-04 合入）新增了 Mamba 的 detached prefill checkpoint，与本 PR 的驱逐逻辑有交互，见 §7 新增的第一条 ⚠️。
> **第二次 review 说明**：这是对本 PR 的第二次 review。上次 review 的 head 是 `7a588bccbe`（2026-11-20，结论 needs-work）。之后 PR 不只是 rebase：#65690 合入后整体 rebase 到 main `f0f2effc11`，另有 @AndreasKaratzas 追加了 12 个提交，把单 group 的 block 级同步失败路径（`invalid_block_ids` + `recompute`）也改为走同一个 preempt 重启逻辑。上次 7 条意见的状态见 §7 开头的对照表。
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

本 PR 新增请求级字段 `KVConnectorTransferResults.failed_sync_recving` / `KVConnectorOutput.failed_sync_recving`，让同步 KV 加载（`load_kv_async=False`）在多 KV cache group（含 recurrent state 的 hybrid 模型，如 Kimi-Linear）上失败时能按请求恢复：scheduler 在 admit 时记录该次加载写入的 block，失败上报后逐 group 驱逐这些 block 以及在其上算出的后续 block，并按 `kv_load_failure_policy` preempt 重算或 fail。MoRIIO READ 只在能证明 DMA 已停止时才走这条路径，否则仍让本步失败。新增的 12 个提交还修复了一个相邻的 core bug：`recompute` 策略下，block 级同步失败原来会就地回退 `num_computed_tokens`，而 model runner 不跟随这个回退，导致输出错误 token，async scheduling 下请求永不结束（#49250、#45138）。现在两条上报通道都汇入 `Scheduler._restart_after_failed_sync_load`，通过已有的 `_preempt_request(drop_stale_output=True)` 重启请求，并用 `Request.sync_kv_load_failed` 阻止该请求再次从 connector 加载。

## 2. 背景与动机 (Background & Motivation)

- 原始目标是 ROCm/mori#759 的 gap 8：hybrid 模型上一次 MoRIIO READ 失败就会让 decode 引擎退出。NIXL（#35264）和 Mooncake（#56855）用 `failed_recving` 处理 hybrid 失败，前提是它们都是异步加载；MoRIIO READ 是同步加载，失败被发现时请求已经 `RUNNING`，block 已进入 prefix cache，forward 已经用上了不完整的 KV，因此需要单独的字段。
- 本轮新增的动机来自 @AndreasKaratzas（11-28 评论与 PR 描述新增的 “Added by akaratza” 一节）：单 group 的 block 级路径在 `recompute` 下的就地回退本身就是坏的。他用 `facebook/opt-125m` 加 in-tree `ExampleConnector` 的子类 `LostKVConnector` 复现，main 上 4 个用例全部失败（超时或 `4 != 9` / `8 != 9` 的 token 不一致），修复后通过。他在评论中引用了 maintainer orozery 在 #61769 上的意见：invalid-block 路径 “is silently deprecated”，不打算继续投入；他认为本改动不是扩展这条路径，而是删除其中唯一不能工作的行为。
- 关联 PR 现状：#65690 已合入（12-03）；#67074 已合入（11-25，READ 目的 block 跳过 zeroing，本 PR 合并时与它解决了冲突）；#53298、#54733、#61769 已关闭；#56733（draft）、#42461、#63855、#63899 仍开着，其中 #63899 也新增一个请求级上报并用同样的 preemption，与本 PR 的新字段功能重叠。
- 12-08 合并的 main 中有两项相关改动：#70994（12-04）让 Mamba / 线性注意力 group 在开启 prefix caching 时，把 prefill 中间的 checkpoint 写入 `req_to_blocks` 之外的 detached block，并直接放进 prefix cache；#72696（12-08）在 OffloadingConnector 中对 Mamba 模型直接关闭同步加载。后者说明 upstream 对“hybrid + 同步加载”的另一种处理思路是禁用而不是恢复，可在讨论 PR 方向时参考。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/distributed/kv_transfer/kv_connector/v1/base.py` (+7) | `failed_sync_recving` 字段与契约注释（新增 “without loading it again”） |
| `vllm/v1/outputs.py` (+3)、`kv_connector/utils.py` (+3)、`multi_connector.py` (+1)、`worker/gpu/kv_connector.py` (+2)、`worker/cpu/kv_connector.py` (+1) | 新字段的传递：`is_empty()`、aggregator 各 worker 取并集、MultiConnector 转发、MRv2（含 `_merge_transfer_results`）与 CPU worker |
| `vllm/v1/core/kv_cache_manager.py` (+50) | `get_block_ids_from_token`（按各 manager 的 block size 切片，排除 null block）、新增 `get_block_ids_from_first_of`（某请求从第一个坏 block 起持有的全部 block）、`evict_blocks_by_group` |
| `vllm/v1/request.py` (+3) | `Request.sync_kv_load_failed`；`skip_reading_external_kv` 也读它 |
| `vllm/v1/core/sched/scheduler.py` (+147) | `_sync_kv_load_blocks` 记录与清除；`_handle_failed_sync_recving`（共享扫描改为 `get_block_ids_from_first_of`，跳过已重启的请求）；新增 `_restart_after_failed_sync_load`；`_handle_invalid_blocks` 在 `recompute` 下也驱逐并改为 preempt 重启；`_update_requests_with_invalid_blocks` 对“全部坏块都与他人共享”的请求也驱逐其后续 block |
| `moriio/moriio_connector.py` (+114) | `_failed_sync_recving`；`_record_failed_recv` 多 group 下报请求级失败，并新增 `dst_block_ids` 参数，握手失败也经它进入 #67074 的 zero 队列；`_failed_reads_are_quiet` 闸门与 `_qp_per_transfer`；删除 eager handshake 在多 group 下的 `HandshakeError` |
| 测试（约 +900） | `test_kv_load_failure_recovery.py` +527（含 GPU 上跑 `LLM` 的 `test_recompute_after_failed_sync_load_matches_cold_run`）、`test_cache_pollution_prevention.py`、`test_invalid_blocks_correctness.py`（原“就地回退”断言改为“preempt 重启”）、`test_output_aggregator.py`、UMBP e2e、moriio 单测 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A[schedule: admit 同步加载请求 R] --> B[记录 _sync_kv_load_blocks R]
    B --> C[worker start_load_kv]
    C -->|MoRIIO: 仍有 READ 未终止| X1[raise: 本步失败]
    C -->|全部终止且有失败| D{单 group 且无 mamba?}
    D -->|是| E[上报 invalid_block_ids]
    D -->|否| F{_failed_reads_are_quiet?}
    F -->|否| X2[raise: 本步失败]
    F -->|是| G[上报 failed_sync_recving]
    E --> H1[_handle_invalid_blocks<br/>驱逐坏块及其后 block]
    G --> H2[_handle_failed_sync_recving]
    H2 --> J{R 有记录?}
    J -->|否| K[warning 后忽略 R 继续运行]
    J -->|是| L[扫描 RUNNING / WAITING_FOR_REMOTE_KVS<br/>get_block_ids_from_first_of 收集并驱逐]
    H1 --> P{kv_load_failure_policy}
    L --> P
    P -->|fail| O[FINISHED_ERROR]
    P -->|recompute| R1[_restart_after_failed_sync_load<br/>sync_kv_load_failed=True<br/>_preempt_request drop_stale_output=True]
    R1 --> S[重新 admit: skip_reading_external_kv<br/>从本地有效前缀重算]
```

```mermaid
graph LR
    subgraph 旧行为 main
      I1[invalid_block_ids + recompute] --> I2[就地回退 num_computed_tokens<br/>请求留在 running]
      I2 --> I3[runner 不跟随: 错 token / async 下不结束]
    end
    subgraph 本 PR
      N1[invalid_block_ids + recompute] --> N3[_restart_after_failed_sync_load]
      N2[failed_sync_recving] --> N3
      N3 --> N4[preempt + 驱逐 + 不再外部加载]
    end
```

### 3.3 关键实现细节

- **两条通道共用重启**：`_restart_after_failed_sync_load` 从 `running` 移除请求，逆序 preempt 以保持 FIFO，`drop_stale_output=True` 丢弃在途输出。block 级路径保留第一个坏 block 之前的 prefix cache，请求级路径从请求本地前缀重算。
- **不再重复加载**：`sync_kv_load_failed` 一旦置位永不清除，`skip_reading_external_kv` 让 `get_num_new_matched_tokens` 的结果被覆盖为 `(0, False)`。原来请求级路径依赖 MoRIIO 自己清除 `do_remote_prefill`，对“每次都报告同一命中”的 connector 会循环。
- **驱逐范围扩大**：请求级路径改为对每个持有坏 block 的 RUNNING 请求，从其第一个坏 token 起全部驱逐（包括 async scheduling 下已在途的下一 step 的 block）；block 级路径在 `recompute` 下也开始驱逐（原来只在 `fail` 下驱逐），共享坏块的请求自己的后续 block 也被驱逐。
- **重复上报**：同一请求同一步两条通道都报告时只重启或 fail 一次；已经因更早的加载被重启的请求，不会被旧报告再次重启（`and not request.sync_kv_load_failed`）。
- **MoRIIO**：`_record_failed_recv(req_id, dst_block_ids)` 统一握手失败与 READ 失败两种上报；单 group 时把未 zeroing 的目的 block 放进 #67074 的 zero 队列，多 group 时只报请求、由 scheduler 释放 block，重新分配时走正常的 `new_block_ids_to_zero`。`_failed_reads_are_quiet` 与 `_MORI_PRE_COMPLETION_FAILURES` 与上次 review 时相同，没有改动。

## 4. 涉及的技术原理 (Technical Principles)

- **同步与异步 KV 加载**：异步加载的请求停在 `WAITING_FOR_REMOTE_KVS`，失败时只需重置这个等待中的请求。同步加载在 admit 当步就 `RUNNING`，forward 会用上加载结果；失败上报到达时，请求可能已经被下一步调度，甚至被 preempt。
- **scheduler 与 model runner 的两份进度**：scheduler 的 `num_computed_tokens` 与 runner 内部的请求状态是两份独立的进度。就地回退只改了前者，runner 下一步仍在旧位置继续算，这就是 #49250 / #45138 的根因。preemption 会通知 worker 丢弃请求状态（`preempted_req_ids`），两边一起重置。
- **多 KV cache group（HMA）**：full attention、SWA、mamba/linear attention 各自一个 group，block ID 只在 group 内唯一，扁平的 `invalid_block_ids` 无法映射回请求；recurrent state 也不能从部分前缀续算。
- **RDMA 失败语义**：同一 QP 上第一个错误 CQE 之后的 WR 以 flush 完成，不会再 DMA；多 QP 时其他 QP 可能仍在写；在 post 阶段失败时，之前已 post 的 WR 可能仍在途。只有确认 DMA 停止，释放 block 给其他请求才安全。
- **`defer_block_free`**：consumer 角色且 `max_concurrent_batches > 1` 时，被释放的 block 延迟到对应 step 的输出处理开始时才回到 pool，因此在失败处理之前不会被其他请求重新分配。`kv_both` / producer 角色不开启它。

## 5. 评论区讨论亮点 (Discussion Highlights)

- **okorzh-amd（11-11，上次已覆盖）**：QP 数要按 mori 的 `MORI_IO_QP_PER_TRANSFER` 覆盖语义计算（已修复）；清除记录只遍历待处理条目（已修复）；与 #42461、#54733、#56733、#53298、#63855 的关系。
- **AndreasKaratzas（11-28）**：推送 main 合并与 12 个提交（后来随整体 rebase 变为当前 head 的后 12 个提交），说明 core bug、修复方式、复现测试、ROCm 单卡上的测试结果和一个不入库的 scheduler fuzz（300 seed 每格，修复后 0 个坏 seed）。他自己列了 9 条未解决项，与上次 review 的意见高度重合：无记录上报被忽略（并指出新的触发：记录按请求 key，较早在途 step 会清除较新加载的记录）、共享扫描只看 RUNNING、RDMA denylist、moriio 文档缺失、两个测试违反 `tests/AGENTS.md`、`_pop_done_transfers` 超时分支、#67074 契约、PR 描述过时。
- **CI**：AndreasKaratzas 在 11-28 用 `/ci run` 和 `/amd-ci run` 触发了 Buildkite CI #106332 与 AMD CI #15902，但两者针对的是合并 commit `16547ee652`，不是当前 head，且我查询时两者状态均为 `blocked`。作者 11-30 再次 `/ci run` 因权限被拒。当前 head 上只有 pre-commit、DCO 等轻量检查通过。
- 12-07 之后没有新的评论或 review；作者 12-08 只合并了 main，GitHub 上的轻量检查通过，Buildkite / AMD CI 仍未在当前 head 上运行。
- 目前没有 scheduler / KV cache manager code owner 的 review，也没有 approve。作者描述中的 “Core impact. About 150 lines” 已经不准确：现在 scheduler.py 是 +147 行，另加 kv_cache_manager.py +50、request.py +3。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 坏 KV 上算出的 Mamba detached prefill checkpoint 留在 prefix cache | Medium | 见 §7 ⚠️【正确性】detached checkpoint（main #70994 引入的交互） |
| RDMA 闸门 fail-open，固定的 MoRI v1.2.4 中仍有未匹配的 post 阶段错误 | Medium | 见 §7 ⚠️【正确性】denylist |
| 无记录的失败上报被忽略，请求继续在坏 KV 上运行 | Medium | 见 §7 ⚠️【设计】忽略路径 |
| PR 范围扩大到所有上报 `invalid_block_ids` 的 connector 的 `recompute` 行为，但标题与 Claims 仍写“其他 connector 不受影响” | Medium | 见 §7 ⚠️【设计】范围扩大 |
| 共享 scheduler 改动在当前 head 上没有跑过 Buildkite CI，描述过时 | Medium | 见 §7 ⚠️【可维护性】 |
| `kv_both` / producer + async scheduling 下 block ID 复用导致误伤 | Low | 见 §7 📝【正确性】`[推测]` |
| `recompute` 下请求重启算一次 preemption，`sync_kv_load_failed` 永久生效；关闭 prefix caching 时整段 prompt 重算 | Low | 作者已在 Trade-offs 中说明；默认策略是 `fail`，只影响显式开启 `recompute` 的部署 |
| 数值正确性 | Low | 作者与共同作者报告恢复后 token / logprob 与冷启动一致，fuzz 0 坏 seed；均来自本地单卡 MI355X，无日志链接，`[unverified]`；未在 CUDA、gfx942、TP>1、RDMA 下跑新提交 |

---

## 7. Review 意见 (Findings)

**12-07 review 之后的变化（head `be30829fbb` → `9c69fd2b17`）**：只合并了 main，PR 净 diff 未变，下表中各条意见的状态保持不变。新增一条由 main #70994 带来的交互问题（下文 ⚠️【正确性】detached checkpoint）。

**第一次 review 意见状态（head `7a588bccbe` → `be30829fbb`）**

| 上次意见 | 状态 | 说明 |
|---------|------|------|
| ⚠️ RDMA 闸门 denylist fail-open | 仍未解决 | 代码未变。版本漂移部分已不成立：main 现在固定 MoRI v1.2.4，其中包含 “submission rejected” 与 “verbs async event”。但 v1.2.4 的 `"submission ledger is not initialized ..."` 仍未匹配 |
| ⚠️ 无记录的失败被 warning 后忽略 | 仍未解决 | 代码未变；共同作者补充了第二种触发方式 |
| ⚠️ CI 未跑、描述占位符、diff 混入 #65690 | 部分解决 | #65690 已合入，diff 已干净，pre-commit 通过；Buildkite 仍未在当前 head 上跑过，占位符仍在 |
| 📝 所有同步加载 connector 都付记录开销 | 仍未解决 | 代码未变 |
| 📝 共享扫描只覆盖两种状态 | 仍未解决 | 共同作者确认 aborted / 被其他原因 preempt 的共享者同样不覆盖 |
| 📝 `failed_sync_recving` 契约注释 | 部分解决 | “不会再次加载”已由 `sync_kv_load_failed` 实现并写进注释；晚到报告的处理仍未写明 |
| 📝 部分路径缺单测 | 部分解决 | 新增 aggregator 并集、提前 preempt、在途 step 驱逐等测试；MultiConnector 转发、`WAITING_FOR_REMOTE_KVS` 共享者分支仍无测试 |

**本次意见汇总**

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 正确性 | — | 2 | 2 |
| 设计 | — | 2 | — |
| 可维护性 | — | 1 | — |
| 性能 | — | — | 1 |
| 注释/文档 | — | — | 1 |
| 测试 | — | — | 1 |

总体评价：新增的 core 修复方向是对的。就地回退确实无法与 runner 的进度保持一致，用已有的 `_preempt_request(drop_stale_output=True)` 重启是改动最小的做法；两条通道共用一个 helper、`sync_kv_load_failed` 阻止重复加载、驱逐范围扩大到在坏 block 上算出的后续 block，这些我都对照 scheduler 代码核对过。默认策略 `fail` 下 block 级路径只是多驱逐了一些 block，没有其他行为变化。没有能写出具体触发输入的阻塞级问题。上次的两条 ⚠️ 正确性/设计意见代码未改，仍然有效；第二次 review 新增的主要问题是 PR 范围扩大后，标题、Claims 与 review 归属都没有跟上。本次合并 main 后，#70994 的 detached prefill checkpoint 绕开了本 PR 按请求 block table 驱逐的假设，需要补上。

**⚠️【正确性】合并 main 后，坏 KV 上算出的 Mamba detached prefill checkpoint 不在驱逐范围内，会留在 prefix cache** `[已验证]`（静态核对 merged head；未在 GPU 上复现）
- **问题**：本 PR 的驱逐只看请求自己的 block table。admit 时 `scheduler.py:1678-1688` 用 `get_block_ids_from_token` 记录，失败处理用 `get_block_ids_from_first_of`（`kv_cache_manager.py:832-874`），两者都遍历 `get_blocks(request_id).blocks`。main 的 #70994（12-04 合入，随 12-08 的合并进入本分支）改变了 Mamba group 的 block 语义：开启 prefix caching、且所有 Mamba 层都能导出内部 checkpoint 时，`KVCacheManager.allocate_slots` 对每个 prefill chunk 调用 `MambaManager.prepare_prefill_checkpoint`，用 `total_computed_tokens = local + external` 选出 chunk 内的 checkpoint 位置，从 pool 新取一个 block，并通过 `cache_partial_block` 直接放进 prefix cache。这个 block 不在 `req_to_blocks` 中，只由 `take_mamba_prefill_checkpoints` 交给 worker，step 结束后由 `_free_cow_retained_blocks` 释放回 pool，仍是带 hash 的缓存 block。同步加载失败时，这一步的 forward 已经在坏 KV 上把 checkpoint 写进这个 block，而 `_handle_failed_sync_recving` 看不到它（block 级通道只用于单 group 且无 Mamba 的布局，不涉及这个问题）。能导出 checkpoint 的层包括 Kimi-Linear 的 KDA（`kimi_gdn_linear_attn.py`）、Qwen GDN、Mamba2 等，正是本 PR 面向的 hybrid 模型。
- **影响**：触发条件是 hybrid 模型（如 Kimi-Linear）开启 prefix caching，同步加载（MoRIIO READ、UMBP 等）只命中部分前缀，同一步的 prefill chunk 跨过一个 checkpoint 位置，然后加载被上报失败。之后，prompt 前缀相同的请求会命中这个 checkpoint，从坏的 recurrent state 继续计算，输出静默错误；本 PR 要修的正是这种坏状态复用。MoRIIO P/D decode 侧 admit 后通常只剩最后一个 token，较少跨过 checkpoint；UMBP 这类聚合模式的同步加载更容易触发。
- **行动**：作者应当在同步加载失败的处理中把这一步为该请求分配的 detached checkpoint block 一并驱逐。例如 admit 时把 `prepare_prefill_checkpoint` 返回的 block 也记进 `_sync_kv_load_blocks`，或在 `evict_blocks_by_group` 之外按请求驱逐其缓存的 boundary block。也可以在有同步加载的 step 中不为该请求创建 detached checkpoint。建议补一个 Mamba group 开启 checkpoint 的单测：加载失败后，相同前缀的新请求不应命中 checkpoint。

**⚠️【正确性】RDMA 闸门仍用 denylist 判断“DMA 已停止”，固定的 MoRI v1.2.4 中至少还有一条 post 阶段错误不在列表里** `[已验证]`
- **问题**：`moriio_connector.py:604-614` 的 `_MORI_PRE_COMPLETION_FAILURES` 与 `_failed_reads_are_quiet`（`:3498-3522`）自上次 review 起没有改动：RDMA 下只要失败消息不命中 6 个子串之一且 QP 数为 1，就判定 DMA 已停止。我在 main 当前固定的 MoRI v1.2.4（`docker/Dockerfile.rocm_base` 的 `MORI_BRANCH="v1.2.4"`）中核对：`src/io/rdma/common.cpp:1003` 在 batch 循环中返回 `"submission ledger is not initialized for signaled WR tracking"`，此时同一次提交中较早的 batch 可能已经 post，而这条消息不命中任何一个子串。xGMI 分支用的是 allowlist（只认 `hipEvent*` 完成期消息），两个分支的失败方向相反。共同作者在评论中也列出了这一点。
- **影响**：触发条件是 RDMA、`qp_per_transfer=1`（默认）、hybrid 布局，且 MoRI 返回 ledger 未初始化这类 post 阶段错误，或者未来版本新增或修改了某条 post 阶段消息。此时请求被 preempt 或 fail，block 被释放并可能分配给其他请求，而已 post 的 WR 仍可能写入，导致其他请求的 KV 被静默破坏。
- **行动**：建议作者把 RDMA 分支改为 allowlist：只有每条失败消息都能识别为完成期失败（如 `CqeFailureAdvice` 生成的、以 `ibv_wc_status_str` 取值开头的消息）时才放行，其余一律 raise；并加一个“未识别消息 → 不放行”的单测。

**⚠️【设计】没有同步加载记录的失败上报仍被 warning 后忽略，且记录按请求 key 的方式会让新的加载丢失记录** `[已验证]`
- **问题**：`scheduler.py:4284-4292`，`failed_sync_recving` 中的请求若不在 `_sync_kv_load_blocks` 中，只记 warning 并 `continue`，请求继续运行。已知触发有三种：(1) hybrid READ 没有 external token、只读 recurrent state 时不会被记录（作者的 Known limitations）；(2) 记录按 request id 存储，`update_from_output`（`:2606-2610`）在任何调度了该请求的 step 输出到达时都会删除记录，三个及以上 step 在途（`async_scheduling_depth > 2` 或 PP）时，较早 step 的输出会清掉较新一次加载的记录（共同作者的第 1 条未解决项）；(3) #63855 若合入，READ 会推迟到后续 step 发起，失败到达时记录早已清除。
- **影响**：connector 明确报告“这个请求的 KV 是坏的”，scheduler 却让它继续生成，输出静默错误。这是新公共 API 的默认语义，后续使用这个字段的 connector（以及功能重叠的 #63899）都会继承。
- **行动**：建议作者把“无记录”分支改为 fail-closed：请求仍存活时，用它当前持有的全部 block 走同样的驱逐和重启/fail；或者把记录改为按 (request, step) key。并在 `base.py` 的字段注释里写明晚到报告的处理方式。

**⚠️【设计】PR 范围已扩大到所有上报 `invalid_block_ids` 的 connector 的 `recompute` 行为，但标题、Claims 与 review 归属没有更新** `[已验证]`
- **问题**：新提交改变了 `_handle_invalid_blocks`（`scheduler.py:4429-4431`、`:4453`）与 `_update_requests_with_invalid_blocks`（`:4202-4205`）：`recompute` 下不再就地回退，而是驱逐坏块之后的 block、preempt 请求，并永久设置 `sync_kv_load_failed`（`request.py:368-371`）。实现 `get_block_ids_with_load_errors` 的 connector 包括 LMCache（两种）、FlexKV、Mooncake、Mooncake store、NIXL、UMBP、单 group MoRIIO，它们在 `recompute` 下的行为都会变化。但 PR 标题仍是 “[ROCm][MORI IO]Moriio hybrid load failure”，Claims 仍写 “Connectors that do not set the field are unaffected”，修复的是 #49250 / #45138 这类全后端 core bug。maintainer orozery 曾表示这条路径已被“静默弃用”、不打算继续投入；共同作者认为本改动是删除坏行为，这个判断需要 maintainer 本人确认。
- **影响**：scheduler / KV connector owner 从标题和 Claims 看不出本 PR 改了所有 block 级 connector 的恢复语义，可能在没有合适 reviewer 的情况下合入；之后如果需要回退其中一部分，也要连带回退 MoRIIO 的 hybrid 修复。
- **行动**：建议作者把 block 级重启（`051775a0ca` 起的 core 提交及其测试）拆成独立的 `[Core]` PR，或至少改标题、更新 Claims 中 “unaffected” 的说法，并 @ orozery 与 scheduler owner 确认这条路径的方向；同时说明与 #63899 的关系（两者都新增请求级上报和同样的 preemption）。

**⚠️【可维护性】当前 head 上没有跑过 Buildkite CI；PR 描述的占位符与过时信息仍在** `[已验证]`
- **问题**：当前 head `9c69fd2b17`（12-08 合并 main）上只有 pre-commit、DCO、pre-run-check 等轻量检查。11-28 触发的 Buildkite CI #106332 和 AMD CI #15902 针对的是合并 commit `16547ee652`，查询时两者状态均为 `blocked`；之后 12-03 又做了一次 rebase，12-08 又合并了一次 main。描述中 `Stacked on #65690:` 后面是空的（#65690 已合入），验证表还有 `Unchanged from #<PR1>`，“About 150 lines in core files” 已不准确，原作者部分的数字也早于 rebase。新增的 GPU 测试 `test_recompute_after_failed_sync_load_matches_cold_run` 只在 ROCm 单卡上跑过。
- **影响**：本 PR 改动了全后端共享的 scheduler、KVCacheManager 和 Request，回归只能靠 GPU CI 发现；CUDA 上从未运行。
- **行动**：作者应当删除描述中的占位符与 “Stacked on” 行，把两位作者的描述合并为一份与当前 head 一致的说明，并请 maintainer 在当前 head 上解除 block 或重新触发 CI 与 AMD CI。

**📝【正确性】未开启 `defer_block_free` 时，共享扫描按 block ID 匹配可能误伤刚拿到这些 block 的无关请求** `[推测]`
- **问题**：`_handle_failed_sync_recving` 用 admit 时记录的 block ID，在所有 RUNNING 请求中按 ID 查找（`:4318`）。`defer_block_free` 只在 consumer 角色且有多个 batch 在途时开启。在 `kv_both` 或 producer 角色加 async scheduling 时，失败请求若在报告到达前因显存不足被 preempt，其 block 会立刻回到 pool；而 preemption 正发生在 free 队列为空的时候，这些 block 很可能马上分给触发 preemption 的那个请求。报告到达后，这个无关请求会因“持有坏 block”被 preempt（`recompute`）或直接 fail（`fail`），并被永久设置 `sync_kv_load_failed`。in-tree 测试用的 `LostKVConnector` 就是 `kv_both`；MoRIIO decode 是 consumer，不受影响。共同作者的 fuzz 只统计“输出用到坏 KV”的 seed，不会发现这类误伤。
- **影响**：`fail` 策略下无关请求被错误地以错误结束；`recompute` 下多一次重算。
- **行动**：建议 review 时追问作者：在 `defer_block_free=False` 时是否应改为只匹配记录时的 block 对象，或在提前 preempt 时同步驱逐并从记录中剔除已释放的 block。

**📝【正确性】共享扫描仍只覆盖 RUNNING 与 WAITING_FOR_REMOTE_KVS** `[推测]`
- **问题**：`_handle_failed_sync_recving` 只扫描这两种状态。在报告到达前已被 abort 或因其他原因 preempt 的共享者，其在坏 block 上算出的 block 仍留在 prefix cache（共同作者 fuzz 中 3000 个 seed 有 1 个命中）；`WAITING_FOR_STREAMING_REQ` 的 streaming 请求与 `kv_both` 下延迟释放的已完成请求也持有 block。
- **影响**：后续请求可能命中这些 block，复用坏 KV，或把坏 KV 发送到远端。
- **行动**：建议作者在记录失败加载时也记录共享者在坏 block 之后算出的 block，或在注释中写明这些状态被排除的原因与已知缺口。

**📝【性能】记录开销仍由所有同步加载的 connector 承担；重启后的请求永久不再外部加载** `[已验证]`
- **问题**：`scheduler.py:1678-1688` 对每次 `num_external_computed_tokens > 0` 的 admit 都构建每个 group 的 block 列表，单 group 的 connector 并不读取这份记录。另外 `sync_kv_load_failed` 永不清除，被重启的请求（包括只是共享了坏 block 的请求）此后都不会再从 connector 加载，关闭 prefix caching 时会重算整段 prompt。
- **影响**：开销很小（只在 admit 时，无 GPU 同步）；重算代价只在显式开启 `recompute` 时出现，作者已在 Trade-offs 中说明。
- **行动**：建议作者用 connector 能力标志或 `len(kv_cache_groups) > 1` 门控记录逻辑，或在描述中如实写明这项开销。

**📝【注释/文档】晚到报告的语义没有写进契约；MoRIIO 用户文档没有说明 READ 失败行为** `[已验证]`
- **问题**：`base.py:100-106` 要求 “Report a request in the same step that loaded it”，但没有说明违反时会被忽略。`docs/features/moriio_connector_usage.md` 没有提到：hybrid 模型上一次 READ 失败是否只影响一个请求，取决于 `qp_per_transfer` / `MORI_IO_QP_PER_TRANSFER` 是否为 1，以及 backend 是 xGMI 还是 RDMA。
- **影响**：其他 connector 实现这个字段时可能晚一步上报而被静默丢弃；运维人员不知道调大 QP 数会让单个 READ 失败重新变成整个 step 失败。
- **行动**：建议作者在字段注释中补充晚到报告的处理，并在 moriio 文档中加一小节说明 READ 失败的恢复条件。

**📝【测试】仍有分支未覆盖；两个测试违反 `tests/AGENTS.md`** `[已验证]`
- **问题**：本轮新增的测试覆盖了 aggregator 并集、提前 preempt、在途 step 驱逐、双通道上报和旧报告不再重启。仍未覆盖的有：`MultiConnector` 转发 `failed_sync_recving`；共享者处于 `WAITING_FOR_REMOTE_KVS` 时走 `_handle_failed_recving` 的分支；`defer_block_free=True` 下提前 preempt 的 block 不被复用。另外 `test_sync_load_bad_blocks_skip_earlier_recurrent_state_checkpoints` 用 `SimpleNamespace` 代替 `KVCacheManager`，`test_sync_load_failure_of_a_request_preempted_before_its_output` 直接调用私有的 `scheduler._preempt_request`，`tests/AGENTS.md` 第 16-17 行要求不这样做。
- **影响**：MultiConnector 是 P/D 加 offloading 组合的常见用法，转发一旦回归，失败会被静默丢弃。
- **行动**：建议作者为 MultiConnector 转发与 `WAITING_FOR_REMOTE_KVS` 共享者各补一个小单测，并按 `tests/AGENTS.md` 改写上述两个测试。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

新增的 block 级重启修复了一个真实的 core bug，实现方式合理，请求级通道的 core 机制也经核对无误。12-08 合并 main 后，#70994 的 Mamba detached prefill checkpoint 不在本 PR 的驱逐范围内，坏 KV 上算出的 checkpoint 会留在 prefix cache，需要补上。之前提出的两条主要意见（RDMA 闸门 fail-open、无记录上报被忽略）代码均未改动；PR 范围扩大到所有 block 级 connector 后，标题、Claims 和 reviewer 都没有跟上，当前 head 也没有跑过 CI。合入前建议：把失败加载这一步的 detached checkpoint 一并驱逐；把 RDMA 闸门改为 allowlist；让无记录上报 fail-closed；拆分或重新命名 core 修复并请 orozery / scheduler owner 确认；清理描述后在当前 head 上跑 CI 与 AMD CI。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/kv_transfer/kv_connector/v1/moriio/moriio_connector.py:3498-3522` — ⚠️ comment

```text
This gate is unchanged since my last review and still fails open on RDMA: any failure message that matches none of _MORI_PRE_COMPLETION_FAILURES counts as "DMA stopped" when QP=1. Version drift is no longer the issue, since main now pins MoRI v1.2.4, which has both newer markers. But v1.2.4 still returns "submission ledger is not initialized for signaled WR tracking" from inside the batch loop (src/io/rdma/common.cpp:1003), after earlier batches may already be posted, and nothing in the list matches it. Could the RDMA branch use an allowlist like the xGMI branch, recovering only when every failed status carries a CQE status string? A test with an unrecognized message would lock this in.
```

**C2** `vllm/v1/core/sched/scheduler.py:4284-4292` — ⚠️ comment

```text
A reported failure with no recorded load is still only logged, and the request keeps running on KV the connector just said is bad. There are now three known ways to land here: a hybrid READ with no external tokens, records keyed by request id being retired by an older in-flight step when more than two steps are in flight (as you noted in your open items), and #63855's deferred READs. Could this branch fail closed instead, evicting and restarting or failing the request from its currently held blocks? Alternatively, key the record by (request, step). Please also document late reports in the base.py contract.
```

**C3** `vllm/v1/core/sched/scheduler.py:4429-4431` — ⚠️ comment

```text
With the recompute policy, this now changes the block-level path for every connector that implements get_block_ids_with_load_errors (LMCache, FlexKV, Mooncake, Mooncake store, NIXL, UMBP, single-group MoRIIO): no more in-place rewind, eviction under recompute, and a permanent sync_kv_load_failed flag. I think the fix is right, but the title and the "Connectors that do not set the field are unaffected" claim no longer describe the PR. orozery also called this path deprecated on #61769. Could you split the core restart into its own [Core] PR, or at least retitle, update the claims, and get orozery or a scheduler owner to sign off? Please also say how this relates to #63899.
```

**C4** `vllm/v1/core/sched/scheduler.py:1678-1688` — comment

```text
The current head has not been through Buildkite yet. The 11-28 builds ran on merge commit 16547ee and were still blocked when I checked, and the branch was rebased on 12-03 and merged with main on 12-08. Since this touches the shared scheduler, KVCacheManager and Request, could a maintainer trigger CI and AMD CI on the current head? The description still has the empty "Stacked on #65690:" line (that PR has landed), the "#<PR1>" placeholder and the outdated "about 150 lines" estimate. Separately, recording here still runs for every synchronous load, including single-group connectors that never read the record. Gating it on len(kv_cache_groups) > 1 or a capability flag would keep that cost from other connectors.
```

**C5** `vllm/v1/core/kv_cache_manager.py:832-874` — ⚠️ comment

```text
After the 12-08 merge of main, #70994's detached Mamba prefill checkpoints fall outside this eviction. With prefix caching on and checkpoint-capable layers (KDA in Kimi-Linear, Qwen GDN, Mamba2), allocate_slots calls prepare_prefill_checkpoint for the admitted chunk, takes a block outside req_to_blocks and caches it via cache_partial_block. When the synchronous load fails, that step's forward has already written the checkpoint from bad KV, but get_block_ids_from_token / get_block_ids_from_first_of only walk get_blocks(request_id), so the checkpoint stays in the prefix cache and a later request with the same prefix resumes from bad recurrent state. Could you also evict the checkpoint block taken for a failed load (e.g. record it with _sync_kv_load_blocks), or skip detached checkpoints for requests admitted with a synchronous load? A unit test with checkpoint-enabled Mamba groups would cover it.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Re-review after the main merge; the PR diff itself is unchanged. The shared restart helper remains a sound fix for the broken in-place rewind. Before merge: since #70994, detached Mamba prefill checkpoints computed over a failed load stay in the prefix cache, so evict them too. Make the MoRIIO RDMA gate an allowlist, because pinned MoRI v1.2.4 has an unmatched post-time error. Fail closed on reports without a recorded load. Split or retitle the block-level change and get scheduler-owner sign-off. Run CI on the current head. Changes needed before merge.
```
