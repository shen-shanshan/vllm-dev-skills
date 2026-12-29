---
pr: 78188
repo: vllm-project/vllm
head_sha: b5a3b5bbbdc116bca5339aeb194e315e066b69c2
verdict: needs-work
reviewed_at: 2026-12-29T03:34:38Z
skill: vllm-rocm-pr-review
---

# PR #78188: [KV Connector][UMBP] Store a prefix hit only where the pool lost it

> **Author**: @whx-sjtu (Hexiang Wang) | **State**: OPEN | **Date**: 2026-12-27
> **Branch**: `umbp-store-missing-only` → `main` | **Labels**: kv-connector
> **Changes**: +27 -14 lines across 2 files | **ROCm 相关性**: 完全相关（UMBPStoreConnector 依赖 mori UMBP，仅 ROCm 可用）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

`UMBPStoreConnector` 在 eager store 模式下，请求每次被 admit 时都会把从 token 0 到本步调度末尾的所有 full block 重新提交到 UMBP pool，其中本地 GPU prefix cache 命中的 block 没有任何驻留检查；多轮对话下几乎整段 prompt 每轮都被重新 put 一次，而 pool 对这些 key 只回 "already exists"。本 PR 把 scheduler 侧已有的"恢复块驻留检查"（`_restored_store_blocks`，原先只覆盖从 pool 加载的 external 命中）扩展到整个 admitted prefix hit（`NewRequestData.num_computed_tokens`，本地 + 加载），pool 仍持有的命中块不再计划 store，被驱逐的命中块与查询失败时仍照旧 store。改动只有 scheduler.py 的 3 个 hunk 和一个参数化扩展后的单测。

## 2. 背景与动机 (Background & Motivation)

- UMBP（mori 的 Unified Memory & Bandwidth Pool）为 vLLM 提供 host DRAM KV offload，支持 embedded（每 engine 进程内 pool）与 standalone（共享 pool server）两种模式。在 PD 分离的 prefill 实例上，agentic 多轮 trace 的本地 prefix 命中率约 92%，于是每个 step 的 store 量与 prompt 长度成正比，而不是与新算出的 token 成正比。
- 作者给出的根因链：admit 时 `update_state_after_alloc` → `tracker.replace_blocks()` 把 `saved_tokens` 置 0 → `build_connector_meta` → `_store_plans` 从 token 0 起计划全部 block → 只有 external 部分先查驻留 → worker pin block、构造每层指针范围、提交 batch → pool server 每个 batch 取独占 client lock，对已驻留 key 回 `kSuccessAlreadyExists`（作者称 MORI 1.2.4 中不拷贝、也不刷新 LRU）。
- 作者报告的效果（均来自 PR 描述，未附原始日志，按 `[unverified]` 处理）：单节点 DEP2 多轮测试中提交 store 的对象 4,544 → 582（-87%）；PD 分离 AgentX c2048 900 s 下 store 提交 18 TB → 1.50 TB、TTFT mean -18.2% / p90 -20.7%、每 GPU 吞吐 +1.8%、interactivity -1.0%。
- 与 `lazy_offload` 模式的关系：lazy 路径本来就"已知在 pool 中的块不再查询/存储"，本 PR 把类似语义带到默认的 eager store 路径。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 改动 |
|------|------|
| `vllm/distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py` (+14 -8) | `build_connector_meta` 的 new-request 分支给 `_store_plans` 传 `hit_tokens=request.num_computed_tokens`；`_store_plans` 新增 `hit_tokens` 参数，与 `load_spec.external_tokens` 取 max 后做驻留检查；`_restored_store_blocks` 的 `restored_tokens` 参数改名 `hit_tokens`，docstring 更新 |
| `tests/v1/kv_connector/unit/test_umbp_core.py` (+13 -6) | `test_restored_prefix_skips_resident_blocks` → `test_prefix_hit_skips_resident_blocks`，参数化为 local/restored 命中 × resident True/False/None，并断言只查询一次、查询的正是命中 key |

### 3.2 架构 / 流程图

new-request 分支的 store 计划流程（改动后）：

```mermaid
flowchart TD
    A[build_connector_meta: scheduled_new_reqs] --> B{有 pending load plans?}
    B -- 是 --> L[meta.load_requests，本步不计划 store]
    B -- 否 --> C["_store_plans(hit_tokens = request.num_computed_tokens)"]
    C --> D["mark_saved: saved_tokens 0 → token_count"]
    D --> E["hit_tokens = max(hit_tokens, load_spec.external_tokens)（若有 load_spec）"]
    E --> F{hit_tokens > 0?}
    F -- 否 --> P[全部 block 计划 store]
    F -- 是 --> G["_restored_store_blocks: 同步 _lookup_all_ranks（命中范围内、非 NULL 的 block）"]
    G --> H{查询结果}
    H -- 全部 rank 驻留 --> S[跳过该 block]
    H -- 缺失 / None / 异常 --> P
    S --> Q[其余 block 生成 BlockStoreBatch]
    P --> Q
```

改动前后对比：

```mermaid
graph LR
    subgraph main
        M1[本地 GPU 命中块] -->|无检查| M2[全部计划 store → server 回 already exists]
        M3[pool 加载块] -->|驻留检查| M4[只 store 已被驱逐的块]
    end
    subgraph 本 PR
        N1[本地 GPU 命中块 + pool 加载块] -->|统一驻留检查| N2[只 store 已被驱逐或查询失败的块]
    end
```

### 3.3 关键实现细节

- `hit_tokens` 只在 new-request 分支传入（`scheduler.py:943`）。cached-request 分支（chunked prefill 续块、sync load 之后的下一步）仍只依赖 `tracker.load_spec`；由于 new-request 分支的 `mark_saved` 已把水位推进到命中末尾之后，续块不会再碰到本地命中范围，所以这里不需要再传。
- `LoadSpec.external_tokens` 本身就是 local + external 的命中末尾（`get_num_new_matched_tokens` 里 `external_tokens=matched_tokens = num_computed_tokens + need_to_load`），所以 main 上"有加载"的请求其实已经覆盖了它的本地命中部分；本 PR 新增覆盖的是"只有本地命中、没有 pool 加载"的请求，以及 async load 完成后重新 admit 的请求。
- 抢占后恢复的请求在 core 里同样走 `scheduled_new_reqs`（`vllm/v1/core/sched/scheduler.py` 注释 "A resumed request is re-sent in full, like a new one"），因此也会受益。
- 失败语义保持保守：standalone/embedded handle 查询失败时返回 `None`，`all()` 判为非驻留，照旧 store；`_lookup_all_ranks` 抛异常时 `_restored_store_blocks` 返回 `{}`，全部照旧 store。
- SWA bounded replay 会让 `request.num_computed_tokens` 减去 replay token，被 replay 的命中尾块落在 `hit_tokens` 之外，仍照旧 store（作者在 Details 里提到"每请求 1 个块"就是这部分）。

## 4. 涉及的技术原理 (Technical Principles)

- **vLLM KV connector 的 scheduler/worker 分工**：scheduler 侧在 `build_connector_meta` 里决定本步 load/store 哪些 block（只生成元数据），worker 侧按元数据 pin block、发起传输。scheduler 侧的任何同步 I/O 都直接加在 engine 主循环的 step 延迟上。
- **Prefix cache 命中的两种来源**：`num_new_local_computed_tokens`（本地 GPU prefix cache）+ `num_external_computed_tokens`（connector 从外部 pool 加载）；二者之和就是 `NewRequestData.num_computed_tokens`（再减去 SWA replay 的 token）。
- **UMBP key 与驻留查询**：每个 block 对象由 `BlockIdentityCodec` 编成 key，TP/PCP/DCP 下每个对象可能有多个 rank key（`keys_per_object`），对象驻留要求所有 rank key 都存在。`_lookup_all_ranks` 先问 rank 0 的所有对象，再只问 rank 0 持有对象的其余 rank key。
- **put 幂等与 LRU 语义**：本 PR 的"pool 内容不变"论证依赖 MORI 1.2.4 standalone server 的行为：对已存在 key 的 put 返回 `kSuccessAlreadyExists`、不拷贝也不刷新 LRU（LRU 只在 Commit 时插入、在 Resolve/load 时续期，`BatchExists` 不触碰）。vLLM 的 `docker/Dockerfile.rocm_base` 确实 pin 的是 `MORI_BRANCH="v1.2.4"`，但这条语义本身只能从 mori 源码确认，本次静态 review 无法验证。
- **standalone 查询的 fail-fast**：`_StandaloneSchedulerHandle._call` 有 `lookup_timeout_ms`（默认 1 s）超时，并且一次超时未返回之前，后续调用立即失败，所以 pool 卡住时每个 step 最多被卡一次。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有任何 issue comment、review comment 或 review；GitHub 已自动请求 @ApostaC、@orozery、@ivanium、@wzhao18、@NickLucche、@xuechendi review（kv-connector CODEOWNERS）。
- PR 描述勾选了 AI assistance，并带 "Generated with Claude Code" footer；描述本身把根因和机制讲得很清楚（WHY 而不仅是 WHAT），作者也给出了"在 main 上新用例失败、本 PR 上通过"的对照，AI 代码风险不高，但数字一致性有出入（见 §7 📝）。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| scheduler 线程上新增的同步查询 | Medium | 见 §7 ⚠️【性能】；端到端收益已报告，但查询本身的 step 延迟没有单独数据 |
| embedded 模式语义未验证 | Medium | 见 §7 ⚠️【兼容性】；作者的语义论证和测量都只针对 standalone server |
| AMD 硬件 CI 未跑 | Medium | 见 §7 ⚠️【测试】 |
| 正确性（数据错误） | Low | 跳过 store 只可能让 pool 少一个块（以后 miss 并重算），不会让加载读到错误 KV；查询失败或 rank 不可用时照旧 store |
| 依赖 MORI put 语义 | Low | 如果以后 MORI 的 put 会刷新 LRU，跳过 store 会改变热前缀的驱逐顺序；见 §7 📝【注释/文档】 |
| KV events | Low | 对已驻留块不再 store，也就不再通过 `_queue_event_objects` 重新登记；块在第一次计算/存储时已经发布过事件，只有 `kv_event_max_objects` 满载被抑制的对象以后少了一次补发机会 |
| 测试覆盖 | Low | 新用例只覆盖单 group、单 rank；见 §7 📝【测试】 |

---

## 7. Review 意见 (Findings)

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 性能 | — | 1 | — |
| 测试 | — | 1 | 1 |
| 兼容性 | — | 1 | — |
| 注释/文档 | — | — | 2 |
| 可维护性 | — | — | 1 |

---

**⚠️【性能】新增的驻留查询在 scheduler 线程上逐请求同步执行，不受 `lookup_async` 约束，`enable_lookup=false` 时也会发起** `[已验证]`（step 延迟影响 `[推测]`）

- **问题**: `scheduler.py:1632-1638` 只要 `hit_tokens > 0` 就调用 `_restored_store_blocks` → `_lookup_all_ranks` → `runtime.lookup()`，这是在 `build_connector_meta` 里直接执行的同步 RPC（standalone 为 `batch_exists` 调用，embedded 为每个 rank 一次 Unix socket 往返）。main 上这一调用只发生在有 `load_spec` 的请求上，而这类请求刚做过一次成功的 lookup；现在约 92% 的新请求（只有本地命中）都会多一次同步查询，而且一步内多个新请求是逐个串行查询，没有合并成一次 batch。`lookup_async=true` 的文档语义是"Look up the pool off the scheduler thread"，`enable_lookup=false` 的文档语义是"the connector only stores"，这两种配置下本 PR 都会在 scheduler 线程上新增查询，文档也没有更新。
- **影响**: 高并发突发 admit（如 c2048）时，每步的 scheduler 延迟增加"新请求数 × 一次 RPC 往返"。查询的 key 数量与命中长度成正比（长 agentic prompt 下每个请求可达数百个 key × rank 数）。pool 卡住时，standalone 每步最多卡 `lookup_timeout_ms`（1 s）一次；embedded 的 `_MoriSchedulerHandle` 没有 fail-fast，每次调用每个 rank 都可能等到 1 s 超时。端到端 TTFT 收益说明正常情况下净收益为正，但查询本身的成本没有被单独测量。
- **行动**: 建议作者补充查询延迟数据（如每步新增查询耗时 p50/p99，或复用现有 `lookup_sync_delay` 类指标）；考虑把同一步所有新请求的命中 key 合并为一次 `_lookup_all_ranks`。另外请明确 `enable_lookup=false` / `lookup_async=true` 下的预期行为（跳过检查，或在文档中写明 store 也会查询）。

**⚠️【测试】AMD 硬件 CI 未运行，GPU 相关的 UMBP 用例只在更早的 main 上验证过** `[已验证]`

- **问题**: `gh pr checks` 只有 pre-commit / DCO / mergify 等 GitHub Actions，没有任何 Buildkite job（PR 尚无 `ready` label）。`.buildkite/test-amd.yaml` 中 ":amd: (MI355 DPX) UMBP Connector Unit Tests"（`pytest tests/v1/kv_connector/unit/test_umbp_*.py`，需 `import mori`）的 `source_file_dependencies` 包含 `vllm/distributed/kv_transfer/kv_connector/v1/umbp/`，会被本 PR 触发但尚未运行。作者在 PR head 上只在无 GPU 的 CPU 容器里跑了 133 个用例，含 GPU 的 138 个用例是"在更早的 main 上、用相同 diff"跑的。
- **影响**: 依赖真实 mori 与 GPU 的 UMBP 用例（hybrid 精确恢复、store 等待 compute stream 等）没有在当前 base 上的 PR head 验证过；最近 UMBP 与 core 的改动很频繁（如 #75614、#74817），基线漂移可能被漏掉。
- **行动**: 建议作者在合入前加 `ready` label，跑通 MI355 UMBP Connector Unit Tests（以及触发到的 KV-offload LM Eval job），并在 PR 描述中贴上结果。

**⚠️【兼容性】embedded 模式下"跳过已驻留块不改变 pool 内容"的论证与性能收益都未验证** `[推测]`

- **问题**: PR 的语义论证（Details 部分）明确限定为 "MORI 1.2.4 standalone server"（`PeerPool::BatchAllocate`、`PageBackend` LRU），两组测量也都是 standalone pool。而 `UMBPStoreConnector` 同样支持 embedded 模式（`runtime/embedded.py`，每个 engine 的 worker 进程内有 MORI client，scheduler 通过 Unix socket 由 worker 线程回答 `batch_exists`）。embedded 模式下对已存在 key 的 put 是否同样不拷贝、不刷新 LRU、不触发 DRAM/SSD 分层晋升，diff 和描述都没有说明。
- **影响**: 如果 embedded client 的 put 会刷新 LRU 或晋升层级，本 PR 会改变 embedded 模式的驱逐顺序（热前缀可能更早被驱逐，命中率下降）。另外 embedded 的查询由 worker 进程中的 Python 线程处理（会持有 GIL），新增查询把一部分成本移到了 worker 进程，与 PR 想省掉的"worker 侧 GIL 开销"是同一类成本。
- **行动**: 建议作者确认 embedded 模式下 MORI put 对已存在 key 的语义（附 mori 源码位置），并至少补一组 embedded 模式的 store 计数或命中率对比；如果语义不同，应按 runtime 区分是否启用该跳过逻辑。

**📝【注释/文档】跳过 store 的正确性依赖 MORI 的 put 语义，但代码里没有写明** `[已验证]`

- **问题**: `_store_plans` 新 docstring（`scheduler.py:1587-1591`）只写了"只有 pool 不再持有时才 store"，没有说明前提：对已驻留 key 的 re-put 在 MORI（当前 pin v1.2.4）中是 no-op、不刷新 LRU。这一前提只出现在 PR 描述的折叠部分里。
- **影响**: 以后 MORI 升级、put 开始刷新 LRU 时，维护者无法从代码看出这里的跳过会改变驱逐行为。
- **行动**: 建议作者在 docstring 或 `_restored_store_blocks` 处补一句注释，说明依赖的 MORI put/LRU 语义及其版本。

**📝【测试】新用例只覆盖单 group、单 rank、`None` 失败路径** `[已验证]`

- **问题**: `test_umbp_core.py:1411-1445` 使用单个 full-attention group、单 rank topology（每个对象一个 key）。本地命中路径没有覆盖：TP>1 时多 rank key 的 `all()` 判定（部分 rank 驻留时应照旧 store）、hybrid 模型的 SWA group 中命中范围内的 `NULL_BLOCK_ID` 过滤、以及 `_lookup_all_ranks` 抛异常（不是返回 `None`）的分支。
- **影响**: 这些分支在 main 上只被 restored 路径使用；现在本地命中会让它们承担约 92% 的请求流量，回归风险随之上升。
- **行动**: 建议作者至少补一个多 rank 部分驻留的用例和一个 hybrid（full + sliding window）本地命中的用例。

**📝【注释/文档】PR 描述中的单节点计数无法自洽** `[已验证]`

- **问题**: ① main 一侧：提交 4,544 个对象，但"server 写入 552 + 其余 4,195 个 already exists" = 4,747；② 本 PR 一侧：582 被描述为"488 个新算块 + 每请求 1 块（96）"= 584；且如果那 96 个尾块都是 server no-op，写入数应接近 488 而不是 552（582 − 552 = 30 个 no-op）。差值 203 恰好等于描述中的 load 对象数，可能是计数口径不同。
- **影响**: 不影响代码，但这是 PR 的核心证据，读者无法据此确认"server 写入量不变"的结论。AgentX 数字（18 TB → 1.50 TB、TTFT -18.2%）没有附原始输出，同样 `[unverified]`。
- **行动**: 建议作者说明各计数的来源与口径（客户端 metrics 还是 server debug log、是否把 load 计入），并修正 488 + 96 的表述（例如每个 DP rank 的第一个请求没有命中）。

**📝【可维护性】`_restored_store_blocks` 的函数名已与语义不符** `[已验证]`

- **问题**: 该函数现在处理全部 prefix hit（本地 + 加载），docstring 已改为 "prefix-hit blocks"，但函数名仍是 `_restored_store_blocks`，`_store_plans` 中的局部变量 `resident_blocks` 也沿用旧语境。
- **行动**: 建议作者顺手改名为 `_resident_hit_blocks` 之类，以免以后读者误以为只覆盖 pool 加载的块。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

改动小，方向正确：复用已有的驻留检查，失败语义保守（查询失败或 rank 不可用时照旧 store），没有发现会导致错误 KV 的输入组合。合入前需要：说明并量化 scheduler 线程上新增的同步查询（以及它与 `lookup_async` / `enable_lookup` 的关系），跑通 MI355 UMBP 单测 job，并确认 embedded 模式语义。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:1632-1638` — ⚠️ comment

```text
This now runs a synchronous `_lookup_all_ranks` on the scheduler thread for every admitted request with a local hit, one RPC per request rather than one batch per step. Before this change, only requests that had just been looked up for a load hit this path. It also runs with `lookup_async=true` (documented as "off the scheduler thread") and with `enable_lookup=false` (documented as "only stores"). The end-to-end TTFT numbers look good, but could you report the added per-step lookup latency? Consider batching the residency keys of all new requests in a step into one lookup, and either skip the check or update the docs for those two options.
```

**C2** `vllm/distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:1587-1591` — ⚠️ comment

```text
Skipping resident blocks only leaves the pool unchanged because a re-put of an existing key is a no-op that does not refresh the LRU (MORI v1.2.4, per the PR description). That assumption isn't written down in the code. If a later MORI makes put refresh recency, this skip would change eviction order for hot prefixes. Could you add a short comment here naming that dependency and the MORI version?
```

**C3** `tests/v1/kv_connector/unit/test_umbp_core.py:1411-1413` — ⚠️ comment

```text
The new local-hit cases use a single full-attention group with one rank key per object. With this change, the residency path serves most traffic, so I think it is worth covering a TP>1 case where only some rank keys are resident (the block should still be stored), and a hybrid full + sliding-window local hit where NULL blocks inside the hit range must be skipped.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks, this is a clean, small change: it reuses the existing residency check for every admitted prefix hit, and an unavailable or failed lookup still stores everything, so pool contents stay safe. Before merging, I'd like three things: numbers for the synchronous per-request lookup now on the scheduler thread, plus a decision on how it interacts with lookup_async and enable_lookup; a code comment noting the dependency on MORI's no-refresh put semantics; and a run of the MI355 UMBP connector unit test job, which has not run yet. Approve after these.
```
