---
pr: 69540
repo: vllm-project/vllm
head_sha: f49666688523444dda236231b6c77b5e4e2b1683
verdict: needs-work
reviewed_at: 2026-11-30T04:15:00Z
skill: vllm-rocm-pr-review
---

# PR #69540: [KV Offload] Remove O(n) heap compaction stalls in CPU LRU policy

> **Author**: @dorado269 | **State**: OPEN | **Date**: 2026-11-24（11-27 rebase 到 main `5286d51a`）
> **Branch**: `kv-offload-lru-no-heap-compaction` → `main` | **Labels**: ready, nixl
> **Changes**: +687 -93 lines across 3 files | **ROCm 相关性**: 不相关（平台无关的 CPU KV offload 淘汰策略，纯 Python；只是 E2E 数据在 MI355X 上采集）
> **CI 状态**: head `f4966668` 上只有 DCO / mergify / readthedocs / Meta internal 检查，没有 Buildkite（upstream）和 AMD CI 的运行记录。
> **合入环境**: merge-base 为 main `5286d51a`。之后 main 上没有提交改动这三个文件，因此与当前 main（`8aceb970`）不冲突。11-26 mergify 报告的冲突已在 11-27 的 rebase 中解决。
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见（非 ROCm 路径，只做卫生检查和通用的正确性/设计检查）。

---

## 1. 总结 (Summary)

CPU KV offload 的 `LRUCachePolicy` 用一个延迟失效的最小堆维护淘汰顺序：每次更新 rank 都 push 一条新记录，堆的大小达到可淘汰集合的 2 倍时，`_maybe_compact_heap` 会重建整个堆；`_update_heap` 在一次更新涉及 ≥1/4 可淘汰集合时也会批量 `heapify`。两者都是 O(E)，并且在调度线程上执行。当 host 层有数百万个 chunk 时，每次重建会阻塞 0.5–3 s。本 PR 把堆换成**精确有序索引**：每个保留类别（无租约 / 有租约）各一个 `_EvictionIndex`，由按插入顺序排列的 `tail`（`OrderedDict`）加有界有序子列表 `_SortedEntries` 组成，每个可淘汰 key 在索引中恰好出现一次。淘汰时先遍历无租约类，再遍历有租约类，类内按 (rank, key) 递增，顺序与原来的堆完全相同。

## 2. 背景与动机 (Background & Motivation)

- 在 agentic 多轮负载中，一个请求结束时 `on_request_finished` 会对整段前缀（可能有上百万 token、数万个 chunk）重新分配 rank，很容易触发 `_update_heap` 的批量重建；堆中堆积的过期记录又会周期性触发 `_maybe_compact_heap`。
- 作者的数据：
  - 2M chunk 的 CPU 回放（rebase 后）：`on_request_finished` 的最大耗时从 3.008 s 降到 0.289 s，`complete_load` 的最大耗时从 3.077 s 降到 0.109 s，策略总 CPU 时间降低 35.8%。
  - MI355X 服务端：每小时 54 次 compaction 降到 0，≥0.5 s 的 GPU 空闲间隔减少 44.6–64.6%；吞吐变化（+2.1%）在约 4% 的波动范围内。
  - 服务端数据来自 rebase 前的 `f179348`，那时 main 还没有 #70026 的保留类别排序。
- 上游背景：#70026（11-26 合入）给 LRU 增加了“优先淘汰无租约 chunk”的排序，本 PR rebase 后把它整合为两个独立索引。
- 相关 open PR：#64213、#63578、#57813 都引用了 `_push_evictable` / `_maybe_compact_heap` / `_heap`。本 PR 保留了 `_push_evictable`，语义不变。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/v1/kv_offload/cpu/policies/lru.py` (+181 -91) | 新增 `_SortedEntries`（类似 sortedcontainers 的分块有序列表：子列表目标长度 512，超过 1024 时分裂，空子列表会被删除）和 `_EvictionIndex`（`tail: OrderedDict` + `sorted_entries` + `sorted_ranks`）；`_evictable` 由 `set` 改为 `dict[key, retained]`；删除 `_heap`、`_maybe_compact_heap`、`_rebuild_heap`、`_update_heap`、`_is_current`；`evict` 改为在 `chain(index_unretained, index_retained)` 上按序遍历；`n <= 0` 时直接返回 `[]` |
| `tests/v1/kv_offload/cpu/policies/test_lru.py` (+504，新文件) | `_HeapLRUReference`：main 上堆实现的逐字副本，只改了类名；24 个 seed × 800 步的随机差分测试（覆盖 store / access / pin / unpin / 租约变化 / finish / evict / remove / clear），每一步对比状态并检查索引不变量；另有若干定向用例，以及 `_SortedEntries` 的分裂测试 |
| `tests/v1/kv_offload/cpu/test_manager.py` (+2 -2) | 原测试断言 `len(policy._heap) < 64`，改为断言 `_iter_evictable()` 中只有 1 条记录 |

### 3.2 架构 / 流程图

```mermaid
classDiagram
    class LRUCachePolicy {
        chunks: dict~key, ChunkStatus~
        _ranks: dict~key, (int,int)~
        _evictable: dict~key, bool retained~
        _indexes: (_EvictionIndex unretained, _EvictionIndex retained)
        _push_evictable(key)
        _unindex(key)
        _update_recency(keys)
        evict(n, protected)
        on_retention_changed(key, retained)
    }
    class _EvictionIndex {
        tail: OrderedDict~key, rank~
        sorted_entries: _SortedEntries
        sorted_ranks: dict~key, rank~
        add(key, rank)
        discard(key)
        __iter__() heapq.merge(sorted, tail)
    }
    class _SortedEntries {
        _lists: list~list~(rank,key)~~
        _maxes: list~(rank,key)~
        add(entry)
        remove(entry)
    }
    LRUCachePolicy "1" *-- "2" _EvictionIndex
    _EvictionIndex "1" *-- "1" _SortedEntries
```

```mermaid
flowchart TD
    A["rank 更新"] --> B{"来源"}
    B -- "on_request_finished<br/>_update_recency" --> C["rank = (++next_rank, 0)<br/>全局最大"]
    C --> D["discard 后直接写入 tail 末尾 O(1)"]
    B -- "on_request_access<br/>(request_rank, -pos)" --> E["discard 后调用 add"]
    E --> F{"(rank,key) > tail 最后一条?"}
    F -- 是 --> G["append 到 tail"]
    F -- 否 --> H["插入 _SortedEntries<br/>bisect + 子列表 insort"]
    I["evict(n)"] --> J["chain(无租约索引, 有租约索引)"]
    J --> K["每个索引内 heapq.merge(sorted, tail)<br/>跳过 protected，取满 n 个即停止"]
    K -- "不足 n" --> L["return None，索引不变"]
    K -- "满 n" --> M["unindex + 删除 chunks/_ranks"]
```

### 3.3 关键实现细节

- **tail 只追加的正确性**：所有 rank 都来自单调递增的 `_next_rank`（`insert`、`_get_request_rank`、`_update_recency`），所以 `_update_recency` 产生的 `(next_rank, 0)` 严格大于当前任何已索引的 rank，直接写入 `tail` 末尾仍然保持有序（`lru.py:198-210`）。`on_request_access` 使用请求开始时分配的临时 rank，它可能比 tail 中的记录小，所以走 `add` 的比较分支。
- **每个 key 只有一条记录**：所有写入路径都先 `discard` 或 `_unindex`；`_evictable[key]` 记录 key 当前所在的索引类别，因此租约变化时可以准确地从旧索引中删除。
- **租约在 pin 期间变化**：`on_retention_changed` 在 key 不可淘汰时直接返回；之后 `mark_evictable` 调用 `_push_evictable`，读取当时的 `chunk.retained`，结果正确。
- **淘汰失败时原子不变**：`evict` 先收集候选，数量不足时返回 `None`，不修改索引；旧实现需要把弹出的记录 push 回去，新实现不需要。
- **复杂度**：tail 追加和删除 O(1)；有序部分 O(log S + 512) 次元素移动，分裂或删除子列表还需移动 O(S) 个子列表槽位（2M chunk 时 S≈4000）；淘汰为 O(n + |protected 中命中的前缀|)。
- **代价**：`complete_store` 的总 CPU 时间从 3.82 s 增加到 7.47 s，`prepare_load` 从 3.62 s 增加到 5.94 s（作者已在 Details 中说明）。

## 4. 涉及的技术原理 (Technical Principles)

- **CPU KV offload 与淘汰策略**：`OffloadingConnector` 把 GPU KV block 以 chunk 为单位卸载到 host 内存，`CPUOffloadingManager` 通过 `CachePolicy`（`lru` / `arc`）决定 host 层满时淘汰哪些 chunk。策略的每个回调都在调度线程上同步执行，所以任何 O(E) 操作都会直接拉长 step 间隔。
- **延迟失效堆与精确索引**：延迟失效堆把“更新 key”变成“push 新记录 + 弹出时检查是否过期”，均摊成本低，但过期记录会堆积，必须定期 O(E) 重建。精确索引让每个 key 只有一条记录，更新等于删除加插入，不需要重建，代价是单次更新的常数更大。
- **分块有序列表**：`_SortedEntries` 的做法与 `sortedcontainers.SortedList` 相同：把有序序列切成长度有界的子列表，用每个子列表的最大值做二分定位，再在子列表内二分，并依靠 `list` 的 memmove 完成插入和删除。在 Python 中，这比平衡树快得多。
- **租约（retention lease）**：#70026 引入的 `ChunkStatus.lease_cnt`。有租约的 chunk 只有在无租约 chunk 都被淘汰之后才会被淘汰。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 没有人工 review。claude[bot] 只留言说明 fork PR 不会自动 review；mergify 在 11-26 提示过冲突，11-27 rebase 后已解决。
- 作者在 head 中自行修复了一个回归：上一版 head `40b616de` 中 `evict(-1, set())` 会淘汰一个 chunk（`len(selected) == n` 永远不成立），现在改为 `n <= 0` 时返回 `[]`，并补了回归测试。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 正确性：淘汰顺序 | 低 | 已逐路径核对（见 3.3）；差分测试的参考实现与 main 逐字一致（已用 diff 确认） |
| 测试覆盖：没有 CI | 中 | head 上没有 CI，见 §7 |
| 测试覆盖：差分测试达不到子列表分裂 | 低 | 见 §7 |
| 性能：单次更新常数增大 | 低 | `complete_store` / `prepare_load` 的总时间上升，峰值仍然很低；内存开销未测，见 §7 |
| 可维护性：测试中复制了旧实现 | 低 | 见 §7 |
| 合入协调 | 中 | #64213 / #63578 / #57813 都改这个类，后合入的一方需要 rebase；本 PR 保留了 `_push_evictable` 的语义，可以减轻冲突 |
| 兼容性：ROCm / CUDA | 无 | 纯 Python，与平台无关 |

---

## 7. Review 意见 (Findings)

非 ROCm 相关，已跳过 ROCm 专项规则（aiter / mori / ROCm 平台 / kernel 数值类检查）。以下是卫生检查和通用的正确性/设计意见。

| 类型 | 🔴 | ⚠️ | 📝 |
|------|----|----|----|
| 测试 | — | 1 | 1 |
| 可维护性 | — | — | 1 |
| 性能 | — | — | 1 |

**⚠️【测试】head 上没有任何 CI** `[已验证]`

- **问题**: head `f4966668` 的 checks 只有 DCO / mergify / readthedocs / Meta internal，没有 Buildkite，也没有 AMD CI。PR 描述中的 131 passed 是作者在 ROCm 镜像中用 CPU 跑的；rebase 后的差分验证在 `9c3a2417` 上进行，用了 `--noconftest`，因为那个镜像的 PyTorch 不支持全局 fixture。`tests/v1/kv_offload` 在 upstream 的 V1 测试 job 和 AMD 的 “(MI355 DPX) V1 Core” job（`.buildkite/test-amd.yaml:5531-5541`）中都会运行。
- **影响**: 新测试文件有 504 行、24 个随机 seed，还没在标准 CI 环境（带正常 conftest）中跑过；也没有确认它在 CI 上的耗时可以接受。
- **行动**: PR 已经有 `ready` label，建议作者在 head 上执行 `/ci run`，确认 V1 测试 job 中 `tests/v1/kv_offload` 全部通过，并记录 `test_lru.py` 的耗时。

**📝【测试】差分测试的规模达不到 `_SortedEntries` 的子列表分裂** `[已验证]`

- **问题**: `test_lru_eviction_matches_heap_reference` 每个 seed 最多 800 步，其中约 25% 是插入，capacity 从 (8, 64, 400) 中选取（`test_lru.py:276`），所以策略中最多几百个 chunk，而子列表分裂需要单个子列表超过 `2 * _SUBLIST_LOAD = 1024` 条记录（`lru.py:23`）。分裂、删除空子列表以及跨子列表的 `remove` 只在独立的 `test_sorted_entries_matches_sorted_list_across_sublist_splits` 中测试，没有和策略层的 tail/sorted 迁移、租约切换、淘汰结合起来测。
- **影响**: 目前看不出 bug（`_SortedEntries` 的独立测试对比了 `sorted()`），但 `_EvictionIndex` 与多子列表结构的交互没有被差分测试覆盖，而这恰恰是生产环境（百万级 chunk）的常态。
- **行动**: 建议在差分测试中对一部分 seed 用 `monkeypatch.setattr(lru, "_SUBLIST_LOAD", 4)`，这样几十个 chunk 就会频繁分裂和删除子列表，几乎不增加耗时。

**📝【可维护性】测试中保存了一份 190 行的旧堆实现副本** `[已验证]`

- **问题**: `_HeapLRUReference`（`test_lru.py:40-232`）与 main `5286d51a` 的 `lru.py` 逐字相同，只改了类名。作为合入前的差分证据，这很有说服力；但合入之后它会成为长期存在的“旧实现快照”。#64213 / #63578 / #57813 等 PR 如果修改了 rank 的分配语义，就必须同步修改这个副本，否则差分测试会失败。
- **影响**: 后续修改 LRU 语义的 PR 维护成本更高，而且容易把副本改成和新实现一样，导致测试失去意义。
- **行动**: 建议作者考虑在合入版本中改用一个简单的暴力参考：每步都检查 `evict` 结果等于 `sorted((retained, rank, key) for key in _evictable if key not in protected)[:n]`。rank 的分配逻辑本 PR 没有修改，已有测试覆盖。完整的堆差分测试可以保留在 PR 描述或单独的脚本中。如果维护者希望保留，也可以接受，至少在 docstring 中注明“frozen at 5286d51a; update or delete when LRU ranking semantics change”。

**📝【性能】内存开销未测量** `[已验证]`（具体数值 `[推测]`）

- **问题**: 每个可淘汰 key 现在占用 `_evictable` 的一个 dict 条目，以及 `tail`（C 实现的 `OrderedDict`，每个条目比 dict 多一个链表节点）或 `sorted_ranks` + `_SortedEntries` 中的一个元组。旧实现是一个 set 条目，加上最多 2 倍可淘汰数量的堆元组。PR 只报告了 CPU 时间。
- **影响**: 2M chunk 时，两种实现的内存量级可能接近，新实现也可能多出几百 MB 的 Python 对象，需要实测才能确定。对于 host 内存与 KV offload 层共享的部署（作者自己的服务端是两个 server 共享一个节点的 host 内存），这一点值得确认。
- **行动**: 建议在 2M chunk 回放中顺便记录两种实现的峰值 RSS（或用 `tracemalloc` 统计），并写进 Details 的 trade-off 一条。

## 8. 结论 (Verdict)

**⚠️ NEEDS WORK**

设计清楚，正确性论证扎实：所有 rank 都来自单调计数器，所以 tail 只追加是成立的；每个 key 只有一条记录；淘汰失败不会改动索引；差分测试的参考实现与 main 逐字一致。合入前需要在 head 上跑一次 CI。另外建议让差分测试覆盖子列表分裂，并考虑合入后如何处理测试中的旧实现副本。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/v1/kv_offload/cpu/policies/test_lru.py:272-276` — ⚠️ comment

```text
There is no CI run on the current head yet: only DCO/mergify/readthedocs show up. The rebased differential run used --noconftest, so this 504-line suite has not yet run with the normal fixtures. Since the PR already has the ready label, could you trigger /ci run and confirm that tests/v1/kv_offload passes in the V1 test job? It would also help to note how long test_lru.py takes there.
```

**C2** `tests/v1/kv_offload/cpu/policies/test_lru.py:276` — ⚠️ comment

```text
With at most 800 operations per seed (about a quarter of them inserts) and capacity in (8, 64, 400), the policy never holds more than a few hundred chunks. _SortedEntries therefore never splits or drops a sublist in this differential test, because that needs more than 2 * _SUBLIST_LOAD = 1024 entries. Splits are only exercised by the standalone _SortedEntries test, not together with tail/sorted moves, lease switches and evictions. Consider monkeypatching lru._SUBLIST_LOAD to something like 4 for half of the seeds, so the multi-sublist paths are covered at almost no extra cost.
```

**C3** `tests/v1/kv_offload/cpu/policies/test_lru.py:40` — ⚠️ comment

```text
_HeapLRUReference is a verbatim copy of main's heap policy (I diffed it against 5286d51a). It is great evidence for this PR, but once merged it becomes a frozen snapshot that #64213, #63578 or #57813 would have to keep in sync whenever ranking semantics change. Could the merged test use a brute-force oracle instead? For example, assert that evict(n, protected) equals sorted((retained, rank, key) for evictable keys not in protected)[:n], since rank assignment itself is unchanged here. If you prefer to keep the copy, a docstring note on when to update or delete it would help.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The exact-order index is a clean replacement for the lazy heap. Every rank comes from the monotonic counter, so the tail-append fast path is valid, each evictable key has exactly one entry, and a failed eviction leaves the index untouched. The differential reference matches main verbatim. Before merge, please get a CI run on the current head, since none has run yet. I would also suggest shrinking _SUBLIST_LOAD in part of the differential test so sublist splits are covered, and reconsidering the frozen heap copy in the merged tests. Happy to approve after CI passes.
```
