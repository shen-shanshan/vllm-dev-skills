---
pr: 75078
repo: vllm-project/vllm
head_sha: 3a8859ee5f42daa834bbad18649e918ec04f4643
verdict: lgtm
reviewed_at: 2026-12-17T03:08:15Z
skill: vllm-rocm-pr-review
---

# PR #75078: [Bugfix][EPLB] Relocate expert when all underfilled GPUs hold target in lpt_2d._plan_layer

> **Author**: @shangrilar | **State**: OPEN | **Date**: 2026-12-16
> **Branch**: `fix/eplb-lpt2d-augmenting-placement` → `main` | **Labels**: bug
> **Changes**: +91 -3 lines across 2 files | **ROCm 相关性**: 不相关（`lpt_2d` 是与平台无关的 EPLB 放置策略；它在 DSv4.1-Flash DEP8 MI355X 部署中使用，但本 PR 不涉及任何 ROCm 代码路径）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 review 意见。
> Review 基于 head `3a8859ee`，静态审查，未运行 PR 代码。

---

## 1. 总结 (Summary)

`lpt_2d` 策略（#74254）在从零规划一层的专家放置时（`_plan_layer`）使用贪心 vector LPT：每个副本放到“未满且尚未持有该专家”的 GPU 中代价最小的那个。负载偏斜时可能出现所有未满 GPU 都已经持有当前专家 `e` 的情况，此时 `best` 保持 `-1`，`held[-1].append(e)` 会把 `e` 塞进最后一块 GPU，导致该 GPU 超出容量或出现重复专家，展平后其他 GPU 的边界也会错位。本 PR 在这种情况下做一次一跳重定位：从某个不含 `e` 的满 GPU 上挪走一个专家 `x` 到一个不含 `x` 的未满 GPU，再把 `e` 放进腾出的位置。正常路径的结果保持逐位不变。

## 2. 背景与动机 (Background & Motivation)

- `lpt_2d`（#74254，2026-12-16 合入）把 decode 和 prefill 两类 step 的专家负载作为两个目标，GPU 代价取两者中的较大值；对不均衡度超过 `full_replan_imbalance` 的层调用 `_plan_layer` 从零规划，其余层做增量 swap / retarget。
- `_plan_layer` 先按每副本峰值负载分配副本数 `nrep`（每个专家不超过 `num_gpus` 个），再按每副本负载降序贪心放置。同一专家的副本在排序中相邻；低副本数的专家可能先把部分 GPU 填满，之后高副本数专家的剩余副本就可能找不到合法位置。
- PR 给出确定性复现：`EP=4, E=8, S=16`，`total=[15,4,1,1,1,1,2,1]`、`prefill=[14,1,0,0,0,0,1,0]`，main 上 GPU 1 会得到 `[0, 4, 6, 0]`。作者的随机压测中，2400 个用例里有 3 个会走到这个分支。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 文件 | 改动 |
|------|------|
| `vllm/distributed/eplb/policy/lpt_2d.py` (+50/−3) | `_plan_layer`：`held` 从 `list[list[int]]` 改为 `list[set[int]]`；`best == -1` 时执行一跳重定位，更新两个 GPU 的 `held` 和 `load` |
| `tests/distributed/test_eplb_algo.py` (+41) | 确定性复现用例 `test_lpt_2d_relocates_when_all_underfilled_gpus_hold_expert`；随机偏斜负载（1D `EplbStats` + 2D `PhasedEplbStats`，3 种规模 × 250 层）的不变量测试 |

### 3.2 架构 / 流程图

```mermaid
flowchart TD
    A["按 (-peak/nrep, e) 排序的副本序列"] --> B["取下一个副本 e，w = V[:, e] / nrep[e]"]
    B --> C{"存在未满且不含 e 的 GPU?"}
    C -- 是 --> D["选 (max, sum) 代价最小的 GPU<br/>held.add(e), load += w（与原逻辑一致）"]
    C -- 否（best == -1） --> E["free_gpus = 所有未满 GPU（都已含 e）"]
    E --> F["枚举不含 e 的满 GPU g_full 及其专家 x"]
    F --> G["为每个 x 选不含 x、加入后代价最小的 g_free（按 x 缓存）"]
    G --> H["打分 m_key = (两 GPU 新代价的 max, 新代价之和, 新负载总和)"]
    H --> I["执行最优移动：x: g_full → g_free；e → g_full"]
    D --> J{"还有副本?"}
    I --> J
    J -- 是 --> B
    J -- 否 --> K["按 GPU 展平 sorted(held[g])"]
```

### 3.3 关键实现细节

- **快速路径不变**（`lpt_2d.py:52-61`）：候选条件、打分 key、选择顺序与原代码相同。`held` 改为 set 只影响成员判断，展平时本来就用 `sorted(h)`，因此 `best != -1` 时输出逐位一致。
- **重定位一定存在**（注释 `:62-65`）：当前要放的是 `e` 的第 k+1 个副本（k < `nrep[e]` ≤ `num_gpus`），持有 `e` 的 GPU 只有 k 个，所以至少有一个 GPU 不含 `e`，而它必然是满的（未满 GPU 都含 `e`）。任一未满 GPU 含 `e` 外最多 `spg - 2` 个专家，满 GPU 有 `spg` 个不同专家且都不是 `e`，两者差集至少 2 个，所以 `x` 一定存在。`assert best_move is not None`（`:100`）因此不会触发。
- **打分**：`best_free[x]` 按 `x` 缓存它的最佳接收 GPU。在一次重定位内负载不变，所以缓存有效；`g_free` 一定是未满 GPU，不会等于 `g_full`。移动的 key 先看两块 GPU 新代价的最大值，再看代价和、负载和，取字典序最小。
- **结果保护不变**：`rebalance_experts` 最后仍会比较新旧放置的 decode+prefill 不均衡度，改善不足 `min_improvement` 时保留旧放置。所以即便重定位质量一般，也不会让已有放置变差。

## 4. 涉及的技术原理 (Technical Principles)

- **EPLB 物理到逻辑映射**：每层 `num_slots` 个物理专家槽，均分到 `num_gpus` 个 EP rank（每个 GPU `spg = num_slots / num_gpus` 个槽）；`phy2log` 行按 GPU 块顺序展平。同一 GPU 上放两个相同专家是浪费，因为路由只会把 token 分给其中一个副本的等价位置，有效副本数减少；GPU 块边界错位还会让其他 GPU 的专家集合整体改变。
- **LPT（Longest Processing Time）贪心**：按任务大小降序，依次放到当前负载最小的机器。这里有“同一 GPU 不放重复专家”和“每 GPU 恰好 spg 个槽”两个约束，贪心可能卡死，需要回溯或增广。本 PR 的一跳重定位相当于长度为 1 的增广路径。
- **两目标代价**：`V` 是 `[K, E]`（K = decode / prefill 两个目标，各自归一化），GPU 代价取 `max_k load[g, k]`；打分 key 用 `(max, sum)` 实现字典序比较。

## 5. 评论区讨论亮点 (Discussion Highlights)

目前没有人工 review。Claude bot 提示 fork PR 不跑自动 review。作者在描述中 cc 了 @shen-shanshan（#74254 作者）和 @Fangzhou-Ai。

PR 描述的验证：
- main（`e39054a1e`）上两个新用例失败（`len({0,4,6}) == 3 != 4`），PR head 上 39 passed / 2 skipped（CPU 环境跳过 cuda/xpu 设备用例）。
- 额外压测：2400 个随机 1D/2D/3D 用例，其中 2397 个未走 fallback 的结果与 main 逐位一致；另有 3000 个非对称 2D 用例，以及 `EP=64, E=256, S=320` 10 层规模检查（596.2 ms）。这些数字来自作者本地脚本，脚本未附在 PR 中，本 review 视为 `[unverified]`。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| main 上的错误放置 | Medium（本 PR 修复） | 只影响负载均衡：每个专家的副本总数不变，模型输出仍正确，但会出现同 GPU 重复专家、GPU 边界错位，不均衡度反而可能被“接受” |
| 快速路径回归 | Low | 已静态核对逐位等价；作者压测也确认 |
| fallback 放置质量 | Low | 一跳贪心不保证最优；最终仍有 `min_improvement` 保护 |
| 测试覆盖 | Low | 随机用例中只有 `(6, 10, 24)` 在 main 上触发 fallback，见 §7 📝 |
| 性能 | Low | fallback 是 O(G·spg·G) 的 Python 循环，只在少数情况触发；作者测得大规模 10 层 596 ms |
| CI | Low | fork PR 未加 `ready`，`pre-run-check` 失败，Buildkite 未运行 |

---

## 7. Review 意见 (Findings)

非 ROCm 相关，已跳过 ROCm 专项规则。下面除 HK 检查外，还包含对 `lpt_2d` 算法正确性的通用核对。

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---|---|---|---|
| 测试 | 0 | 0 | 1 |
| 可维护性 | 0 | 0 | 1 |
| **合计** | **0** | **0** | **2** |

核对通过的内容 `[已验证]`：
- 重定位的存在性论证成立（见 §3.3），`assert` 不可达；`g_free != g_full`；`best_free` 缓存在一次重定位内有效。
- `best != -1` 路径输出与 main 逐位一致（set 只影响成员判断，展平本来就排序）。
- `_plan_layer` 的两个调用点（`lpt_2d.py:295`、`:299`）都能受益；后者再经 `_match_gpus` 按 GPU 块重排，要求每块恰好 `spg` 个槽，这一点本 PR 现在可以保证。

**📝【测试】随机不变量测试只有一组规模真正触发了 fallback** `[已验证]`
- **问题**：根据 PR 描述中 main 上的失败日志，`test_lpt_2d_placement_invariants_under_skewed_workloads` 的三组参数中只有 `(6, 10, 24)` 失败，`(4, 8, 16)` 和 `(8, 16, 32)` 在 main 上本来就通过，没有走到 fallback。这个测试能否覆盖新分支取决于 `manual_seed(0)` 与 `_plan_layer` 的排序细节，以后调整 `nrep` 分配或排序时可能悄悄失去覆盖。确定性用例 `test_lpt_2d_relocates_when_all_underfilled_gpus_hold_expert` 已经能锁住这一分支，所以不算缺陷。
- **行动**：建议作者在随机测试的 docstring 中说明它是不变量回归测试，不保证触发 fallback；或在 `(6, 10, 24)` 上额外断言至少有一层走了重定位（比如对 `_plan_layer` 打 patch 计数）。

**📝【可维护性】45 行的 fallback 内联在 `_plan_layer` 主循环中** `[已验证]`
- **问题**：`lpt_2d.py:62-106` 的重定位逻辑（三层嵌套循环 + 两个缓存 + 两种打分 key）直接写在贪心主循环的 `continue` 之后，`_plan_layer` 从约 25 行变成约 70 行，快速路径和修复路径不容易一眼分开。
- **行动**：建议作者把它抽成 `_relocate_for(e, w, V, nrep, held, load, slots_per_gpu)` 之类的辅助函数，主循环中只保留一行调用。这只影响可读性，不阻塞合入。

> CI：fork PR 尚未加 `ready`，Buildkite（含 `eplb-algorithm`）没有运行。建议维护者触发 CI 后再合入。

## 8. 结论 (Verdict)

✅ **LGTM**：bug 的触发条件和后果描述准确，修复的存在性论证严密，正常路径逐位不变，并有确定性复现用例。两条 📝 都是可选改进。合入前需要 CI 跑通。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `tests/distributed/test_eplb_algo.py:985-1006` — 📝 optional

```text
Per the "before" log in the description, only the (6, 10, 24) case fails on main, so the other two parametrizations never reach the relocation branch, and whether (6, 10, 24) does depends on the seed and on the replica ordering in `_plan_layer`. The deterministic reproducer above already pins the branch, so this is fine as an invariant test. Could you either say so in the docstring, or assert that at least one layer took the relocation path (for example by counting calls through a small patch), so the test does not silently lose that coverage if the ordering changes later?
```

**C2** `vllm/distributed/eplb/policy/lpt_2d.py:62-106` — 📝 optional

```text
The relocation logic is correct (the pigeonhole argument in the comment holds, so the assert is unreachable), but inlining 45 lines of nested loops after the `continue` makes the greedy fast path harder to read. Consider moving it into a helper such as `_relocate_for(e, w, V, nrep, held, load, slots_per_gpu)` that updates `held` and `load` in place, so the main loop stays a few lines long.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
Thanks for the fix. The failure mode is described accurately, the pigeonhole argument guarantees a one-hop relocation always exists, and the non-fallback path stays bit-identical to main because held is still flattened in sorted order. The deterministic reproducer pins the new branch well. Two optional notes: the randomized test only reaches the fallback for one parametrization, and the relocation block would read better as a helper. LGTM once CI runs green.
```
