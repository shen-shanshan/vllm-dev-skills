---
pr: 74254
repo: vllm-project/vllm
head_sha: 75c5a6def30df14ec4203dea52e62fbc6504f737
verdict: needs-work
reviewed_at: 2026-12-15T02:35:02Z
skill: vllm-rocm-pr-review
---

# PR #74254: [Perf][EPLB] Add an lpt-2d policy: decode/prefill two-objective placement with incremental moves

> **Author**: @shen-shanshan | **State**: OPEN | **Date**: 2026-12-14
> **Branch**: `eplb-lpt-incremental` → `main` | **Labels**: documentation, mrv2
> **Changes**: +571 -51 lines across 11 files（单个提交 `75c5a6def3`，merge-base `7917ef88ad`） | **ROCm 相关性**: 部分相关（EPLB 是 CUDA/ROCm 共享代码；PR 改了 ROCm 专属的 summed-load 门控逻辑，全部端到端数据来自 8 × MI355X 上的 DeepSeek-V4.1-Flash DEP8）
> 本报告分两部分：§1–6 为 PR 详细总结，§7–8 为 ROCm review 意见。

---

## 1. 总结 (Summary)

新增 EPLB 策略 `policy="lpt_2d"`。它把每层的 expert 负载拆成两部分：decode step 的负载，以及带 prefill token 的 step 的负载，作为两个目标分别归一化，GPU 的代价取两者中较大的一个。代价不均衡度（max / mean）超过 1.3 的层从头规划：先按峰值份额分配副本，再做向量 LPT，然后把新的 GPU 块与旧块做匹配，以减少换 rank 的副本。其余层用贪心的 swap / retarget 每层最多移动 8 个副本。只有全模型 summed-load 不均衡度至少下降 1% 时，新 placement 才会被采用。

为了给策略提供 prefill 负载，`EplbState` 为负载窗口的每个 slot 记录本 rank 该 step 是否调度了 prefill。runner 通过 `prepare_forward(..., has_prefill)` 传入这个标志。同步和异步 rearrangement 都会把 prefill 部分单独 all-reduce，并以 `PhasedEplbStats` 交给策略。此外，同步路径在新旧 map 完全相同时跳过权重搬运；对 `gates_itself` 的策略，ROCm 的 5% 门控不再叠加。作者在 AgentX c512 上测得：动态 `lpt_2d` 与静态 S49 placement 持平（吞吐 −0.8% sync / −0.3% async，p90 interactivity +0.4%，每组各跑一次）。

## 2. 背景与动机 (Background & Motivation)

- **目标**：动态 EPLB 要追上离线拟合的静态 placement（S49，#72383），同时 placement 要在线学习。作者认为 `default` 策略达不到这个目标，原因有两个：
  1. **decode 与 prefill step 的路由分布不同**：在 AgentX c512 的路由 trace（47,343 step × 40 层 × 384 expert）上，两类 step 的 per-layer 负载分布 TVD 为 0.57（第 0–19 层）和 0.49（第 20–39 层）。每类 step 都要等最忙的 rank；按负载总和均衡（`default` 看到的就是总和）可能让其中一类仍然不均衡。在 ROCm 上，两类 step 还走不同的 MoE kernel：decode 用 fused EP8，大 prefill 用 MegaMoE。
  2. **每次 rearrangement 都要重排全部 expert**：从头规划时，即使负载几乎没变，大部分副本也会换 rank，相当于一次完整迁移。
- **相关 PR**：
  - #70555 的 `incremental` 策略从当前 placement 出发，做有界的 retarget 和 swap，但只考虑单一负载。
  - #73582（Cov-EPLB）用协方差代价做 swap，不支持冗余 expert。
  - 本 PR 的增量部分思路与 #70555 相同，但代价是两目标的。作者表示，如果 #70555 接受 `PhasedEplbStats`，可以共享实现。
- **作者给出的结果**（数字都来自 PR 描述中的日志和表格，本 review 未复测）：
  - GSM8K strict-match：sync 0.9295，async 0.9356，无 EPLB 为 0.9189（±0.007）。async 那一行跑的是“docstring 清理之前的工作树”，不是严格的 head。
  - 启动后的第一次重规划改动 12,066 个 slot，耗时 1.18 s；之后每次约 315 个 slot，耗时 0.09 s（同步，含规划）。
  - AgentX c512 3600 s 用的代码是 `7917ef88ad` + 本 PR + #74259。sync 臂有 148 次决策，其中 32 次改了 placement，116 次维持原状；stall 合计 11.17 s，占运行时间 0.3%。async 臂跑了 137 个后台周期，每个约 2 s。
  - `VLLM_GPU_SYNC_CHECK=error` 下没有报告 GPU/CPU 同步。

## 3. 代码修改分析 (Code Change Analysis)

### 3.1 修改的模块

| 模块 | 文件 | 改动 |
|------|------|------|
| 新策略 | `vllm/distributed/eplb/policy/lpt_2d.py`（新增 260 行） | `Lpt2dEplbPolicy`：从头规划（`_plan_layer` + `_match_gpus`）、增量改进（`_improve_layer` = `_best_swap` / `_best_retarget`）、全局 1% 门控（`_summed_imbalance`） |
| 策略接口 | `policy/abstract.py`、`policy/__init__.py`、`config/parallel.py` | `PhasedEplbStats(EplbStats)` 新增 `prefill_expert_load_window`；`AbstractEplbPolicy.needs_prefill_load` / `gates_itself` 两个类属性（默认 `False`）；`EPLBPolicyOption` 增加 `"lpt_2d"` |
| EPLB 状态 | `vllm/distributed/eplb/eplb_state.py` | 窗口大小移到 `__init__`；新增 `step_has_prefill` / `expert_load_window_has_prefill`；`rearrange()` 对 phased 策略额外 all-reduce prefill 窗口；同步路径在 map 相同时跳过；`gates_itself` 时绕过 ROCm 门控；日志增加改动的 slot 数 |
| 异步 worker | `vllm/distributed/eplb/async_worker.py` | prefill 窗口与总窗口一起移到 CPU |
| Runner | `v1/worker/gpu/eplb_utils.py`、`model_runner.py` | `prepare_forward` 增加 `has_prefill` 参数，调用 `set_step_kind` |
| 文档 | `docs/serving/expert_parallel_deployment.md` | 策略表加入 `lpt_2d`，新增 “Decode and prefill aware incremental policy” 一节 |
| 测试 | `tests/distributed/test_eplb_algo.py`、`test_eplb_utils.py` | 4 个 lpt_2d 算法测试；prefill 负载单独传给策略的测试；`gates_itself` 绕过 ROCm 门控的测试 |

### 3.2 架构 / 流程图

数据流：step 类型如何进入策略。

```mermaid
flowchart TD
    A["model_runner.execute_model<br/>input_batch.has_prefill（本 rank）"] --> B["EPLBController.prepare_forward<br/>state.set_step_kind(has_prefill)"]
    B --> C["forward：router 把负载写入 expert_load_pass"]
    C --> D["EplbState.step()<br/>window[slot] ← load_pass<br/>has_prefill[slot] ← step_has_prefill"]
    D --> E{"到达 step_interval？"}
    E -- 否 --> A
    E -- 是 --> F["rearrange()<br/>total = Σ window<br/>prefill = Σ window × has_prefill"]
    F --> G["all-reduce total；phased 时再 all-reduce prefill"]
    G --> H{"同步还是异步？"}
    H -- 同步 --> I["policy.rebalance_experts(PhasedEplbStats, old_map)"]
    I --> J{"new == old？"}
    J -- 是 --> K["跳过搬运（只打日志）"]
    J -- 否 --> L{"gates_itself 或非 ROCm？"}
    L -- 是 --> M["rearrange_expert_weights_inplace"]
    L -- 否 --> N["ROCm 5% per-layer 门控"] --> M
    H -- 异步 --> O["snapshot PhasedEplbStats → async worker<br/>policy process 规划"]
    O --> P["逐层 transfer_layer（无论 new 是否等于 old）"]
```

`Lpt2dEplbPolicy.rebalance_experts` 的逐层决策：

```mermaid
flowchart TD
    S["每层：decode = total − prefill<br/>两目标各自归一化 → V[K,E]"] --> T{"有旧 placement？"}
    T -- 否 --> U["_plan_layer：按峰值份额分副本 → 向量 LPT"]
    T -- 是 --> V{"两目标代价 max/mean > 1.3？"}
    V -- 是 --> W["_plan_layer → _match_gpus（与旧 GPU 块做最大重叠匹配）"]
    V -- 否 --> X["_improve_layer：贪心 swap / retarget，最多移动 8 个副本<br/>目标 = Σ_gpu max_k(load)^8"]
    U --> Y["拼成 new_map"]
    W --> Y
    X --> Y
    Y --> Z["preserve_intragpu_slots"]
    Z --> G1{"summed-load 不均衡度（单目标，全层求和）<br/>下降 ≥ 1%？"}
    G1 -- 是 --> R1["返回 new_map"]
    G1 -- 否 --> R2["整体返回 old_map"]
```

### 3.3 关键实现细节

- **两目标代价**：`V` 的形状是 `[K, E]`，K ≤ 2，对应 decode 和 prefill，每一行归一化后和为 1；某一行全为 0 时丢弃该目标。GPU 的代价是 `max_k load[g, k]`。
- **从头规划**（`_plan_layer`）：
  - 冗余 slot 依次分给 `peak / nrep` 最大的 expert，每个 expert 的副本数不超过 `num_gpus`。
  - 按 per-replica 峰值份额降序做 LPT。每个副本放到 `(max(load+w), sum(load+w))` 最小、且没有同一 expert 的 GPU 上。
  - `_match_gpus` 用贪心最大重叠匹配给 GPU 块换位，不改变均衡度。
- **增量改进**（`_improve_layer`）：
  - 每轮比较两种操作：`_best_swap`（最忙 GPU 上的一个副本与其他 GPU 上的一个副本交换，计 2 次移动）和 `_best_retarget`（把一个冗余副本改成 16 个最热 expert 之一的副本，计 1 次移动）。swap 的收益除以 2 后再比较。
  - 两种操作都用 `Σ max_k(load)^8` 这个 smooth max 作为目标。收益小于 `1e-4 × total` 或预算（8）用完时停止。
- **全局门控**：`_summed_imbalance(total, ·)` = Σ_layers max_gpu / Σ_layers mean_gpu，只用总负载。相对下降小于 1% 时，所有层一起回退到旧 map。
- **`gates_itself = True`**：同步路径不再叠加 ROCm 的 per-layer 5% 门控。
- **同步路径的“不变即跳过”**：`skip_rearrange = not is_profile and torch.equal(new, old)`，对所有平台、所有策略生效。这是对 CUDA default 策略的行为变化，但结果等价。
- **step 类型是 per-rank 的**：直接用本 rank 的 `input_batch.has_prefill`，不新增 DP all-reduce。作者的理由是 prefill 目标本来就由 prefill token 主导。
- **其他**：
  - 层级拓扑（`num_groups` / `num_nodes`）被忽略，所有 GPU 视为同一个池。
  - 不满足 `E ≤ replicas ≤ G·E` 或 replicas 不能被 G 整除时抛 `ValueError`。
  - 旧 map 含 −1（elastic EP）或 shape 不符时按“没有旧 placement”从头规划。

## 4. 涉及的技术原理 (Technical Principles)

- **EPLB（Expert Parallel Load Balancing）**：每个 EP rank 持有若干 physical expert slot。热门 logical expert 可以有多个副本，token 在副本间平均分摊。每隔 `step_interval` 个 step，用最近 `window_size` 个 step 的负载重新规划 physical→logical map，再在 rank 之间 P2P 搬运 expert 权重。同步模式下搬运会阻塞 forward；异步模式下由后台线程逐层搬到 buffer，主线程每个 step 提交一层。
- **LPT（Longest Processing Time first）**：经典的多机调度贪心算法，把任务按大小降序，依次放到当前负载最小的机器上。本 PR 的“向量 LPT”让每个任务带一个 K 维负载向量，机器代价取各维最大值，属于多目标 bin-packing 的启发式。
- **为什么按 step 类型分开均衡**：MoE all-to-all 每一步都要等最慢的 rank。若 decode step 的热点在 GPU0、prefill step 的热点在 GPU1，两者相加后可能“看起来”均衡，但两类 step 各自都被热点 GPU 拖慢。分开两个目标、取 max，就是为了均衡每一类 step 自己的瓶颈。
- **增量迁移**：从头规划的 placement 和当前 placement 的 GPU 块编号通常不相关，即使负载分布几乎相同，也会触发大量换 rank。增量策略只做局部交换，迁移量有界，因此可以配合较短的 `step_interval`。
- **ROCm 的 summed-load 门控**：main 上 ROCm 同步路径在新 placement 的 per-layer 不均衡度下降不足 5% 时跳过 rearrangement（避免 MegaMoE 下无谓的迁移 stall）。本 PR 让自带门控的策略绕过它。

## 5. 评论区讨论亮点 (Discussion Highlights)

- 目前没有人工 review。claude[bot] 因为 PR 来自 fork 没有自动 review；mergify 只贴了文档预览链接。
- PR 描述的 Details 部分已经预先回答了两个设计问题：
  - step 类型为什么按 rank 而不是 DP 统一决定：runner 本来就知道自己 batch 的 `has_prefill`，不需要新的 all-reduce。
  - 规划耗时：主机上 numpy 实现，增量 0.05 s，从头规划 0.26 s。

## 6. 风险与潜在问题 (Risk Analysis)

| 风险 | 严重程度 | 说明 |
|------|---------|------|
| 门控指标与优化目标不一致 | Medium | 见 §7「全局 1% 门控用的是单目标总负载」 |
| 异步路径对“不变”的 placement 仍走完整迁移周期 | Low | 见 §7 对应条目；作者的 async 数据已包含这部分开销 |
| 对 default 策略的行为变化 | Low | 同步路径新增 map 相同即跳过，对所有平台生效；结果等价，只省去一次无操作的搬运 |
| 测试覆盖 | Low | 算法和同步路径有单测；异步路径中 `PhasedEplbStats` 的序列化和 `.cpu()` 没有单测，只有端到端 GSM8K 覆盖 |
| CI | Low | 只跑了 pre-commit / DCO / docs，Buildkite 没有运行（PR 还没有 `ready` 标签）；作者在本地跑了 132 个 EPLB 单测 |
| 可维护性 | Low | 新增 `needs_prefill_load` / `gates_itself` 两个策略开关，接口扩展清楚；`lpt_2d.py` 里多个 numpy 内部函数缺类型注解，可读性一般 |

---

## 7. Review 意见 (Findings)

| 意见类型 | 🔴 | ⚠️ | 📝 |
|---------|----|----|----|
| 设计 | 0 | 1 | 1 |
| 性能 | 0 | 0 | 1 |
| 正确性 | 0 | 0 | 1 |
| 测试 | 0 | 0 | 1 |
| 注释/文档 | 0 | 0 | 1 |
| **合计** | **0** | **1** | **5** |

**⚠️【设计】全局 1% 门控用的是单目标总负载，与策略优化的两目标代价不一致** `[已验证]`
- **问题**：
  - `lpt_2d.py:256-259` 用 `_summed_imbalance(total, …)` 决定是否采用新 map，比较的是总负载（decode + prefill）的 Σmax / Σmean。
  - 但触发从头规划的条件（`cost.max() / cost.mean() > 1.3`）和增量 swap / retarget 的目标，都是两目标 `max_k` 代价。
  - 这个门控还是全有或全无的：任何一次拒绝都会让所有层回到旧 map。
- **影响**：
  - 本策略要解决的正是这种情形：decode 热点和 prefill 热点落在不同 GPU 上，总负载在各 GPU 间相互抵消。
  - 这时该层的两目标代价超过 1.3，会被从头规划，新 placement 能把两类 step 各自均衡。但总负载的不均衡度在规划前已经接近 1，规划后无法再下降 1%，门控就会拒绝，并连带丢弃同一次中其他层的增量改进。
  - 被拒绝后，这一层在之后每次 rearrangement 都会再次被从头规划、再次被拒绝。
  - 另外，40 层求和会稀释单层的改进。若各层负载相近，一层从 1.5 降到 1.05，总量约下降 1.1%，正好在 1% 门槛附近。
  - AgentX 结果说明在这个 trace 上没有出问题，但门控的取舍会决定 PR 的核心论点（按 decode / prefill 分开均衡）能不能落地。
- **行动**：建议作者把门控改成与规划相同的两目标代价，例如 Σ_layers max_gpu max_k load / Σ_layers mean。也可以改为逐层决定是否采用，只回退没有收益的层。如果有意保留单目标门控，请在代码注释或 PR 描述里说明原因（比如更贴近实际 step 时间），并补一个“两类热点相互抵消”的单测，固定期望行为。

**📝【性能】异步路径不跳过“不变”的 placement** `[已验证]`
- **问题**：`lpt_2d` 经常返回原 map（sync 臂 148 次决策中有 116 次维持原状），但“map 相同即跳过”只加在同步路径（`eplb_state.py:1204`）。
  - 异步路径的 `_transfer_cycle` 不比较新旧 map，仍然对 40 层逐层执行一遍：CPU flag all-reduce、`transfer_layer`、主线程 `_move_to_workspace`。
  - 文档推荐的示例没有设置 `use_async`，默认就是 `true`。
- **影响**：每个间隔都会有一轮不搬任何 expert 的后台周期。作者的 async 数据（137 个周期，每个约 2 s）已经包含这部分开销，吞吐也与 S49 持平，所以只是额外开销，不影响正确性。PR 描述 Modifications 一节写的 “An unchanged placement skips the weight rearrangement” 容易被理解为对两条路径都成立。
- **行动**：建议作者在异步周期开始前判断新旧 map 是否相等，相等就直接跳过（各 rank 的 map 一致，判断结果也一致）。或者在描述里注明这只针对同步路径，异步路径由 #73531 的逐层跳过覆盖。

**📝【正确性】`_plan_layer` 找不到合法 GPU 时会把副本静默放到最后一个 GPU** `[推测]`
- **问题**：`lpt_2d.py:49-57` 中，如果所有还有空位的 GPU 都已经持有该 expert，`best` 会保持 −1，`held[-1].append(e)` 会把副本塞进最后一个 GPU。
- **影响**：最后一个 GPU 会超出 `slots_per_gpu`，拼接后的 row 的 GPU 块边界会整体错位，同一 GPU 上可能出现重复 expert。下游不会报错，只会悄悄产生错误的 placement。我没能构造出能触发的输入：空 GPU 总是优先被选中，同一 expert 的副本又是连续放置的。所以可达性未确认。
- **行动**：建议作者在 `held[best].append(e)` 前加 `assert best >= 0`，或显式抛错，把这个不变量写进代码。

**📝【设计】忽略节点 / 分组层级，文档没说明** `[已验证]`
- **问题**：模块 docstring 写了 “All GPUs form one pool (no group / node hierarchy)”，`num_groups` / `num_nodes` 都没有使用。但用户文档新增的一节和 `EPLBConfig.policy` 的 docstring 都没提到这一点。
- **影响**：多节点 EP 时，`lpt_2d` 不会像 `default` 那样优先把副本留在节点内，跨节点 all-to-all 的流量可能变多。DSv4.1 DEP8 是单节点，不受影响。
- **行动**：建议作者在文档中注明这个策略按单一 GPU 池规划，目前只在单节点 EP 上验证过。

**📝【测试】异步路径的 `PhasedEplbStats` 没有单测，async GSM8K 不是严格的 head** `[已验证]`
- **问题**：新单测都走同步的 `rearrange()`。异步路径没有单测覆盖，具体是两处：
  - `async_worker.run_rebalance_experts` 对 prefill 窗口的 `.cpu()`；
  - `PhasedEplbStats` 经 cloudpickle 送进 policy process 的过程（`slots=True` 子类的序列化）。
  
  async GSM8K 那一行跑的是“`75c5a6def3` 在 docstring 清理之前的工作树”。
- **影响**：风险较低。async 端到端在 AgentX 和 GSM8K 上都跑过，docstring 清理也不改逻辑。但以后改 `EplbStats` 时，缺少针对异步路径的回归保护。
- **行动**：建议作者在 `test_eplb_algo.py` 已有的 `EplbPolicyProcess` 测试中，加一个用 `Lpt2dEplbPolicy` + `PhasedEplbStats` 的用例。

**📝【注释/文档】跳过或维持原 placement 时仍打印 “Rearranged experts … (0 slots changed)”** `[已验证]`
- **问题**：`eplb_state.py:1266` 不论是否真的搬运都打印 “Rearranged experts”。被跳过时 `changed` 固定为 0，日志无法区分“策略决定维持原状”和“搬运了但恰好没改”。另外，ROCm 门控跳过时还会多打一条 “Skip rearrange”。
- **影响**：只影响日志可读性。作者统计 148 次决策时，需要自己根据 0 slot 推断哪些是维持原状。
- **行动**：建议在 `skip_rearrange` 时打印 “Kept the placement (…)” 之类的独立消息。

## 8. 结论 (Verdict)

⚠️ **NEEDS WORK**。实现完整：同步和异步的数据通路都打通了，新策略在 MI355X DEP8 上 GSM8K 不降，AgentX 与静态 S49 持平。需要改的是全局门控：它用单目标总负载来接受或拒绝一个按两目标规划的 placement，恰好会在本 PR 的动机场景（decode / prefill 热点相互抵消）里否决从头规划。建议改成两目标或逐层门控，或者给出保留单目标门控的理由并补测试。

## 9. 英文 Review 评论 (Copy-Paste English Comments)

**C1** `vllm/distributed/eplb/policy/lpt_2d.py:256-259` — ⚠️ comment

```text
The acceptance gate compares the summed-load imbalance, but the planner (both the 1.3 re-plan trigger and the swap/retarget objective) optimizes the two-objective max(decode, prefill) cost. In the case this policy is built for, a layer whose decode hot spots and prefill hot spots sit on different GPUs so that the summed load already looks balanced, the from-scratch re-plan balances both step kinds but cannot lower the summed imbalance by 1%, so the whole new map (including other layers' incremental gains) is discarded, and the same layer is re-planned and rejected again at every later rearrangement. The 40-layer sum also dilutes a single-layer gain to about the 1% threshold. Could you gate on the same two-objective cost (or accept per layer), or explain why the summed load is the right acceptance metric and add a unit test for the cancelling-hot-spot case?
```

**C2** `vllm/distributed/eplb/eplb_state.py:1204-1206` — ⚠️ comment

```text
The unchanged-placement skip only exists in the synchronous path. With use_async (the default, and what the docs example uses), lpt_2d returns the old map most of the time, yet _transfer_cycle still walks all MoE layers with a CPU flag all-reduce, an empty transfer_layer and a commit per layer. Could you short-circuit the async cycle when the new map equals the old one (all ranks hold identical maps, so they agree), or say in the description that the skip is synchronous-only and the async side relies on #73531?
```

**C3** `vllm/distributed/eplb/policy/lpt_2d.py:49-57` — ⚠️ comment

```text
If every GPU with a free slot already holds expert e, best stays -1 and the replica is silently appended to the last GPU, which overflows its slot count and shifts every following GPU block in the returned row. I could not construct an input that reaches this, but nothing enforces it either. Consider asserting best >= 0 (or raising) so a broken invariant fails loudly instead of producing a misaligned placement.
```

**C4** `docs/serving/expert_parallel_deployment.md:331` — ⚠️ comment

```text
lpt_2d ignores num_nodes and num_groups and plans all GPUs as one pool (the module docstring says so), but the user-facing docs do not. Please mention that it is flat and has been validated on single-node EP only, since on multi-node EP it will not keep replicas node-local the way the default policy does.
```

## 10. 英文总结评论 (Overall Review Summary)

```text
The two-objective plumbing is clean: the per-step prefill flag reaches the policy through both synchronous and async rearrangements, and lpt_2d keeps GSM8K and matches the static S49 placement on AgentX c512. The main ask is the acceptance gate in lpt_2d: it compares summed-load imbalance, while the planner optimizes the decode/prefill max cost, so it can reject exactly the re-plans this policy exists for. Please gate on the same cost or per layer, or justify the summed metric with a test. Smaller asks: skip unchanged placements in the async cycle and document the flat-pool limitation. Changes needed before merge.
```
