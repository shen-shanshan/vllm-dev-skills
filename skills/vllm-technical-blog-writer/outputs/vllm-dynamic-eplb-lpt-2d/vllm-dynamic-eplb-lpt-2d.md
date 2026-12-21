# vLLM MoE 推理｜基于 LPT-2D 策略的动态 EPLB

## 一、引言

在 MoE 模型的专家并行（Expert Parallelism，EP）部署中，每张卡只负责一部分专家，而 Router 选中哪些专家是由请求内容决定的。总有一些专家比别的专家更“热”，热点专家所在的卡就成了这一层的瓶颈。EPLB（Expert Parallel Load Balancing，专家并行负载均衡）就是为了解决这个问题：它统计每个专家的负载，给热点专家加冗余副本，再重新安排每张卡上放哪些专家。

vLLM 早就支持动态 EPLB，但我们在 8 张 AMD Instinct MI355X 上用 DEP8 部署 DeepSeek-V4.1-Flash、跑 InferenceX AgentX 负载时发现，前后几次尝试的收益都不理想，有的甚至比不开还差。问题出在哪里？是规划放置的算法（策略），是决定要不要迁移的门限，还是迁移本身的开销？

本文将分享这一轮优化的完整过程：先用按步采集的真实路由数据和离线仿真器找到问题的根源，再介绍由此设计、已合入 vLLM 的 `lpt_2d` 策略（[#74254](https://github.com/vllm-project/vllm/pull/74254)）——一种同时均衡 Decode 步和 Prefill 步、只做小步增量迁移的放置策略，接着介绍每一步都要付出的 EPLB 放置 Kernel 开销是怎么降下来的，最后给出用法、端到端结果和经验教训。本文分析的代码基于 vLLM Main [`979bef9d71`](https://github.com/vllm-project/vllm/tree/979bef9d71)。

## 二、背景：MoE、EP 与 EPLB

### 2.1 专家并行和负载不均

DeepSeek-V4.1-Flash 每个 MoE 层有 384 个路由专家，每个 Token 由 Router 选出 6 个（Top-6）。在 DEP8 部署下，专家被分到 8 张卡上，Token 经过 All-to-All 发到专家所在的卡上计算。由于每一层都要等最慢的那张卡算完，**决定这一层耗时的是最忙卡的负载，而不是平均负载**。后文用“最忙卡 / 平均”（不均衡度）来衡量一个放置的好坏，1.0 表示完全均衡。

![图：EPLB 的作用。左边默认放置下 GPU2 的负载是平均的 1.67 倍，右边加了 8 个冗余副本并重新装箱后降到 1.07](./images/eplb-basics.svg)

EPLB 在 Router 和专家计算之间加了一层映射：Router 仍然选“逻辑专家”，EPLB 再把它映射到这个专家的某个“物理副本”（槽位）上。开启 8 个冗余副本（R=8）后，每层共 392 个槽位，每卡 49 个。热点专家可以有多个副本，路由到它的 Token 由这些副本分摊。

### 2.2 vLLM 中的动态 EPLB

放置有两种用法。静态放置是离线用一段流量拟合出一张放置表，启动时加载、运行中不变（vLLM 在 [#72383](https://github.com/vllm-project/vllm/pull/72383) 中为 DeepSeek-V4.1-Flash 提供了这种用法）；动态放置则在运行中不断根据最近的负载重新规划。本文讨论的是后者，下图是它在 vLLM 中的流程：

![图：vLLM 动态 EPLB 的流程，红色标识符是 lpt_2d 新增的部分](./images/eplb-loop.svg)

具体地：

- 每一步 Forward 时，MoE 层顺带给每个物理槽位计数，写入长度为 `window_size`（W）的环形缓冲 `expert_load_window`；
- 每隔 `step_interval`（I）步，`rearrange()` 汇总窗口内的负载，调用策略的 `rebalance_experts(stats, old_map)` 算出新放置；
- ROCm 的同步路径上还有一个平台门限：新放置的改善不足 5% 就不迁移（[#70343](https://github.com/vllm-project/vllm/pull/70343)）；
- 迁移分同步和异步两种：同步会阻塞推理、一次搬完所有层；异步（默认）在 CPU 子进程中规划，后台逐层搬运权重。

vLLM 自带的 `"default"` 策略改编自 [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB)：只用一份总负载，先把冗余槽位依次分给“负载 / 副本数”最大的专家，再把副本按负载从大到小装进当前最轻的卡。

### 2.3 实验场景

本文所有数据都来自同一个场景：DeepSeek-V4.1-Flash，DEP8，8 × MI355X，AITER MegaMoE + amd-kernels 的 Fused EP8 Kernel，DSpark 投机解码；负载是 [InferenceX](https://inferencex.semianalysis.com/) 的 AgentX（Agentic 编程类多轮对话），并发 512，按 InferenceX #5323 的 c512 Recipe 配置。下文的“Decode 步”指这一步只有 Decode Token，“带 Prefill 的步”指这一步调度了 Prefill Token。

## 三、问题：默认动态 EPLB 为什么收益有限

在这一轮工作之前，我们已经在这个场景上做过几次动态 EPLB 的尝试，结果都不理想。下表列出了每次的现象，以及事后用数据找到的原因：

| 尝试 | 端到端现象 | 事后找到的原因 |
|---|---|---|
| `default` 策略 + 按层门限（#70343） | 有小幅收益，但远低于仿真估计 | 只看总负载，Decode 步并没有被均衡 |
| 从头规划的 LPT-2D + 只看总负载的门限 | 和静态放置持平或更差，几乎不迁移 | 门限的口径和策略不匹配 |
| 在线 EPLB：只用 Prefill 负载规划 + 分块迁移（[#71043](https://github.com/vllm-project/vllm/pull/71043)） | 吞吐和 P90 交互都比静态放置差 | AgentX 以 Decode 为主，而两类步的热点专家完全不同 |
| LPT-2D + 每层门限 | 44 次重排，每次 40 层全部迁移，P90 下降 | Runner 从未把 `has_prefill` 传给 EPLB，“双目标”实际是单目标；每次从头规划 + 每层门限导致频繁整层重排 |

这几次尝试有一个共同点：都是先有一个直觉上合理的方案，直接上 GPU 跑端到端，结果不好再猜原因。一次 AgentX 要一个多小时，单次结果又有约 1% 的波动，靠这种方式很难分辨“策略不对”“门限不对”还是“数据没接上”。因此，这一轮我们换了一种做法：先把数据采下来，搞清楚负载长什么样，再用仿真器比较方案。

## 四、分析方法

整个流程如下图所示，核心原则是：**先确认数据和仿真可信，再相信仿真的结论；实现之后再回到仿真器和 GPU 各验证一遍。**

![图：这一轮的分析流程](./images/analysis-pipeline.svg)

### 4.1 采集按步路由，用两个计数器互验

我们用默认放置、不开 EPLB 跑了一次 1200 s 的 AgentX（仿真只需要负载分布，不需要准确的端到端数字），同时打开两个独立的计数器：

- 自己写的 Trace 插件：按步记录每层每个逻辑专家的路由次数，得到 `[47,343 步, 40 层, 384 专家]` 的数据集；
- vLLM 内置的累计计数：按 Decode / Prefill 分开累计，还包含 DSpark Draft 的 3 层。

开始分析之前，先用两者互相校验：路由总数之比 Decode 为 1.0086、Prefill 为 1.0064（插件开始记录得稍早），各层分布的余弦相似度最差也有 0.988。之所以这么做，是因为之前出现过“以为插件漏记、其实是负载本来就小”的误判。另外，计数记录的是逻辑专家 ID，与当前放置无关，所以一份数据就能用来评估任意放置。

### 4.2 离线仿真器

仿真器按 vLLM 同步 EPLB 的节奏回放每一步：每 I 步用最近 W 步的负载规划一次，门限决定迁不迁，最后只统计 AgentX 正式测量阶段。评分是“每步每层最忙卡的路由数之和”，同时记录每次迁移跨卡搬动的副本数。

它的局限也很明确：代价模型没有区分 Fused EP8 和 MegaMoE 两条 Kernel 路径，迁移停顿和显存也没有计入。按以往经验，GPU 上的实测收益通常只有仿真的几分之一，所以仿真只用来比较方向，不用来预测端到端数字。

### 4.3 先复现 GPU 上的现象

在相信仿真的任何结论之前，我们先让它复现之前 GPU 上观察到的异常：用和那次相同的每层门限，仿真里 16 次判断迁移了 15 次，和 GPU 上“几乎每次都整层迁移”一致。之后实现完成时，我们又把 vLLM 中真正的 `lpt_2d` 代码直接接进仿真器回放，确认实现和仿真算法的结果一致，并顺便量出规划耗时。

## 五、数据发现

### 5.1 Decode 步和带 Prefill 的步，热点专家不同

这是整个分析中最关键的发现：

![图：同一层里，两类步最热的专家几乎不重合；40 层的分布差异都在 0.44～0.65 之间](./images/decode-vs-prefill.svg)

以第 5 层为例，Decode 步最热的专家 E40 占 6.8%，在带 Prefill 的步里只占 1.1%；而 Prefill 最热的 E42、E176、E69 在 Decode 步里都不突出。由于 Decode 步和带 Prefill 的步是分开的 Forward、各自等自己最忙的卡，**只均衡两者的总和，不代表每一类步都均衡**。这也解释了第三节中前两次失败：`default` 只看总负载，#71043 只看 Prefill 负载，而 AgentX 正式测量阶段有 45,892 步是 Decode，带 Prefill 的只有 1,451 步。

### 5.2 Warm-up 学不到 Decode 负载

AgentX 的 Warm-up 阶段只做 Prefill（用来预热 Prefix Cache），562 步里只有 1 步 Decode。如果用 Warm-up 的负载拟合放置，Decode 步的不均衡度是 1.530，几乎和默认顺序（1.669）一样差：

![图：用不同时段的数据拟合放置后，Decode 步的不均衡度](./images/cold-start.svg)

好消息是，正式测量开始后只要 1～2 分钟的数据就够了，拟合效果已经接近离线拟合的静态放置。这意味着动态 EPLB 必须能在 Decode 负载出现后尽快做一次大幅度的重排。

### 5.3 负载很稳定，噪声底约 5%

相邻两个 2 分钟窗口之间，专家分布的总变差距离只有 0.014～0.037，负载几乎不漂移。另一方面，即使是用同一时段数据拟合出来的“样本内最优”放置，Decode 步每步的不均衡度也有约 1.07，而按整个窗口累计只有 1.02：每步约 5% 的不均衡来自小 Batch 的采样噪声，任何放置都消除不了。因此，**放置没有必要频繁大改，门限也不能对每步的噪声过于敏感。**

### 5.4 策略比门限重要

有了上面的认识，再用仿真器比较各种策略。下图以离线拟合的静态放置为参照：

![图：离线仿真中各策略的 MoE 路由代价，相对离线拟合的静态放置](./images/sim-policy.svg)

几个结论：

- 换策略的影响最大：`default` 在 Decode 上比参照差 18.1%，只用 Prefill 负载规划差 39.1%，而 LPT-2D 只差 0.4%；
- 两个目标缺一不可：只看 Decode 的 LPT 在 Decode 上很好，但带 Prefill 的步差了 42.9%；
- 门限只在同一个策略内部起作用：LPT-2D 从头规划时换四种门限，Decode 的差别只在 0.4%～2.0% 之间，变化的主要是迁移次数（3～16 次）和搬动量。

所以，我们把精力放在策略上：同时均衡两类步，并且让放置能跟上负载、但不频繁大改。

## 六、LPT-2D 的设计

### 6.1 两个目标：Decode 和 Prefill 各自均衡

LPT（Longest Processing Time first）是经典的装箱启发式：把物品按大小降序排好，依次放进当前最轻的箱子。LPT-2D 把它推广到两个目标：每层的 Decode 负载和 Prefill 负载各自归一化到总和为 1，一张卡的“代价”取两者中较大的那个；冗余槽位分给“两个目标中的峰值 / 副本数”最大的专家，副本则依次放到“放进去之后代价最小”的卡上。

下面用一个能手算的小例子说明两者的差别：8 个专家、4 张卡、每卡 3 个槽位。图中两组放置都是直接调用 vLLM 的 `"default"` 和 `"lpt_2d"` 策略得到的：

![图：同一份负载下，default 和 lpt_2d 的放置结果](./images/two-objectives.svg)

`default` 只看总负载，于是每张卡的合计都在 49～52 之间，看上去非常均衡；但它把 Decode 热点 E0、E1 堆在了 GPU2 上，把 Prefill 热点 E7 和 E3、E4 放在了 GPU0 上，结果 Decode 步要等 GPU2（1.44 倍），Prefill 步要等 GPU0（1.52 倍）。`lpt_2d` 的合计同样均衡，但每张卡都混搭了 Decode 热点和 Prefill 热点，两类步的不均衡度分别降到 1.21 和 1.15。

### 6.2 冷启动：离均衡很远时从头规划

冷启动时放置是默认顺序，离均衡很远（5.2 节），这时需要一次大幅度的重排。`lpt_2d` 对每层先算当前放置的不均衡度（两个目标中较差那个的“最忙卡负载 × 卡数”），超过 `full_replan_imbalance`（1.3）就按 6.1 节从头规划这一层，再用 `_match_gpus()` 把新的 GPU 分组和旧的按重合最多的原则对应起来，少搬一些。

仿真也证明了这一步不可省：如果冷启动不做整体重排，只靠小步调整从默认顺序慢慢挪，收敛后 Decode 仍比参照差 3.0%（每层每次最多搬 4 个，I=3000）。

### 6.3 增量迁移：接近均衡后只做小步调整

问题在于，从头规划非常不稳定。负载稍有漂移，LPT 的结果就几乎整层不同。下图左边是第 5 层的真实数据：规划一次后，负载漂移到下一个窗口，`default` 和 LPT-2D 每次从头算都要跨卡搬动 300 多个副本（共 392 个）：

![图：三种做法在真实数据上的均衡效果和搬动量](./images/migration-volume.svg)

而负载本身很稳定（5.3 节），放置根本不需要每次重来。因此，对于不均衡度不超过 1.3 的层，`lpt_2d` 从当前放置出发做贪心的小步调整，每层每次最多搬 `max_moved_replicas_per_layer`（8）个副本。每一步在两种操作中选择让“各卡代价的 8 次方和”（一个平滑的最大值）下降最多的那个：

- 交换（Swap）：最忙卡上的一个副本和另一张卡上的一个副本互换，搬 2 个；
- 改副本（Retarget）：把一个冗余副本改成某个热点专家的新副本，搬 1 个。

结果是均衡度和每次从头规划一样好（第 5 层 1.004 / 1.005），搬动量却小了一到两个数量级。GPU 上的实测也印证了这一点：冷启动整体重排 12,066 个槽位用时 1.18 s，之后每次增量迁移 316 个槽位只要 0.09 s（其中规划约 0.05 s）。迁移量这么小，原先为了拆开大搬迁而设计的“分块迁移”也就不再需要了。

### 6.4 门限：策略自己判断

增量迁移每次的改善都很小，远小于 ROCm 平台 5% 的门限，如果套用平台门限会被全部拦掉。因此 `lpt_2d` 声明了 `gates_itself = True`，跳过平台门限，自己做判断：把 Decode 负载和 Prefill 负载当成两组层叠在一起，算“各层最忙卡负载之和 / 各层平均负载之和”，下降不到 `min_improvement`（1%）就返回旧放置。在增量策略下，门限的作用主要是控制迁移量，而不是保证均衡。

### 6.5 整体流程

把以上几部分合起来，每次 `rebalance_experts()` 的流程如下：

![图：lpt_2d 每次规划的流程](./images/lpt2d-flow.svg)

对应的核心代码只有几行（`vllm/distributed/eplb/policy/lpt_2d.py`）：

```python
cost = _gpu_loads(V, prev, num_gpus).max(1)        # 每卡代价：两个目标取大
if cost.max() * num_gpus > self.full_replan_imbalance:
    new = _plan_layer(V, num_slots, num_gpus)      # 离均衡很远：从头规划
    rows.append(_match_gpus(new, prev, num_gpus))
else:                                              # 接近均衡：最多搬 8 个副本
    rows.append(_improve_layer(V, prev, num_gpus, self.max_moved_replicas_per_layer))
...
phases = np.concatenate([decode, prefill])         # 门限：两类步分开、叠在一起算
before = _summed_imbalance(phases, np.vstack([old, old]), num_gpus)
after = _summed_imbalance(phases, np.vstack([new_map, new_map]), num_gpus)
if before <= 0 or (before - after) / before < self.min_improvement:
    new_map = old
```

要让策略拿到两份负载，框架侧也需要配合：负载窗口里为每一步记一个 `has_prefill` 标志，Runner 每步通过 `set_step_kind(has_prefill)` 告诉 EPLB 这一步的类型，同步和异步重排都把 Prefill 部分的负载单独汇总成 `PhasedEplbStats` 交给策略（只有声明了 `needs_prefill_load` 的策略才汇总）。在仿真器中回放这份实现，冷启动、R=8、W=I=1000 时 Decode 只比参照差 0.08%，带 Prefill 的步反而好 0.24%。

### 6.6 Review 和社区带来的三处修正

#74254 合入前后，Review 意见和社区 PR 指出了三个问题，它们都只在“两类步的热点落在不同卡上”或负载极度偏斜时才会出现：

![图：三处修正，每处都用一个 4 卡的小例子说明](./images/review-fixes.svg)

- 要不要从头规划：最初用“各卡代价的 `max / mean`”判断，但两个目标逐卡取大以后，均值落在 `1/G` 到 `2/G` 之间，两类步的热点越错开，均值越大、比值反而越小，会漏判；改成和固定的均衡值比，即 `cost.max() * num_gpus`；
- 门限：最初把 Decode 和 Prefill 相加后再算不均衡度，两边的峰值会互相抵消，使真正有用的新放置被丢掉；改成两阶段分开叠加。我们还在仿真器里比较了几种加权方式，各口径的均衡度差别都在 0.1% 以内，按 Token 加权的搬动量只有不设门限的 40%，于是采用了它；
- [#75078](https://github.com/vllm-project/vllm/pull/75078)：`_plan_layer()` 在负载偏斜时可能遇到“有空位的卡都已经有这个专家、没有它的卡又都满了”的死胡同，原代码的 `best = -1` 会让 `held[-1]` 把副本塞进最后一张卡，导致切分错位；修复后会先把一个满卡上的专家挪到有空位的卡，再放进腾出的槽位。

这三处在 AgentX 上都没有暴露出来（两类步的热点虽然不同，但没有错开到让判断出错的程度），但它们提醒我们：多目标的指标，要用“峰值落在不同卡上”的极端情况检验每一个判断。

## 七、EPLB 放置 Kernel 的开销

前面讨论的是“放置长什么样”，还有一部分开销与策略无关、每一步都要付：MoE 层在 Router 选出逻辑专家之后，要把它映射到物理副本，动态 EPLB 还要顺带用原子加统计每个槽位的负载。在 Decode Trace 中，这个 `_eplb_place_experts_kernel` 每个 MoE 层要 10 µs 以上，和 Router 本身的耗时相当；而 #74531 让 DSpark Draft 的 3 层也加入 EPLB 之后，每步要调用 43 次。

它的逻辑很简单，只有几次查表和一次原子加，为什么会这么慢？原因在于 Decode 时每个 Rank 只有 132～198 行，按 `BLOCK_M = 64` 只有 2～4 个 Program，算力几乎闲着，耗时完全由访存延迟决定；而 Kernel 对 Top-6 的 6 个路由逐个循环，每一轮都是“读 ID → 读副本数 → 读映射表 → 原子加”这条依赖链，6 条链首尾相接。我们分两步把它降了下来：

![图：放置 Kernel 的三种实现](./images/place-kernel.svg)

- [#75188](https://github.com/vllm-project/vllm/pull/75188)（已合入）：一次读出 `[BLOCK_M, TOPK]` 的 ID 块，6 个路由的访存和原子加同时发出，延迟约等于一条链。输出与原 Kernel 逐位一致；
- [amd-kernels#52](https://github.com/Inferact/amd-kernels/pull/52) + [#75197](https://github.com/vllm-project/vllm/pull/75197)（Review 中）：在 amd-kernels 的 Top-k Router Kernel 里直接完成放置。选完 Top-6 之后，第 k 个专家 ID 本来就在 Lane k 的寄存器里，直接查表、写物理槽位、做原子加，省掉一次 Launch 和 ID 的显存往返。Prefill 的大 Batch 等 Router 不覆盖的情况，仍然走 #75188 的 Kernel。

在单卡 MI355X 上用 CUDA Graph Replay、40 层真实 Router 测得的开销如下（统计负载开启，数值是相对只跑 Router 的增量）：

![图：EPLB 放置的开销](./images/place-cost.svg)

Decode 常见的 132 / 198 行下，每层从约 11.5 µs 降到约 3.5 µs，再降到约 1 µs；按每步 43 层计算，约 0.45 ms 降到约 0.05 ms。amd-kernels#52 在 Review 中又做了三处小优化（副本数随 Bias 预加载、32 位无符号取模代替 64 位、标量参数在入口加载），融合版本进一步降到 +0.75 / +1.06 µs，剩下的主要是统计负载的原子加本身：关掉统计时只多 0.3～0.4 µs。

端到端上，我们单独测了这三个 PR 合在一起的效果。配置为 InferenceX #5677 的 DEP8 c512（`lpt_2d` 异步，R=8，Draft R=8，W=I=1000），两组只差这三个 PR，各跑一次 3600 s 的 AgentX：

| 组 | 吞吐（tok/s/GPU） | P90 交互（tok/s/user） | P50 交互（tok/s/user） | ITL P50（ms） |
|---|---|---|---|---|
| 基线（Main `90cf2537c6`） | 372,231 | 147.31 | 168.32 | 5.94 |
| + #75188 + amd-kernels#52 + #75197 | 376,969（+1.3%） | 150.52（+2.2%） | 175.08（+4.0%） | 5.71（−3.9%） |

单次运行的波动约 1%，吞吐的 +1.3% 只比波动略大，P50 交互和 ITL 的变化更明确。这组实验的基线代码和 amd-kernels 版本都比第九节新，所以绝对值不能和第九节横向比较；用到的 amd-kernels 也是 #52 Review 修改之前的版本。

## 八、怎么用

`lpt_2d` 已经在 vLLM Main 中，用 `--eplb-config` 的 `policy` 选择即可。由于每次迁移只搬很少的副本，建议配合冗余专家和较短的 `step_interval` 使用：

```bash
vllm serve <moe-model> \
  --enable-eplb \
  --eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"window_size":1000,"step_interval":1000}'
```

如果 MoE Draft 模型也走 EPLB（如 DeepSeek-V4.1-Flash 的 DSpark Draft），可以再加上 `"draft_num_redundant_experts":8`。`use_async` 默认为 `true`，即异步规划和迁移；在我们的测试中同步和异步之间分辨不出差别。`full_replan_imbalance`、`max_moved_replicas_per_layer` 和 `min_improvement` 目前是策略类上的属性，取值来自 2.3 节场景下的仿真扫描，不是命令行参数。

## 九、端到端结果

我们在 2.3 节的场景下跑了 AgentX c512、3600 s 的端到端测试，每组一次：

![图：AgentX c512 端到端结果，以不开 EPLB（估算）为基线](./images/agentx-e2e.svg)

各组配置如下：

| 组 | 配置 | 吞吐（tok/s/GPU） | P90 交互（tok/s/user） |
|---|---|---|---|
| E | 不开 EPLB（估算） | 约 349,100 | 约 116.3 |
| F | `default`，R=8，异步，I=3000，带只用于测试的异步 5% 门限 | 354,550（+1.6%） | 127.07（+9.3%） |
| B | `lpt_2d`，同步，I=1000 | 355,766（+1.9%） | 128.29（+10.3%） |
| C | `lpt_2d`，异步，I=1000 | 357,459（+2.4%） | 128.30（+10.3%） |
| D | 同 C，并让 DSpark Draft 的 3 层也参与 EPLB（R=8） | 357,356（+2.4%） | 127.99（+10.1%） |

其中，E 组没有实测，是用此前同配置下“不开 EPLB / 静态放置”的实测比例推算的；F 组的异步 5% 门限只在本地测试分支上，相关 PR 已经关闭；D、F 组和其他组跑在同型号的不同节点上。第七节放置 Kernel 的优化没有包含在这组数据中。

从这组数据看，`lpt_2d` 相对不开 EPLB 的吞吐提升 1.9%～2.4%，P90 交互提升约 10%；同步和异步之间、加不加 Draft 层之间都分辨不出差别。F 组（`default`）只比 `lpt_2d` 低约 1%，在单次运行的波动和跨节点差异范围内。也就是说，**在这组单次实验里，两种策略的端到端吞吐分辨不出高下。** 这和仿真中两者的差距相去甚远，可能的原因有两个：F 组带了门限，48 个周期里只迁移了 5 次；仿真只统计 MoE 部分，而 MoE 只占一步的一部分。要下结论，还需要重复运行。

`lpt_2d` 和 `default` 的区别，主要体现在均衡程度和迁移行为上：

| 对比项 | `default` | `lpt_2d` | 来源 |
|---|---|---|---|
| Decode 步的 MoE 路由代价（相对离线拟合的静态放置） | +18.1%（带 5% 门限）/ +15.8%（不带门限） | +0.1% | 仿真 |
| 带 Prefill 的步的 MoE 路由代价 | +6.5% / +7.7% | −0.2% | 仿真 |
| 每次迁移搬多少 | 整层替换：F 组 5 次迁移每次都是 40/40 层 | 每层最多 8 个副本：B 组每次约 310 个槽位、0.09 s | GPU 日志 |
| 不靠平台门限时的迁移量 | 16 个周期迁移 16 次，共搬 214,992 个副本 | 自带 1% 门限，收敛后共搬 4,664 个副本 | 仿真 |

（仿真中 `default` 用 vLLM 的默认间隔 I=3000，`lpt_2d` 用推荐的 I=1000，W 都是 1000。）

可以看到，`default` 要么每次整层重排、搬动二十多万个副本，要么靠一个 5% 的门限压住迁移次数，代价是放弃一部分均衡；而 `lpt_2d` 在均衡上接近离线拟合的静态放置，每次迁移又只搬几百个副本，不需要额外的门限来兜底。B 组的同步日志也印证了这一点：148 次判断里只有 32 次改了放置，冷启动做了 2 次整体重排（第一次用的是 Warm-up 只有 Prefill 的负载，Decode 进来后又重排了一次），之后每次增量迁移约 310 个槽位、0.09 s，累计停顿 11.17 s，只占总时长的 0.3%。

## 十、经验与教训

分析方法方面：

- 先采当前配置的数据，不要复用旧数据：部署配置一变，专家分布就跟着变，基于旧数据的仿真结论要全部重做；
- 用两个独立的计数器互相校验，再开始分析；
- 先确认仿真能复现 GPU 上的已知现象，再相信它的结论；实现完成后，把真正的代码放回仿真器回放，确认和仿真算法一致；
- 要知道噪声底：每步约 5% 的不均衡来自采样噪声，单次 AgentX 的波动约 1%，比这更小的差别不要下结论；
- 端到端检查数据有没有接上：之前“双目标”一直是单目标，只因为 `has_prefill` 从来没传进 EPLB。

设计方面：

- 策略比门限重要：策略决定均衡能做到多好，门限只在同一个策略内部用 1%～2% 的均衡换迁移次数；
- 负载要按步的类型拆开：MoE 每一步都等最慢的卡，而 Decode 和 Prefill 的热点不同；
- 从头规划不稳定，负载稳定时只做增量迁移；但冷启动必须先整体重排一次；
- 冷启动要考虑 Benchmark 的阶段结构：AgentX 的 Warm-up 只有 Prefill，学到的负载是错的；
- 多目标的指标和门限，要用峰值落在不同卡上的极端情况逐一检验；涉及加权方式的选择，先用真实 Trace 把候选都仿真一遍再定。

## 十一、总结

本文以 DeepSeek-V4.1-Flash 在 8 × MI355X 上的 DEP8 部署为例，梳理了 vLLM 动态 EPLB 的一轮优化。通过按步采集的真实路由数据和离线仿真器，我们发现默认动态 EPLB 收益有限的根源在策略：Decode 步和带 Prefill 的步热点专家不同，只均衡总负载会让两类步各自失衡；而每次从头规划又会导致频繁的整层重排。`lpt_2d` 据此把两类步的负载作为两个目标，冷启动时整体重排一次，之后每层每次只搬少量副本，并由策略自己判断是否值得迁移。在离线仿真中，它的 MoE 路由代价接近离线拟合的静态放置，而默认策略在 Decode 步上要高 16%～18%；在 GPU 上，它每次迁移只搬约 310 个槽位、停顿 0.09 s，不需要额外的门限。在 AgentX c512 上，它相对不开 EPLB 带来约 2% 的吞吐和约 10% 的 P90 交互提升；和默认策略相比，单次运行还分辨不出端到端的差别。另外，我们把每一步都要执行的 EPLB 放置 Kernel 从每层约 11 µs 降到约 1 µs，在 AgentX c512 上带来吞吐 +1.3%、P90 交互 +2.2%。

本文没有展开迁移缓冲占用的显存、异步迁移跳过未变化层，以及按 Fused EP8 / MegaMoE 两条路径校准仿真代价模型等后续工作，感兴趣的读者可以从 `vllm/distributed/eplb/` 下的源码读起。

> 🤖 本文由我的 [`vllm-technical-blog-writer`](https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer) Skill 生成初稿，再由我微调完成。

## 十二、参考资料

- vLLM PR #74254（`lpt_2d` 策略）：[vllm-project/vllm#74254](https://github.com/vllm-project/vllm/pull/74254)
- vLLM PR #75078（`_plan_layer` 死胡同修复）：[vllm-project/vllm#75078](https://github.com/vllm-project/vllm/pull/75078)
- vLLM PR #74531（DSpark Draft 层加入 EPLB）：[vllm-project/vllm#74531](https://github.com/vllm-project/vllm/pull/74531)
- vLLM PR #75188（放置 Kernel 向量化）：[vllm-project/vllm#75188](https://github.com/vllm-project/vllm/pull/75188)
- vLLM PR #75197（Router 内放置的 vLLM 接入）：[vllm-project/vllm#75197](https://github.com/vllm-project/vllm/pull/75197)
- amd-kernels PR #52（Top-k Router 支持 EPLB 放置）：[Inferact/amd-kernels#52](https://github.com/Inferact/amd-kernels/pull/52)
- vLLM PR #72383（DeepSeek-V4.1-Flash 静态专家放置）：[vllm-project/vllm#72383](https://github.com/vllm-project/vllm/pull/72383)
- vLLM PR #71043（只用 Prefill 负载的在线 EPLB，已关闭）：[vllm-project/vllm#71043](https://github.com/vllm-project/vllm/pull/71043)
- vLLM PR #70343（ROCm 上的 EPLB 迁移门限）：[vllm-project/vllm#70343](https://github.com/vllm-project/vllm/pull/70343)
- vLLM 源码：[vllm/distributed/eplb/policy/lpt_2d.py](https://github.com/vllm-project/vllm/blob/979bef9d71/vllm/distributed/eplb/policy/lpt_2d.py)
- vLLM 文档：[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)
- DeepSeek EPLB：[deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)
- InferenceX：[SemiAnalysis InferenceX](https://inferencex.semianalysis.com/)
