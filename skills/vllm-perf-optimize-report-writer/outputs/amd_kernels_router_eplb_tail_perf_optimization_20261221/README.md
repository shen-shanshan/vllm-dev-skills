# 从零看懂 router 里的 EPLB 放置优化：为什么「少等一次内存」能省 0.1 us

> **优化对象**: `amd_kernels` 的 sqrt-softplus router top-k kernel（DeepSeek-V4.1-Flash 主模型 top-6 / 384 专家，DSpark draft 层 top-3 / 128 专家）中可选的 EPLB 放置，MI355X（gfx950），DEP8 decode（每卡 132 / 198 行）
> **代码版本**: Inferact/amd-kernels#52 分支 `eplb-router-place` @ `687afaa`（基线：`d9bb8c7` = 初版 `dc3d30f` + benenzhu 的修复 shen-shanshan/amd-kernels#1）
> **相关 PR**: [Inferact/amd-kernels#52](https://github.com/Inferact/amd-kernels/pull/52)（本次 = whx-sjtu review 第 3 条）、vllm-project/vllm#75197（vLLM 侧调用）、vllm-project/vllm#75188（vLLM 自己的放置 kernel 向量化）
> **最后更新**: 2026-12-21

## 阅读指南

这篇教程讲的是 review 第 3 条里的三处小改动：
- **A**：副本数（replica count）跟着 bias 一起预加载，选中专家时用 `readlane` 取出；
- **B**：取模从 64 位换成 32 位无符号；
- **C**：`record` 和 `unpadded` 两个标量提前到 kernel 入口加载。

另外还会讲改完之后测出来的一个结论：**剩下的开销主要来自 atomic**。

这三处改动加起来，只让每层快了大约 0.1 us。但它背后的道理很通用：**在小 kernel 里，决定速度的是「要串行等几次内存」，而不是「要算多少条指令」**。为了把这件事讲清楚，第 1 章会从 MoE 是什么讲起，一路铺到 GPU 怎么执行、内存延迟怎么来的。已经熟悉的小节可以跳过。

全文用同一个例子串起来：**第 3 行的 token 选中了专家 17，专家 17 有 3 个副本。**

> **数据说明**：文中的实测数字都来自本次会话在 MI355X 上的测量。三处改动是一起改、一起测的，**没有单独测过每一处的收益**；每一处各自贡献多少，是根据汇编（ISA）对比推断的。示意图和估算都会标注出来。

---

## 0. 先看结论

![一图看懂改前改后](images/fig_chain_before_after.svg)

| 改动 | 一句话原理 | 生活类比 |
|---|---|---|
| A. 副本数预加载 | 每个线程负责哪几个专家是固定的，它们的副本数可以一开始就读进来，不必等选完再查 | 考试前把可能用到的公式全抄在草稿纸上，用时直接看，不用再去翻书 |
| B. 32 位无符号取模 | 数值范围允许，就用更窄的类型，省掉编译器为 64 位插入的分支 | 算零钱时不用掏计算器 |
| C. 标量入口加载 | 和选哪个专家无关的东西，开头就读 | 出门前先看天气，而不是走到门口才看 |

实测（MI355X，40 层 CUDA graph 回放，每层的额外开销）：

| 行数 | 只看映射（record 关）改前 → 改后 | 总开销（record 开）改前 → 改后 |
|---:|---:|---:|
| 132 | 0.43 → **0.32 us**（−26%） | 0.84 → **0.75 us** |
| 198 | 0.56 → **0.44 us**（−21%） | 1.17 → **1.06 us** |

![改后开销拆分](images/fig_cost_split.svg)

> **一句话记住**：改前，top-k 之后要「等内存 → 算 → 再等内存」；改后，只剩「等内存」一次。剩下的开销大部分是 atomic，这次没有碰它。

---

## 1. 背景知识

### 1.1 MoE 和 router：每个 token 只找 6 个专家

DeepSeek-V4.1-Flash 是 MoE（Mixture of Experts，混合专家）模型。每个 MoE 层里有 384 个「专家」，每个专家是一个小的前馈网络。每个 token 不会经过所有专家，而是由 **router（路由器）** 挑出最合适的 6 个，只让这 6 个专家处理它。

![MoE router](images/fig_moe_router.svg)

router 做三件事：
1. **打分**：token 的隐藏向量 `x`（5120 维）乘以 router 权重 `W`（384 × 5120），得到 384 个分数（logit）。这是一个小矩阵乘法（GEMM）。
2. **变换**：`score = sqrt(softplus(logit))`，这是 DeepSeek-V4 的打分函数。
3. **选 top-6**：给每个专家加一个 `bias`（用来平衡负载的偏置），取 `score + bias` 最大的 6 个。输出专家编号 `topk_ids` 和权重 `topk_weights`。

DSpark draft 层（投机解码的草稿模型）结构相同，只是 128 个专家选 3 个。

在 vLLM 的 ROCm 路径上，这一步由 `amd_kernels` 库里的两个 GPU kernel 完成：一个算 GEMM，一个做 top-k。**本文的所有改动都在第二个 kernel（top-k kernel）里。**

### 1.2 专家并行：专家分散在 8 张卡上，就会有「忙闲不均」

384 个专家放不进一张卡，DEP8 部署把它们平均分到 8 张 GPU 上，叫 **专家并行（EP, Expert Parallelism）**。每个 token 选好 6 个专家后，要被发送到这些专家所在的卡上去计算。

问题是：专家的「人气」差别很大。如果某个热门专家恰好在 GPU 2 上，GPU 2 就会收到比别人多得多的 token。而一步推理要等所有卡都算完，于是**整步的时间取决于最忙的那张卡**。

![EP 负载不均与 EPLB](images/fig_ep_eplb.svg)

### 1.3 EPLB：给热门专家「开分店」

**EPLB（Expert Parallelism Load Balancer）** 的思路是：给热门专家多复制几份，放到比较空闲的卡上，让它的请求分散到多个副本。就像一家网红店在城市各处开分店，顾客就近去任意一家。

于是要区分两套编号：
- **逻辑专家**（logical expert）：模型里的专家编号 0–383，router 选出来的就是它。
- **物理 slot**（physical slot）：部署后实际存在的每一份副本，例如 384 个专家加 8 个冗余副本共 392 个 slot，每张卡 49 个。

vLLM 用两张表描述「哪个逻辑专家有几份、每份在哪」：

![映射表和放置计算](images/fig_mapping.svg)

- `replica_count[E]`：每个逻辑专家有几个副本。专家 17 有 3 个。
- `logical_to_physical_map[E, R+1]`：每个副本对应哪个物理 slot。专家 17 的三个副本在 slot 20（GPU0）、135（GPU2）、260（GPU5），没有用到的位置填 -1。

### 1.4 「放置」：每个 token 用哪一个副本？

router 选出逻辑专家 17 之后，还要决定这个 token 去哪个副本，这一步叫 **放置（placement）**。vLLM 的规则（`eplb_map_and_record`）是按 token 的行号 `t` 做哈希：

$$
\text{slot} = \text{map}\big[17,\ \text{hash}(t) \bmod 3\big],\qquad \text{hash}(t) = (t \times 2654435769) \bmod 2^{32}
$$

2654435769 ≈ 2³² / 黄金分割比，是 Knuth 提出的乘法哈希常数。它能让连续的行号被打散得很均匀。上图下半部分是真实计算出来的例子：
- 第 1 行 → hash % 3 = 0 → 第 0 份 → slot 20（GPU0）；
- 第 3 行 → hash % 3 = 2 → 第 2 份 → slot 260（GPU5）。

放置还有第二个任务：**记账**。打开 `record` 时，每做一次放置，就给该 slot 的计数器 `expert_load[slot]` 加 1。EPLB 过一段时间会根据这些计数重新安排副本。`unpadded` 告诉 kernel 前多少行是真实 token，后面的 padding 行不计入。

> **这和本次优化的关系**：放置要先查 `replica_count`，算一次取模，再查 `map`，最后给计数器加 1。这几步一步接一步，后一步要用前一步的结果。

### 1.5 GPU 是怎么执行的：CU、wave 和 lane

![GPU 执行层级](images/fig_gpu_hierarchy.svg)

- MI355X 有 **256 个 CU**（Compute Unit，计算单元），可以理解为 256 个独立的小车间。
- GPU 程序（kernel）被分成很多 **workgroup**，每个 workgroup 被分配到一个 CU 上运行。
- 在 AMD GPU 上，一个 workgroup 由若干个 **wave** 组成。一个 wave 有 **64 个 lane**（可以理解为 64 个线程），它们**同时执行同一条指令**，但各自处理自己寄存器里的数据。这种方式叫 SIMD。

这个 top-k kernel 的设计很简单：**一个 token 交给一个 wave**。132 行就启动 132 个 wave，每个 wave 占一个 CU，256 个 CU 一次就能全部装下，没有任何排队。

> **关键洞察**：既然所有 wave 同时开跑、同时结束，那么 kernel 用时 ≈ 启动开销 + **一个 wave 从头到尾的时间**。要让 kernel 变快，就得缩短「一个 wave 要走的那条路」。这条路叫 **关键路径**。

### 1.6 一个 wave 怎么选出 top-6

![一个 wave 选 top-6](images/fig_wave_topk.svg)

384 个专家平均分给 64 个 lane，每个 lane 管 6 个**连续**的专家：lane 0 管 0–5，lane 2 管 12–17，……，lane 63 管 378–383。入口处，每个 lane 把自己 6 个专家的 GEMM 结果和 6 个 bias 读进寄存器。

然后做 6 轮「选最大」，每一轮：
1. **lane 内比较**：每个 lane 在自己的 6 个候选里找最大的，记下是第几个（`bi`）。
2. **跨 lane 比较**：64 个 lane 之间比出全 wave 最大的值，找到持有它的 lane（`win`）。这一步用 DPP 指令让 lane 之间直接交换数据，几步就能比完。
3. **广播**：用 `v_readlane` 指令从赢家 lane 把「专家编号、权重」读出来，所有 lane 都能看到。
4. **存放**：第 k 轮的结果放在 lane k，所以 6 轮之后 lane 0..5 各拿着一个选中的专家。
5. **划掉**：赢家把这个候选设成负无穷，下一轮就不会再选中它。

`v_readlane`（read lane）的作用是**把某一个 lane 寄存器里的值复制出来，给整个 wave 用**，就像老师点名让某个同学把答案念给全班听。

注意第 3 步取权重的方式：赢家 lane 先在自己的 6 个 bias 里按 `bi` 挑出对应的那个，算好权重，再通过 `readlane` 广播出来。**优化 A 就是照搬这个现成的做法。**

### 1.7 内存延迟：发出读请求后不用干等，但「用的时候」必须等

GPU 从显存或缓存读数据要花几百个时钟周期。AMD GPU 的处理方式是：
- 读指令（`buffer_load`）**发出后 wave 不停下来**，继续执行后面不依赖这个数据的指令；
- 到了真正要用这个数据的地方，编译器会插一条 `s_waitcnt` 指令，在那里等数据返回。

由此得出一个非常重要的规律：

![访存延迟与依赖](images/fig_latency.svg)

- **互不相关的几次读**可以一起发出、同时在路上，总共只等大约一次往返的时间。
- **有依赖的读**（第二次读的地址要用第一次读回来的数算出来）只能排队：第一次读回来，算出地址，才能发第二次。等待时间翻倍。

> **类比**：网购时一次下单 3 件，3 件同时在路上；但如果要等第 1 件到货、看了说明书才知道第 2 件该买什么，就得等两轮快递。

所以分析这种小 kernel 时，要数的是 **关键路径上有几次「排队等内存」**，而不是一共读了几次。

### 1.8 GPU 上的整数除法很贵

GPU 有很快的乘法和加法，但**没有整数除法和取模指令**。编译器会把 `a % b` 翻译成一长串指令：先用浮点数求倒数的近似值，再迭代修正。
- 32 位取模：约 15–20 条指令。
- 64 位取模：要用 32 位指令拼出 64 位乘法，约 100 多条。

编译器（LLVM）还有一个优化叫 **BypassSlowDivision**：遇到 64 位除法时，先在运行时检查两个数的高 32 位是不是都为 0。如果是，就跳到 32 位的快速版本。这一点在第 4 章会派上用场。

### 1.9 atomic：多人同时改一个数，必须排队

![atomic](images/fig_atomic.svg)

记账时，很多 wave 可能同时要给同一个计数器 `expert_load[20]` 加 1。如果大家都「读出来、加 1、写回去」，两个 wave 同时读到 5、各自写回 6，就少记了一次。**atomic add（原子加）** 保证「读-加-写」作为一个整体完成，不会被打断。代价是：**对同一个地址的 atomic 必须一个接一个地执行**。

> **这和本次优化的关系**：atomic 是放置的最后一步，第 7 章会看到，改完之后剩下的开销大部分在这里。

---

## 2. 问题：改前 top-k 之后要「等两次内存」

### 2.1 改前的代码

`amd_kernels/moe/router_sqrtsoftplus_top6_h5120_e384/kernel.py`（`d9bb8c7`）里，放置函数 `_eplb_place` 在 6 轮选择**全部结束后**才被调用：

```python
def _eplb_place(out_id, keep, t, arg_map, arg_rc, arg_rec, arg_unpad, i32_stride, i32_nphys, eplb):
    valid = keep & (out_id >= 0) & (out_id < E)
    sid = valid.select(out_id, fx.Int32(0))
    ...
    rc = fx.Int32(buffer_ops.buffer_load(rcr, sid * 2, ...))          # ① 查副本数：地址依赖 out_id
    valid = valid & (rc > 0)
    rc = valid.select(rc, fx.Int32(1))
    slot = fx.Int32(((fx.Int64(t) * fx.Int64(KNUTH)) & 0xFFFFFFFF) % fx.Int64(rc))   # ② 64 位取模
    phys = fx.Int32(buffer_ops.buffer_load(mr, (sid * i32_stride + slot) * 2, ...))  # ③ 查映射表：地址依赖 slot
    ...
    count = (buffer_load(rr, 0, dtype=fx.Int8) != 0) & ...            # ④ 到这里才读 record
    if eplb == 2:
        count = count & (t < buffer_load(ur, 0, ...))                  # ④ 和 unpadded
    return phys, count
```

用例子走一遍，lane 0 拿到了专家 17：

```text
6 轮选择结束，lane 0: out_id = 17
① 读 replica_count[17]               ← 地址里有 17，只能现在才发出；等…… 读回 3
② slot = hash(3) % 3 = 2              ← 64 位取模
③ 读 map[17][2]                       ← 地址里有 slot，只能现在才发出；再等…… 读回 260
④ 读 record（顺便和 ③ 一起发出）
⑤ expert_load[260] += 1（atomic），写出 phys = 260
```

**top-k 之后，关键路径上有两次「排队等内存」（① 和 ③），中间还夹着一段取模。**

### 2.2 review 怎么说

whx-sjtu 在 review 中指出：132/198 行时这个 kernel 是延迟受限的（就是 1.5 节说的情况），这条「查副本数 → 取模 → 查映射表 → atomic」的依赖链很可能就是 EPLB 多出 +0.9/+1.3 us 的主要原因。他建议了三处便宜的改动，就是本文的 A、B、C。

### 2.3 改前的数字

测量方法：
- 硬件：MI355X 的 GPU 0；脚本 `data/bench_router_eplb.py`。
- 40 个 router 层录成一张 CUDA graph 反复回放（模拟一个 decode step 里的 40 个 MoE 层），gate 用 shuffled 布局。
- 每层的 EPLB 开销 = 带 `eplb` 的 router 时间 − 不带 `eplb` 的 router 时间，单位 us/层。
- 每层计时取 5 次的中位数。

| 行数 | record 开 | record 关 |
|---:|---:|---:|
| 132 | +0.84 | +0.43 |
| 198 | +1.17 | +0.56 |
| 1024 | +4.67 | +0.57 |

作为对照，vLLM 自己单独的放置 kernel（已经向量化过，#75188）在同样条件下要 +3.36 / +3.58 us。所以把放置融合进 router 本身已经很划算，这次是在此基础上再抠一点。数据汇总在 `vllm-work-files/tasks/dsv41_flash_eplb_place_vec/results/pr52_review_fixes.md`。

---

## 3. 优化 A：副本数跟着 bias 一起预加载

### 3.1 为什么要改

第 ① 步「读 `replica_count[17]`」必须等选出专家 17 之后才能发出，因为地址里有 17。

但换个角度想：**lane 2 负责专家 12–17，这是固定的。** 不管最后选中谁，lane 2 手里那 6 个专家的副本数都不会变。那为什么不在一开始，和读 bias 的同时，就把这 6 个副本数也读进来呢？

这正是 bias 的做法：bias 也是每个 lane 先读进自己 6 个专家的值，选中时再从赢家 lane 取出来（1.6 节第 3 步）。

> **类比**：考试前把可能用到的 6 个公式全抄在草稿纸上，用时直接看，不必等到做题时再去翻书。

### 3.2 怎么做的

![优化 A 示意](images/fig_preload.svg)

**第一步：入口预加载**（新函数 `_eplb_preload`）

```python
def _eplb_preload(lane, epl, arg_rc, arg_rec, arg_unpad, eplb):
    # int64 tables: the low word holds the value (little endian, |value| < 2^31)
    rcr = buffer_ops.create_buffer_resource_from_addr(arg_rc, num_records_bytes=E * 8)
    v = [Vec(buffer_ops.buffer_load(rcr, lane * (2 * epl) + 4 * j, vec_width=4, dtype=fx.Int32))
         for j in range(epl // 2)]
    rcs = [fx.Int32(v[i // 2][2 * (i % 2)]) for i in range(epl)]
    ...
```

逐行看：
- `replica_count` 在 vLLM 里是 int64（8 字节）。一个 lane 的 6 个专家是连续的 48 字节，正好用 3 次「一次读 16 字节」的向量读取（`vec_width=4` 个 int32）。
- 地址以 int32（4 字节）为单位：lane l 从第 `l × 12` 个 int32 开始，第 j 次再往后偏 `4j` 个。
- 副本数不会超过 2³¹，只需要 int64 的低 32 位。在小端序的内存里，低 32 位排在前面，所以第 i 个专家的值是第 `i // 2` 次读取结果里的第 `2 × (i % 2)` 个元素。
- 编译器还更进一步：它发现每次读的第 4 个 int32（第二个 int64 的高位）根本没用，把读取缩成了 12 字节（汇编里是 `buffer_load_dwordx3`）。
- top-3 包每个 lane 只有 2 个专家，16 字节，一次读完。

**第二步：每轮选完，和权重一样用 `readlane` 取出**

```python
w = fx.Int32(fx.rocdl.readlane(T.i32, (mv - bsel).bitcast(fx.Int32), win)).bitcast(fx.Float32)   # 原有：取权重
if const_expr(eplb):
    rsel = rcs[0]
    for i in range_constexpr(1, EPL):
        rsel = (bi == i).select(rcs[i], rsel)       # lane 内：按 bi 挑出候选专家的副本数
    out_rc = (lane == k).select(fx.Int32(fx.rocdl.readlane(T.i32, rsel, win)), out_rc)  # 广播赢家的，存到 lane k
```

用例子走一遍：某一轮里 lane 2 的第 5 个候选（专家 17）赢了。
1. lane 2 内部：`bi = 5`，所以 `rsel = rcs[5] = 3`。其他 lane 的 `rsel` 是它们各自的候选值，但这一轮用不到。
2. `readlane(rsel, win=2)` 把 lane 2 的 3 读出来，广播给全 wave。
3. 如果这是第 0 轮，就存进 lane 0 的 `out_rc`。

6 轮结束时，lane 0..5 不仅知道自己的专家编号，**也已经知道它有几个副本**，不用再去内存里查。

**代价**：
- 每轮多 5 条选择指令、1 条 `readlane` 和 1 条赋值，6 轮共约 40 条指令（估算）。readlane 的总数从 18 增加到 24（汇编计数）。
- 寄存器从 63 个增加到 68 个（汇编里的 `.vgpr_count`）。这个 kernel 每个 CU 只跑一个 wave，多用几个寄存器没有影响。

### 3.3 会不会算错？

- 两个包的 164 个测试全部通过。kernel 的输出和 `eplb_place_reference`（vLLM 放置规则的 torch 版本）逐位一致。测试覆盖了 padding 行、record 开关、unpadded、副本数为 0、一个专家有 4 个副本等情况。
- 一个容易担心的点：预加载会不会读到「旧的」副本数？不会。动态 EPLB 会在两次 CUDA graph 回放之间原地修改这张表，而预加载是每次 kernel 运行时现读的。测试里专门有一项是「回放之间原地改表，再检查结果」。

### 3.4 省了什么

从汇编看，A 去掉了关键路径上的**一整次「排队等内存」**：
- 改前，top-k 结束后有一条读 `rc[id]` 的指令，后面紧跟着等待（`s_waitcnt vmcnt(0)`），等完才能开始取模；
- 改后，这条读取挪到了入口，和读 partials、bias 一起在路上。

三处改动加起来的实测收益见第 6 章。按照「每个 wave 都少等了同样的一段时间」的特征来看，A 应该是其中的主要贡献者（推断）。

> **一句话记住**：和选哪个专家无关的数据，就不要等选完再去查。

---

## 4. 优化 B：64 位取模换成 32 位无符号取模

### 4.1 为什么要改

改前的代码为了和 vLLM 的 Python 版本写法一致，用的是 64 位：

```python
slot = fx.Int32(((fx.Int64(t) * fx.Int64(KNUTH)) & fx.Int64(0xFFFFFFFF)) % fx.Int64(rc))
```

按 1.8 节，64 位取模在 GPU 上要一百多条指令。但这里的数值范围其实很小：
- `hash = (t × KNUTH) mod 2³²`，一定小于 2³²，32 位无符号整数刚好装得下；
- 副本数 `rc` 在用之前已经被限定为 0 < rc < 2³¹。

在这个范围里，**32 位无符号取模和 64 位取模的结果完全一样**，没理由用更慢的版本。

### 4.2 怎么做的

![优化 B 示意](images/fig_division.svg)

```python
KNUTH = 2654435769 - 2**32  # floor(2^32 / phi) as int32

# the hash is below 2^32 and 0 < rc < 2^31: a wrapping 32-bit multiply and an unsigned remainder
hashed = _arith.MulIOp(fx.as_ir_value(fx.Int32(t)), fx.as_ir_value(fx.Int32(KNUTH))).result
slot = fx.Int32(_arith.RemUIOp(hashed, fx.as_ir_value(rc)).result)
```

这三行里有两个小技巧：

1. **32 位乘法自动「mod 2³²」**。32 位整数乘法的结果超出范围时，硬件只保留低 32 位，这正好就是 `mod 2³²`。所以不再需要 `& 0xFFFFFFFF`。

2. **为什么 KNUTH 写成负数**。2654435769 比 int32 能表示的最大值（2³¹ − 1 ≈ 21 亿）还大，没法直接写成 int32 常量。`2654435769 − 2³²` 是一个负数，但它在内存里的 32 个比特和 2654435769 完全相同。乘法只看比特，所以结果不变。

还有一个必须注意的点：**一定要用「无符号」取模（`remui`），不能用有符号的。** 以第 3 行为例：
- `hash(3) = 3,668,340,011`，最高位是 1；
- 当成有符号数，它是 −626,627,285，有符号取模 3 得到 **−2**，这是一个错误的、甚至越界的下标；
- 当成无符号数，取模 3 得到 **2**，正确，对应 slot 260。

### 4.3 一个意外发现：那一百多条指令本来就没执行

我们把改前的 kernel 编译成汇编（`FLYDSL_DEBUG_DUMP_ASM=1`，原文在 `data/isa_tail_old.s`），发现那段 64 位取模前面有一个编译器自动插入的分支（就是 1.8 节说的 BypassSlowDivision）：

```asm
v_ashrrev_i32_e32 v2, 31, v19          ; 算出 rc 的高 32 位
v_cmp_ne_u32_e64 s[10:11], 0, v5       ; 高 32 位 != 0 吗？
s_and_saveexec_b64 s[20:21], s[10:11]
s_cbranch_execz .LBB0_3                ; 没有 lane 需要 → 整段跳过
  ... 约 110 条 64 位取模指令 ...
s_andn2_saveexec_b64 s[20:21], s[22:23]
s_cbranch_execz .LBB0_5
  ... 约 18 条 32 位快速取模 ...
```

副本数的高 32 位永远是 0，所以那 110 条指令**每次都被跳过**，实际执行的一直是 32 位快速版本。也就是说，B 省下的只是：
- 判断高位、切换执行掩码、两次跳转；
- 符号扩展和 64 位寄存器的搬运；
- 指令缓存的占用（静态代码少了约 110 条：整个 kernel 从 1060 条降到 963 条）。

这一项的收益比「省掉 100 条指令」小得多。

> **常见误区**：在汇编里看到一大段代码，不一定每次都会执行。要先看它是不是在一个可能被跳过的分支里。

> **一句话记住**：先证明数值范围，再选最窄的整数类型。但要用汇编确认真正省掉了什么。

---

## 5. 优化 C：record 和 unpadded 提前到入口读

### 5.1 为什么要改

`record`（要不要记账，1 字节）和 `unpadded`（真实 token 有几行，4 字节）是两个标量。**它们和选哪个专家、和哪一行都没有关系。** 但改前的代码把它们写在放置函数的最后，汇编里 `record` 要等取模算完才发出读取：

```asm
buffer_load_ubyte v3, off, s[52:55], 0           ; 读 record：取模之后才发出
buffer_load_dword v1, v1, s[44:47], 0 offen      ; 读 map
s_waitcnt vmcnt(1)                               ; 等 record
...
s_waitcnt vmcnt(0)                               ; 等 map
```

好在它和读 map 几乎同时发出，两次读一起在路上（1.7 节），所以并没有多等一整轮。C 的作用是把这次读取彻底移出关键路径，让尾部只剩一个要等的东西。

### 5.2 怎么做的

两个标量的读取挪进 `_eplb_preload`，和 partials、bias、副本数一起在入口发出：

```python
rr = buffer_ops.create_buffer_resource_from_addr(arg_rec, num_records_bytes=1)
rec = fx.Int32(buffer_ops.buffer_load(rr, 0, vec_width=1, dtype=fx.Int8)) != 0
unpad = None
if eplb == 2:
    ur = buffer_ops.create_buffer_resource_from_addr(arg_unpad, num_records_bytes=4)
    unpad = fx.Int32(buffer_ops.buffer_load(ur, 0, vec_width=1, dtype=fx.Int32))
```

顺带一提，`num_records_bytes=1` 加 `Int8` 这种「按 1 字节读」的写法，是 benenzhu 在 #1 里修的一个 bug：原来按 4 字节读 1 字节的 bool。如果这个 bool 正好是某个 tensor 的最后一个元素，就会多读 3 个字节，越界。C 只是把这次读取挪了位置。

改后的汇编里，`record` 的读取排在第 35 条指令左右，和 partials 的读取挨在一起。反正那里本来就要等 partials 返回，`record` 搭个便车，不增加任何等待。

---

## 6. 三处合在一起的效果

### 6.1 从汇编看：尾部缩短到原来的约四分之一

| | 改前 `d9bb8c7` | 改后 `687afaa` |
|---|---|---|
| 整个 top-k kernel 的指令数（静态） | 1060 | 963 |
| 最后一个 `readlane` 之后的指令数 | 216 | 59 |
| top-k 之后「排队等内存」的次数 | 2（`rc[id]`，然后 `map`） | 1（`map`） |
| 取模 | 64 位，带运行时分支 | 32 位，无分支 |
| `record` 何时读 | 取模之后 | 入口 |
| 寄存器（VGPR） | 63 | 68 |

数据来源：`FLYDSL_DEBUG_DUMP_ASM=1` 导出的 `router_sqrtsoftplus_top6_e384_s5_eplb`（132 行、shuffled gate 时使用的变体）。完整汇编在 `data/isa_full_{old,new}.s`，尾段节选在 `data/isa_tail_{old,new}.s`，导出脚本是 `data/dump_eplb.py`。

改后还有一个惊喜：编译器把「读 map」提前到了最后一轮权重计算**之前**，让它和最后一轮的计算重叠。尾部从等到 map 返回到执行 atomic，只剩十来条指令（见本文开头的示意图）。

### 6.2 实测

测量方法同 2.3 节。
- record 开：新旧两版交替各跑两轮取平均，同一版本两轮之间最多差 0.05 us。
- record 关：改后跑两轮（两轮结果相同到 0.01 us），改前跑一轮。

| 行数 | record 开：改前 → 改后 | record 关：改前 → 改后 |
|---:|---:|---:|
| 132 | 0.84 → **0.75**（−0.09） | 0.43 → **0.32**（−0.11，−26%） |
| 198 | 1.17 → **1.06**（−0.11） | 0.56 → **0.44**（−0.12，−21%） |
| 1024 | 4.67 → 4.73（持平，噪声内） | 0.57 → 0.47（−0.10，−18%） |

![record 关](images/record_off.svg)

![record 开](images/record_on.svg)

top-3 包（draft 层，`data/bench_router_fused.py`，record 开，两轮平均）：132 / 198 / 1024 行分别为 +0.90 → +0.86、+1.30 → +1.24、+6.21 → +6.13 us/层。每个 lane 只有 2 个专家，改前读副本数也只要一次，所以收益更小。

### 6.3 这些数字说明了什么

- **record 关时，三种行数都稳定省了约 0.1 us**，和行数几乎无关。这正好符合「每个 wave 少等了同一段时间，而所有 wave 是同时跑的」（1.5 节），也就是 A 去掉了一次「排队等内存」。
- 0.1 us 在约 2.4 GHz 的频率下大约是 260 个时钟周期，和一次命中缓存的内存往返是同一个量级（估算）。副本数表只有 3 KB，40 层反复回放，大概率命中缓存。
- review 原本猜测这条依赖链是 +0.9/+1.3 us 里的大头。实测发现，映射链在改前只占 0.43 / 0.56 us，**一半以上其实是 atomic**。所以总开销只降了约 10%。

---

## 7. 剩下的开销：atomic 记账

### 7.1 怎么拆出来的

同一份代码，`record` 开和关的唯一区别，就是要不要执行最后的 atomic 加 1（关的时候这段代码整段跳过）。所以两者相减就是 atomic 的代价：

| 行数 | record 开 | record 关 | atomic 部分 |
|---:|---:|---:|---:|
| 132 | 0.75 | 0.32 | **≈ 0.43** |
| 198 | 1.06 | 0.44 | **≈ 0.62** |
| 1024 | 4.73 | 0.47 | **≈ 4.26** |

（改后 `687afaa` 的数据。改前算出来是 0.41 / 0.61 / 4.10，差别在噪声范围内，说明这次没有动到 atomic。）

### 7.2 为什么行数越多，atomic 越贵

回到 1.9 节的图：
- **对同一个计数器的加 1 只能排队。** 1024 行时一共有 1024 × 6 = 6144 次加 1，分到 392 个 slot 上，平均每个 slot 要排约 16 次；热门专家的 slot 排得更长（估算）。
- **kernel 要等所有 atomic 都完成才算结束。** atomic 加 1 不需要返回值，wave 发出后不用等它；但整个 kernel 要等所有写操作完成才能结束，所以排在最后的那次 atomic 决定了结束时间。
- **draft 层（top-3）更挤。** 1024 行只有 3072 次加 1，但只有 136 个 slot，平均每个 slot 约 23 次。所以它的总开销（+6.1 us）比主模型层（+4.7 us）还大，虽然 atomic 总数只有一半。这和「同一地址排队」的解释一致（推断）。
- 132/198 行时排队不严重，atomic 的代价主要是关键路径末尾多了一次写操作，约 0.4–0.6 us。

> **注意**：这部分开销不是「把放置融合进 router」带来的。vLLM 单独的放置 kernel 同样要做这些 atomic，它的 +3.4 us 里也包含这一项。融合省掉的是一次 kernel 启动和映射链。

### 7.3 还能怎么降（后续方向，都没有实现和测量）

- **先在小组内合并，再统一加**：让一个 workgroup 处理多个 token，先在片上共享内存（LDS）里把计数加好，每个 slot 只做一次全局 atomic。代价是要改掉「一个 wave 一个 token」的结构。
- **不需要记账的时候关掉 `record`**：`record` 是一个 GPU 上的开关，vLLM 可以只在需要统计负载的 step 打开它。关掉时开销就只剩 0.3–0.4 us。这是 vLLM 侧的策略问题。
- **事后统计**：放置时只写出物理 slot，等需要时再根据 `topk_ids` 统一计数。这样就把计数挪到了别的 kernel，需要评估总收益。

---

## 8. 这次学到的几点

1. **小 kernel 看「等几次」，不看「算几条」。** 132 个 wave 同时跑，kernel 用时由单个 wave 的关键路径决定。少等一次内存（约 260 个周期），胜过少算几十条指令。
2. **汇编会告诉你真相。** 看起来很重的 64 位取模，运行时其实已经走了快路径。不看汇编，就会高估 B 的收益。
3. **先拆分开销，再决定优化什么。** 如果一开始就用 record 开关做减法，就会知道映射链只占一半左右，这次改动的收益上限约 0.1 us/层。
4. **收益只有 0.1 us 时，测量要格外小心。** 新旧版本交替运行、各跑多轮、看结果在不同行数下方向是否一致，结论才可信。
5. **测试要能抓住错误。** 为了确认新测试真的覆盖了「副本数大于 2」，我们故意把 kernel 里的副本数改成最多 2，新测试有 21 个失败，再改回来。这和性能无关，但它保证了上面的优化没有悄悄改变结果。

---

## 9. 思考题

1. 为什么副本数可以预加载，而映射表 `map[17][slot]` 不能用同样的方法预加载？
2. 如果把 `KNUTH` 写成正数 2654435769 并直接构造 int32，会发生什么？为什么负数写法是对的？
3. 第 3 行（hash = 3,668,340,011）用有符号取模会算出什么？会带来什么后果？
4. 为什么 record 关时，三种行数省下的时间几乎一样（约 0.1 us），而不是行数越多省得越多？
5. 1024 行时，draft 层的 atomic 总数只有主模型层的一半，为什么开销反而更大？

<details>
<summary>参考答案</summary>

1. 一个 lane 的 6 个副本数只有 48 字节，而且和选中谁无关，读进寄存器很便宜。映射表每个专家有 9 列，读哪一列取决于 `hash(t) % rc`，要等选中专家后才知道。如果全部预加载，每个 lane 要读 6 × 9 × 8 = 432 字节，寄存器放不下，也不划算。
2. 2654435769 超出了 int32 的范围（最大约 21.47 亿），会溢出或报错。`2654435769 − 2³²` 和它的 32 位二进制完全相同，32 位乘法只看比特，所以结果一样。
3. 当成有符号数是 −626,627,285，有符号取模 3 得 −2。用 −2 去查映射表，会读到错误的位置甚至越界，最后 token 被送到错误的专家副本，记账也会出错。
4. 每个 wave 都少了同一段关键路径（一次内存往返），而所有 wave 是同时跑的，kernel 用时约等于一个 wave 的时间，所以和 wave 的个数关系不大。
5. 它的 3072 次加 1 集中在 136 个 slot 上（每个约 23 次），主模型层的 6144 次分散在 392 个 slot 上（每个约 16 次）。同一个地址的 atomic 要排队，每个 slot 的队越长，最后一个完成得越晚。

</details>

---

## 附录

### A. 关键代码位置

| 文件 | 函数 / 位置 | 作用 |
|---|---|---|
| `amd_kernels/moe/router_sqrtsoftplus_top6_h5120_e384/kernel.py` | `_eplb_preload` | 入口读副本数、`record`、`unpadded`（优化 A、C） |
| 同上 | `compile_router_topk` 的 top-k 循环 | 每轮 `rsel` 加 `readlane`，得到 `out_rc`（优化 A） |
| 同上 | `_eplb_place` | 32 位哈希与 `remui`（优化 B），读 map，判断是否计数 |
| `amd_kernels/moe/router_sqrtsoftplus_top3_h5120_e128/kernel.py` | 同上 | top-3 包，每个 lane 2 个专家，一次读取 |
| `amd_kernels/moe/*/reference.py` | `eplb_place_reference` | 放置规则的 torch 版本，测试的标准答案 |
| `tests/moe/router_sqrtsoftplus_top{6,3}_*/test_router.py` | `test_eplb_*` | 逐位对比、graph 回放、原地改表、4 个副本 |

### B. 复现命令

```bash
cd ~/vllm/amd-kernels-eplb-router && source env.sh
# 正确性
HIP_VISIBLE_DEVICES=0 python3 -m pytest -q tests/moe/router_sqrtsoftplus_top6_h5120_e384 tests/moe/router_sqrtsoftplus_top3_h5120_e128   # 164 passed
# 性能（需要 vLLM checkout 在 rocm-dsv41-eplb-place-vec 分支，用它的 venv）
HIP_VISIBLE_DEVICES=0 ~/vllm/vllm/.venv/bin/python data/bench_router_eplb.py --record 1   # 再跑一次 --record 0
HIP_VISIBLE_DEVICES=0 python3 data/bench_router_fused.py                                  # 含 top-3，不依赖 vLLM
# 汇编（用一个空的 JIT 缓存目录，否则命中缓存就不会重新编译）
FLYDSL_RUNTIME_CACHE_DIR=/tmp/fly_new FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=/tmp/asm_new python3 data/dump_eplb.py
# 重新生成本文的示意图
python3 scripts/draw_figures.py
```

改前版本的对照：`git archive d9bb8c7 | tar -x -C /tmp/ak_old`，然后把 `/tmp/ak_old` 放到 `PYTHONPATH` 的最前面。

### C. 术语表

| 术语 | 通俗解释 |
|---|---|
| MoE / 专家 | 模型里有很多小网络（专家），每个 token 只用其中几个 |
| router | 给每个 token 挑专家的部件 |
| EP（专家并行） | 把专家分散到多张 GPU 上 |
| EPLB | 给热门专家复制副本、并统计每个副本负载的机制 |
| 逻辑专家 / 物理 slot | 模型里的专家编号 / 部署后每一份副本的编号 |
| 放置（placement） | 决定一个 token 去某个专家的哪一份副本，并记账 |
| CU | GPU 上的计算单元，MI355X 有 256 个 |
| wave / lane | 一组 64 个同步执行的线程 / 其中的一个 |
| `v_readlane` | 把某一个 lane 的值读出来给全 wave 用 |
| DPP | 让 lane 之间直接交换数据的指令修饰，用来做 wave 内比较 |
| `s_waitcnt` | 在这里等待之前发出的读写完成 |
| 关键路径 | 从开始到结束、必须一步接一步完成的那串操作 |
| atomic | 保证「读-加-写」不被打断的操作，同一地址要排队 |
| BypassSlowDivision | 编译器的优化：64 位除法在运行时检查高位，能用 32 位就走快路径 |
| VGPR | 每个 lane 的向量寄存器 |
