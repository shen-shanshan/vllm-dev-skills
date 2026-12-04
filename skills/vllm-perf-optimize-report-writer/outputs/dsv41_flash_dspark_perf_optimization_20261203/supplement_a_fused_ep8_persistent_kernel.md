# 补充材料 A：fused EP8 持久化 kernel 是怎么把一整层 MoE 塞进一次 launch 的

> **对应正文**：[README.md](README.md) 第 3 章「优化 A」
> **代码版本**：amd-kernels 分支 `fused-ep-h5120-i2304-e16-top3` @ `ff4cc4d`（[Inferact/amd-kernels#32](https://github.com/Inferact/amd-kernels/pull/32)）；本文引用的代码在 `amd_kernels/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/` 下的 `kernel.py`、`host.py`，设计说明以同目录和 target 版本 `fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/` 的 README 为准
> **最后更新**：2026-12-04

正文第 3 章只说了「draft 的 3 层 MoE 从 4 个 kernel 换成 1 个 fused EP kernel，单层快 2.36 倍」。这篇补充材料回答四个问题：

1. 一层 EP MoE 到底要做哪些事，为什么原来要 4 个 kernel；
2. 什么是持久化（persistent）kernel，为什么它能把这些事放进一次 launch；
3. 这个 kernel 具体怎么跨 8 张卡协作，涉及哪些硬件（XCD、LDS、MFMA、xGMI）；
4. 「分档」（tier）是什么、为什么需要、怎么扫出来的。

---

## 1. 先把问题摆清楚：一层 EP MoE 要做什么

### 1.1 draft MoE 层的形状

DSpark draft 的每个 MoE 层（正文 1.3 节）：

| 量 | 值 | 含义 |
|---|---|---|
| hidden `H` | 5120 | 每个 token 的向量长度 |
| intermediate `I` | 2304 | 每个专家 FFN 的中间维度 |
| 专家总数 | 128 | 均匀分到 8 张卡（EP8），每卡 **16 个本地专家**（`epr = 16`） |
| top-k | 3 | 每个 token 选 3 个专家 |
| 权重格式 | MXFP4 | 4 bit 浮点，每 32 个数共享一个 8 bit 的 2 的幂缩放（E8M0） |
| 激活格式 | MXFP8 | 8 bit 浮点（E4M3），同样每 32 个数一个缩放 |

一个专家就是一个两层 FFN：
- GEMM1：`[rows, 5120] × [5120, 2×2304]`，得到 gate `g` 和 up `u`；
- 激活：`silu(min(g, 10)) * clamp(u, -10, 10)`（DSv4.1 带 clamp 的 SwiGLU）；
- GEMM2：`[rows, 2304] × [2304, 5120]`，再乘以路由权重。

一个 token 的输出是它 3 个专家输出的加权和。

### 1.2 EP（专家并行）下数据要怎么流动

DEP8 的意思是：attention 部分 8 张卡各算各的请求（DP），MoE 部分专家分在 8 张卡上（EP）。所以一个 token 在 rank 2 上，它选中的专家可能在 rank 0、5、7 上。一层 MoE 必须经过这几步：

```mermaid
flowchart LR
    A["① 量化<br/>bf16 → MXFP8"] --> B["② dispatch<br/>把 token 发给专家所在的卡"]
    B --> C["③ GEMM1 + SwiGLU<br/>（专家所在的卡上算）"]
    C --> D["④ GEMM2 × 路由权重"]
    D --> E["⑤ combine<br/>结果送回 token 所在的卡，3 路求和"]
```

### 1.3 原来的 4-kernel 路径慢在哪

draft 层原来走 AITER MegaMoEV2 的 compact 路径：prepare（路由整理 + dispatch）、stage1（GEMM1）、stage2（GEMM2）、combine，**4 个 kernel**。慢的原因：

1. **每个 kernel 边界都是一次全局同步**：下一个 kernel 必须等上一个 kernel 的所有 workgroup 都结束才能开始，最慢的那个 workgroup 决定整段时间；EP 下还要等最慢的那张卡。
2. **阶段之间不能重叠**：GEMM2 的权重加载本可以在 GEMM1 还没算完时就开始，kernel 边界把这种重叠切断了。
3. **小 batch 下固定开销占大头**：draft 每 rank 只有 110–165 行（c512），每个 kernel 本身的启动、调度、尾部空转都是固定成本，4 次就是 4 份。

单层 benchmark 里，T=160（每 rank 160 个 token）时 MegaMoEV2 要 227.4 us，fused EP 只要 96.5 us（正文 3.3 节）。

---

## 2. 什么是持久化（persistent）kernel

### 2.1 普通 kernel：一个 tile 一个 workgroup

先回顾 GPU 的执行模型（AMD 术语，括号里是 NVIDIA 对应的叫法）：

| AMD 术语 | NVIDIA 对应 | 含义 |
|---|---|---|
| workgroup | thread block / CTA | 一组线程，调度到一个 CU 上执行，可以共享 LDS |
| wavefront（wave） | warp | 硬件一起执行的一组线程，AMD 是 **64 个**，NVIDIA 是 32 个 |
| CU（compute unit） | SM | 执行 workgroup 的硬件单元 |
| LDS | shared memory | CU 内的片上高速存储，workgroup 内共享 |

普通 kernel 的写法是：**数据分成多少个 tile，就 launch 多少个 workgroup**，每个 workgroup 算一个 tile 然后退出。GPU 的硬件调度器负责把这些 workgroup 排到 CU 上。

### 2.2 持久化 kernel：固定一批 workgroup，自己领活干

持久化 kernel 反过来：

- **launch 的 workgroup 数刚好是 GPU 能同时驻留的数量**（这里 `nw = 256`，MI355X 有 256 个 CU，一个 CU 放一个）；
- 每个 workgroup 不是只算一个 tile，而是在一个循环里**从全局队列领任务**（用原子计数器 `atomicAdd` 拿下一个任务编号），做完再领，直到队列空；
- 所有 workgroup 从头活到尾，所以叫「持久化」。

```mermaid
flowchart TB
    subgraph normal["普通 kernel：4 次 launch"]
        K1["prepare<br/>（N1 个 workgroup）"] --> K2["stage1<br/>（N2 个 workgroup）"] --> K3["stage2<br/>（N3 个 workgroup）"] --> K4["combine<br/>（N4 个 workgroup）"]
    end
    subgraph persistent["持久化 kernel：1 次 launch，256 个 workgroup"]
        P["每个 workgroup：<br/>dispatch 自己那份 token → 等全体到齐 → 循环领任务<br/>（GEMM1 tile / GEMM2 tile）→ 等全体结束 → combine 自己那份 token"]
    end
```

打个比方：普通 kernel 像「每道工序招一批临时工，干完全部遣散，下一道工序再招」；持久化 kernel 像「固定 256 个员工，按任务单轮流领活，一道工序的活领完了就去领下一道工序的活」。

### 2.3 持久化带来的三个好处

1. **只 launch 一次**：省掉 3 次 kernel 启动和 3 次「等最慢的 workgroup」。
2. **阶段之间可以重叠**：一个 workgroup 领到的 GEMM2 tile，只需要等**它对应那块行**的 GEMM1 算完，而不是等所有 GEMM1 算完；等待的同时，GEMM2 的权重加载已经发出去了。
3. **同步可以做得很细**：阶段之间不再靠 kernel 边界同步，而是靠全局内存里的计数器和标志位（「某块行的 GEMM1 已经完成了几个 tile」），谁好了谁先走。

### 2.4 代价：必须避免死锁

持久化 kernel 里 workgroup 会**自旋等待**别人写的标志位。如果某个 workgroup 在等一个任务，而能做这个任务的 workgroup 还没被调度上来（被它占着 CU），就会死锁。所以：

- workgroup 数不能超过能同时驻留的数量（256 个，每个 CU 一个）；
- 任务按「先 GEMM1、后 GEMM2，按行块顺序」排列，并且保证**一个已经开始的 workgroup，永远不会去等一个没有任何运行中的 workgroup 能领到的任务**（代码注释原话：*a started workgroup never waits for an item no running workgroup can take*）；
- 跨卡同样要求：**每张卡每层都必须调用一次**，即使本卡这一步没有 token（`m = 0` 的空调用），否则其他卡会永远等它的到达标志。

---

## 3. 这个 kernel 具体做了什么

### 3.1 硬件背景：MI355X 上几个要知道的概念

| 概念 | 说明 | 在这个 kernel 里的作用 |
|---|---|---|
| **XCD** | MI355X 是 chiplet 设计，一张卡由 8 个 XCD（计算芯粒）组成，每个 XCD 32 个 CU，共 256 个 CU；每个 XCD 有自己的 L2 cache | 任务队列按 XCD 分成 8 个，减少原子操作争抢 |
| **LDS** | CU 内的片上存储，gfx950 上每个 CU 160 KB | 存行块计划表、激活的多级流水缓冲（ring）、GEMM2 输出的暂存 tile |
| **MFMA** | 矩阵乘指令（Matrix Fused Multiply-Add），gfx950 上有带缩放的 `v_mfma_scale_f32_16x16x128_f8f6f4`：一条指令算 16×16 的输出、K=128，A/B 可以是 FP8/FP6/FP4，自带 MX 缩放 | GEMM1 和 GEMM2 的核心计算，FP8 激活 × FP4 权重 |
| **HBM** | 显存，README 里实测带宽约 7.15 TB/s | 专家权重从这里流进来，小 batch 时是主要瓶颈 |
| **xGMI** | 见下一节 | dispatch 和 combine 时直接写对端卡的显存 |

### 3.2 xGMI：卡与卡之间的直连

**xGMI** 是 AMD GPU 之间的点对点互连（Infinity Fabric 的 GPU 间链路），作用类似 NVIDIA 的 NVLink。MI355X 的 8 卡机器里，每张卡和另外 7 张卡都有直连链路。

xGMI 让一张卡能**直接读写另一张卡的显存**，不经过 CPU，也不需要单独的通信 kernel。这个 kernel 用它来做 dispatch 和 combine：

1. **建立映射（初始化时一次）**：每张卡用 `hipMalloc` 分配一块 pool，用 `hipIpcGetMemHandle` 导出句柄，8 张卡互相交换句柄，再用 `hipIpcOpenMemHandle` 打开。之后每张卡都拿到 8 个指针，分别指向 8 张卡的 pool（`host.py` 的 `ExpertParallel.__init__`）。这种「每张卡都有一块同样布局、所有卡都能访问的内存」通常叫 **symmetric heap**。
2. **kernel 里直接写**：dispatch 时，把 token 的行用 store 指令直接写进专家所在卡的 pool；GEMM2 算完，把结果行直接写回 token 所在卡的 combine 收件箱。
3. **一致性**：跨卡写用 system scope 的 write-through store（绕过本卡 cache），标志位放在一块不缓存的控制区；先等数据写完成，再写标志位，所以不需要额外的 fence。

README 里 top-6 版本的实测：token 数大（T ≥ 384）时，结果回写成为瓶颈，T=768 时 47 MB 用了 122 us，约等于 **360 GB/s 的 xGMI 上限**。draft 是 top-3，每 token 回写的行少一半，c512 的行数也落在 xGMI 不是瓶颈的区间。

### 3.3 一次调用的完整流程

下面是每张卡上这一次 launch 的执行过程（`kernel.py` 开头的设计说明 + `compile_fused` 主体）：

```mermaid
sequenceDiagram
    participant WG as 本卡 256 个 workgroup
    participant Peer as 其他 7 张卡的 pool
    Note over WG: 阶段 1：dispatch（前 nd=128 个 workgroup）
    WG->>WG: bf16 行量化成 MXFP8
    WG->>Peer: 每个 token 只给「拥有它某个专家」的每张卡各写一份行（去重）
    WG->>Peer: 最后一个 wave 用远程原子计数器在专家所在卡上占位，写路由记录 (行号 | slot<<24, 权重)
    WG->>Peer: 写本卡的「到达」标志到每张卡
    Note over WG: 阶段 2：等 8 张卡的到达标志全部到齐
    Note over WG: 阶段 3：wave 0 读 16 个本地专家各收到多少行，按 bm 行切成行块，前缀和得到行块表（放 LDS）
    loop 阶段 4：循环领任务，直到队列空
        WG->>WG: GEMM1 tile：按路由记录从收件区取行 → MFMA → clamp-SwiGLU → 再量化成 MXFP8 → 计数 +1
        WG->>WG: GEMM2 tile：先发出权重加载，再等本行块的 GEMM1 tile 全部完成 → MFMA × 路由权重
        WG->>Peer: GEMM2 结果按行直接写回 token 所在卡的 combine 收件箱 [token, slot, 5120]
    end
    WG->>Peer: 每张卡的「完成」计数器 +1
    Note over WG: 阶段 5：等 8 张卡的完成计数到齐，然后 combine：每个 token 的 3 个 slot 按固定顺序 FP32 相加，舍入一次写 bf16 输出
    Note over WG: 最后一个退出的 workgroup 把计数器清零（下一次调用用另一组，按奇偶交替）
```

几个值得注意的设计点：

- **dispatch 去重**：一个 token 的 3 个专家如果有 2 个在同一张卡上，这张卡只收一份行，路由记录里两条记录指向同一行。
- **任务编号的设计**：任务列表是「所有行块的 GEMM1 tile，然后所有行块的 GEMM2 tile」。每个行块的 GEMM1 有 `c1 = 2304 / tn1` 个列 tile，GEMM2 有 `c2 = 5120 / tn2` 个列 tile。比如 64 行分档里 `tn1 = tn2 = 256`，每个行块就是 9 个 GEMM1 tile + 20 个 GEMM2 tile。
- **队列分 XCD**：前 256 个任务从 8 个按 XCD 划分的队列里领（`8k + xcd`），之后的任务从一个全局队列领，避免 256 个 workgroup 同时抢一个原子计数器。
- **热点专家的行块交错**：一个专家有多个行块时，第 b 块取第 b、b+n、b+2n… 条记录，而不是连续的一段。原因是记录按来源卡聚集，连续切分会让一个行块的回写集中走一两条 xGMI 链路。
- **确定性**：combine 不用原子加，而是每个 token 的 3 个 slot 按固定顺序在 FP32 里相加、舍入一次，所以**结果逐位可复现**，也能被 CUDA graph 录制（计数器由 kernel 自己清零）。

### 3.4 为什么能快 2 倍多

用 T=160 估算一下（估算）：每 rank 平均收到 3 × 160 = 480 条路由，16 个本地专家平均每个 30 行，**每个本地专家都被用到**，所以这一层要把 16 个专家的权重全部从 HBM 读一遍：

$$16 \times \underbrace{(4608 \times 2560 + 5120 \times 1152)}_{\text{w13 + w2，FP4 字节}} \approx 283\ \text{MB}，\quad 283\ \text{MB} / 7.15\ \text{TB/s} \approx 40\ \text{us}$$

实测 fused EP 是 96.5 us，MegaMoEV2 是 227.4 us。权重流是绕不开的下限，fused EP 省掉的是另一部分：4 次 kernel 边界的同步和空转、阶段之间不能重叠的等待，以及 dispatch/combine 作为独立 kernel 的启动成本。

---

## 4. 分档（tier）：同一个 kernel 的 6 个编译版本

### 4.1 「分档」是什么

`host.py` 里的 `DISPATCH` 表：

```python
# 上界（按 sized tokens） -> (bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw)
DISPATCH = (
    (2,    (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256)),
    (8,    (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256)),
    (48,   (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512)),
    (160,  (32, 1, 3, 4, 3, 256, 4, 3, True,  4, 256)),
    (640,  (64, 1, 2, 2, 4, 256, 3, 6, True,  8, 256)),
    (1024, (128, 1, 2, 2, 3, 256, 3, 3, True,  8, 256)),
)
```

每一行是一**档**：一组编译期常数。kernel 用 FlyDSL 编写，这些常数在编译时写死进机器码（kernel 名里也带上了，比如 `..._bm64_g1_tn256_kw1_pf2_r4_g2_tn256_pf3_r6_nd128_nw256_w8...`），所以 6 档就是 **6 个不同的 kernel 二进制**。运行时 `config_for(sized_tokens(m))` 按本卡 token 数选一档。

每个参数的含义：

| 参数 | 含义 | 影响 |
|---|---|---|
| `bm` | 一个行块有多少行（同一个专家的 16/32/64/128 行） | **最关键**，见 4.2 节 |
| `kw` | GEMM1 的 K 维拆给几个 wave 并行，最后在 LDS 里归约 | 行很少时用 4，让更多 wave 有活干 |
| `ni` | GEMM1 每个 wave 算几对 16 列 | 决定 GEMM1 的列 tile 宽度 `tn1` |
| `pf1` / `pf2` | GEMM1 / GEMM2 预取几步权重 | 权重加载和计算的重叠深度 |
| `nb1` / `nb2` | 激活行在 LDS 里的多级流水缓冲（ring）级数，0 表示不用 | 用异步 DMA 把下几步的激活提前搬进 LDS |
| `tn2` | GEMM2 的列 tile 宽度 | 决定 GEMM2 的任务数 `5120 / tn2` |
| `hot` | 一个专家有多个行块时，权重走 cache 读，让多个行块复用 | 热点专家的权重不重复从 HBM 读 |
| `nwv` | 每个 workgroup 几个 wave（4 或 8） | 8 = 每个 SIMD 两个 wave，大行块时更好地隐藏延迟 |
| `nw` | 持久 workgroup 数（256 或 512） | 一般等于 CU 数 |

### 4.2 为什么需要分档：行块大小没有万能值

核心矛盾在 `bm`（行块行数）。一个专家收到的行被切成若干个 `bm` 行的块，不满的用 0 填充：

| | `bm` 小（16、32） | `bm` 大（64、128） |
|---|---|---|
| 填充浪费 | 少：专家只收到几行时，浪费不多 | 多：专家只收到 10 行，也要按 64 行算 |
| 任务数 / 并行度 | 多：256 个 workgroup 都有活干 | 少：行少时一半 workgroup 闲着 |
| 权重复用 | 差：同一个专家的权重，每个行块都要读一遍 | 好：一次权重读取服务更多行 |
| MFMA 效率 | 低：每次读进来的权重只乘很少的行 | 高 |

所以**行少时要小块，行多时要大块**。而每个专家收到多少行，取决于 token 数和路由分布，两者都在变：c512 下 draft 每 rank 110–165 行，低并发时只有几行，prefill 时更多。一个固定的配置不可能在所有情况下都最好，于是按 token 数分档，每档用最适合它的参数。

还有两点设计：

- **按 2 倍 token 数选档**（`sized_tokens`）：路由不均匀时，拥有热点专家的卡收到的行比平均值多得多，所以按本卡 token 数的 2 倍来估计行数，留出余量。
- **超过 8 个 token 至少用 32 行档、超过 48 个至少用 64 行档**：注释里写了原因，比如 T=20–40 时，均匀路由下 32 行档比 16 行档慢最多 8 us，但 Zipf 路由下快 25–50%。选档时**优先保证路由不均匀时不出大问题**，而不是只看均匀路由下的最优。

### 4.3 分档是怎么扫出来的

top-3 版本是从 target 的 top-6 版本拷贝过来的，形状变了，档位要重新验证。top-3、16 个本地专家时，每个专家平均收到 $3m/16 \approx 0.19m$ 行；top-6、48 个本地专家时是 $6m/48 = 0.125m$ 行。所以同样的 token 数，draft 每个专家的行更多，大一点的行块可能更早划算。

**第一轮（粗扫）**：6 个档 × 11 个 token 数（5–1024）× 2 种路由（均匀、Zipf 1.2）。做法是**强制**每个 token 数都用某一档跑，不经过 `sized_tokens` 的自动选择，这样能看到每一档在每个 token 数下的真实耗时。8 卡、graph replay、取 8 个 rank 的最大值。

**第二轮（细扫）**：在 80–1024 token 上，对 32/64/128 行档的邻近变体（`ni` 2 或 4、`tn2` 128 或 256、`hot` 开关、预取深度、ring 级数）各扫一遍，并加入第三种路由「所有路由都到 rank 0」（hot），共 8 个变体 × 5 个 token 数 × 3 种路由。

第一轮的结果（原始数据见 `vllm-work-files/tasks/dsv41_flash_dspark_decode/results/draft_moe_fused_ep/sweep_a.json`）：

![分档扫描：均匀路由](images/a_tier_sweep_uniform.svg)

![分档扫描：Zipf 路由](images/a_tier_sweep_zipf.svg)

摘几个关键数字（us，越低越好）：

| T（每 rank token） | 16 行档 均匀 / Zipf | 32 行档 | 64 行档 | 128 行档 |
|---:|---|---|---|---|
| 40 | **70.2** / 107.2 | 77.5 / 83.7 | 80.5 / **82.6** | 115.1 / 119.5 |
| 160 | 143.6 / 276.6 | 97.3 / 144.3 | **97.0 / 137.0** | 129.6 / 167.4 |
| 480 | 331.2 / 753.9 | 191.8 / 334.4 | **169.7 / 275.3** | 178.2 / 300.8 |
| 640 | 423.6 / 990.3 | 228.5 / 432.0 | **192.6 / 361.5** | 204.3 / 378.3 |
| 1024 | 649.1 / 1571.9 | 327.1 / 681.5 | **281.1** / 564.6 | 294.2 / **561.3** |

怎么读这张表、怎么做决定：

1. **T=40**：均匀路由下 16 行档最快，但 Zipf 下比 32、64 行档慢了约 30%；32 行档在两种路由下都不差（均匀只慢 7 us）。这正是「超过 8 个 token 就至少用 32 行档」的依据：小损失换稳定。
2. **T=80–640**：64 行档在均匀和 Zipf 下都是最快或并列最快。target 版本的 64 行档只用到 448 token，draft 这里把它的上界**从 448 提到 640**。
3. **T=480–640 时 64 行档 vs 128 行档**：均匀路由快 4.8–5.7%，Zipf 快 4.4–8.5%；第二轮细扫里「全部路由到一个 rank」时，64 行档慢 1–4%（T=640：827.6 vs 813.6 us）。权衡下来选 64 行档：真实服务的路由更接近均匀或 Zipf，而不是全部集中到一张卡。
4. **T=1024**：两档相差 4% 以内，保留 128 行档。
5. **第二轮的邻近变体**都在 1% 以内或更慢，所以其余参数沿用 target 的设置。

c512 下 draft 每 rank 110–165 行，按 2 倍估计后落在 64 行档（49–640 token 都用这一档），也就是上表里表现最好的区间。

### 4.4 扫档的方法论（可以套用到别的 kernel）

1. **先列出真实会遇到的输入范围**：这里是每 rank 5–1024 个 token，路由从均匀到严重倾斜。只在一个点上调出来的最优参数，换个负载可能很差。
2. **强制每一档跑遍所有输入**，不要只测「自动选择下的结果」，否则看不到每一档的真实曲线和交叉点。
3. **测量要干净**：graph replay（避开 Python 和 launch 开销）、多组不同输入（避免 cache 命中虚高）、A B B A 交替取中位数（抵消时间漂移）、多卡取最慢的 rank（EP 下最慢的卡决定整体）。
4. **每档的上界放在交叉点**，并优先保证坏情况（倾斜路由）不出大问题，而不是只追求平均情况的最优。
5. **主参数定下来后，再扫邻近变体确认没有遗漏**；变化在 1% 以内的就不动，保持和已验证的版本一致。
6. **所有档在 graph 录制前预编译**：`ExpertParallel.warm_up` 会把每一档 × 两种输入格式（bf16 / MXFP8）都跑一遍。CUDA graph 按 batch 大小录制，录进去的就是对应档位的 kernel，服务时不会再编译。

---

## 附：名词速查

| 名词 | 一句话解释 |
|---|---|
| EP（Expert Parallel） | 把 MoE 的专家分到多张卡上，token 要被发到专家所在的卡上计算 |
| dispatch / combine | EP 的「发出去」和「收回来」两步通信 |
| 持久化 kernel | workgroup 数固定为能同时驻留的数量，循环从队列领任务，一次 launch 做完多个阶段 |
| symmetric heap | 每张卡一块同样布局、所有卡都能直接读写的内存 |
| xGMI | AMD GPU 之间的直连链路（Infinity Fabric），支持直接读写对端显存 |
| XCD | MI355X 的计算芯粒，一张卡 8 个，每个 32 个 CU |
| MXFP4 / MXFP8 | OCP Microscaling 格式：每 32 个元素共享一个 E8M0（2 的幂）缩放 |
| MFMA | AMD 的矩阵乘指令；gfx950 的 scaled MFMA 直接支持 FP4 × FP8 和 MX 缩放 |
| 行块（block）/ `bm` | 同一个专家的一组行，GEMM 按行块计算 |
| 分档（tier） | 按 token 数选用的不同编译常数组合，每档是一个独立的 kernel 二进制 |
