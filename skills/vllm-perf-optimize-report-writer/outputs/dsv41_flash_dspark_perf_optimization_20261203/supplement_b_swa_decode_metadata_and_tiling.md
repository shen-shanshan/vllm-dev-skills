# 补充材料 B：SWA decode 元数据是怎么构建的，以及 tile 和 warp 怎么调

> **对应正文**：[README.md](README.md) 第 4 章「优化 B」
> **代码版本**：vLLM 分支 `rocm-dsv41-swa-decode-meta`（[vllm#71560](https://github.com/vllm-project/vllm/pull/71560)）；本文引用的代码在 `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`、`vllm/models/deepseek_v41/amd/rocm.py`、`vllm/v1/attention/backends/mla/sparse_swa.py`、`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`
> **扫描原始数据**：[data/b_tile_warp_sweep.txt](data/b_tile_warp_sweep.txt)
> **最后更新**：2026-12-04

正文第 4 章说「每个 SWA group 的 decode 元数据要 8 个小 kernel，改成 1–2 个」。这篇补充材料分两部分：

- **第 1–3 节**：元数据到底是什么、怎么算出来的，什么是 ragged 索引、ROCm 为什么需要它；
- **第 4–6 节**：写给算子新手：tile 和 warp 是什么，这个 kernel 为什么选了「2 行、2 warps」，以及自己写算子时怎么调这两个参数。

---

## 1. SWA decode 元数据是什么

### 1.1 从 attention 需要什么说起

DSv4.1-Flash 的每一层都有 **SWA（sliding window attention，滑动窗口注意力）**：一个 token 只看自己所在请求的最近 `window_size = 128` 个位置的 KV。decode 时每个 token 跑 attention，kernel 需要知道一件事：

> **这个 token 要读的 128 个 KV，各自存在 KV cache 的哪个物理位置（slot）？**

KV cache 是**分页**存放的（paged）：每个请求的 KV 按 `block_size` 个位置一块，分散在一个大的显存池里，用**块表**（block table）记录「请求 r 的第 i 个逻辑块，对应物理块号多少」。所以位置 `p` 的物理 slot 是：

$$\text{slot}(p) = \text{block\_table}[r][\lfloor p / \text{block\_size} \rfloor] \times \text{block\_size} + (p \bmod \text{block\_size})$$

attention 的**元数据**（metadata），就是每一步为 batch 里所有 token 把这些 slot 算出来，连同长度等信息，写进 attention kernel 会读的 buffer 里。

### 1.2 每个 SWA group 要产出哪些东西

vLLM 按 **KV cache group** 组织 KV cache（正文 1.5 节）：同一 group 的层共享块表，各自要一份元数据。DEP8 下每步：
- target 前构建 4 个 SWA group；
- draft 前构建 3 个 group（draft 的 3 层各一个）。

每个 group 的 decode 元数据包括：

| 输出 | 形状 | 含义 |
|---|---|---|
| `is_valid_token` | `[tokens]` | 这个 token 是不是真的（CUDA graph 会把 batch 补齐到固定大小，补出来的 token 的 slot 是 −1） |
| 稠密索引 `decode_swa_indices` | `[tokens, WIDTH]` | 每个 token 要看的 slot，不够的位置填 −1 |
| 长度 `decode_swa_lens` | `[tokens]` | 每个 token 实际看几个位置；batch 之后的行清零 |
| **ragged 索引** `decode_swa_ragged_indices` | `[总有效项数]` | 只在 ROCm 上需要，见第 2 节 |
| **ragged 指针** `decode_swa_ragged_indptr` | `[tokens + 1]` | 同上 |

`WIDTH` 是一行的宽度：target 是窗口 128；DSpark draft 的块是非因果的（见 1.4 节），宽度是 `128 + 5` 向上对齐到 192。

### 1.3 一个具体例子（因果，target 侧）

为了好算，把窗口缩小成 4，`block_size` 也取 4。batch 里 3 个 token：

| token | 请求 | 请求已有长度 | 当前位置 | 块表 | 窗口位置 | 稠密行 | 长度 |
|---|---|---|---|---|---|---|---|
| 0 | r0 | 10 | 9 | `[7, 2, 5]` | 6, 7, 8, 9 | `[10, 11, 20, 21]` | 4 |
| 1 | r1 | 3 | 2 | `[9]` | 0, 1, 2 | `[36, 37, 38, -1]` | 3 |
| 2 | 补齐 | — | — | — | — | `[-1, -1, -1, -1]` | 0 |

算一下 token 0：位置 6 在逻辑块 `6 // 4 = 1`，物理块 `block_table[1] = 2`，slot = `2×4 + 6%4 = 10`；位置 8 在逻辑块 2，物理块 5，slot = `5×4 + 0 = 20`。token 1 的请求只有 3 个位置，窗口不满，最后一格填 −1。

kernel 里对应的代码（`_decode_swa_meta_kernel`，因果分支）：

```python
pos = prefix_len + rows - q_start                 # token 在请求里的位置
start = tl.maximum(pos - (window_size - 1), 0)    # 窗口起点
start = tl.maximum(start, replay_start)           # 不早于请求的 replay 起点
swa_len = tl.where(valid, pos + 1 - start, 0)
p = start[:, None] + cols[None, :]                # 窗口里每个位置
block = tl.load(block_table_ptr + req[:, None] * stride + p // block_size, mask=inside, other=0)
slots = tl.where(inside, block * block_size + p % block_size, -1)
```

### 1.4 DSpark draft 的非因果块有什么不同

DSpark draft 一次算一个请求的 5 个 query（锚点 + 4 个噪声 token，正文 1.2 节），而且是**非因果**的：块里每个 query 都能看到块之前的 128 个上下文位置，**再加上整个块**（包括排在它后面的 query）。所以同一请求的 5 个 query 看的范围相同：

```python
start = tl.maximum(prefix_len - window_size, 0)   # 块前 128 个位置的起点
swa_len = tl.where(valid, seq_len - start, 0)     # 一直看到块的末尾
```

一行最多 128 + 5 = 133 个有效项，对齐到 192 宽。

### 1.5 原来为什么要 8 个 kernel

原来每个 group 的构建（`swa_decode_meta.py` 开头的说明）：

1. `torch.ge`：算 `is_valid_token`；
2. 把 batch 之后的长度清零；
3. `_compute_swa_indices_and_lens_kernel`（draft 用 `ComputeDSparkNoncausalSWAIndicesKernel`）：算稠密索引和长度；
4. 数每行有几个有效项；
5. `torch.cumsum`：前缀和得到 indptr；
6. 把稠密行压缩成 ragged；
7. 和 8. 两次拷贝，写进 CUDA graph 读的固定地址 buffer。

每个都是只干一点点活的小 kernel。graph replay 下 8 个加起来每个 group 约 16 us（profiler 下看起来更多，正文 1.7 节），而真正的数据量只有几百 KB。时间几乎全花在「启动 kernel、等上一个 kernel 结束」上。

---

## 2. ragged 索引是什么，ROCm 为什么需要它

### 2.1 稠密 vs ragged

接上面的例子，稠密形式是一个矩形，每行固定 4 格，不够的填 −1：

```text
稠密 indices（3 × 4）          lens
[10, 11, 20, 21]               4
[36, 37, 38, -1]               3
[-1, -1, -1, -1]               0
```

**ragged**（「参差不齐的」）形式把所有行的有效项**首尾相接**排成一维数组，再用一个 `indptr` 记录每行从哪开始：

```text
ragged indices = [10, 11, 20, 21, 36, 37, 38]
indptr         = [0, 4, 7, 7]        # 第 r 行 = indices[indptr[r] : indptr[r+1]]
```

这就是稀疏矩阵常用的 **CSR**（compressed sparse row）格式。`indptr[r+1]` 是前 r+1 行有效项个数的累加，所以算 indptr 本质上是一次**前缀和**（prefix sum / scan）。

### 2.2 ROCm 为什么需要它

两个平台用的 attention kernel 不一样，需要的输入格式也不一样：

- 通用的 `DeepseekSparseSWAMetadataBuilder` 产出**稠密索引 + 长度**；
- ROCm 上 attention 调的是 AITER 的 `triton_sparse_mla_fwd`，它的接口是 **CSR 形式的 `(indptr, indices)`**（`vllm/models/deepseek_v4/amd/rocm.py` 的 `_plain_fp8_sparse_mla`），而且调用时传了 `has_invalid=False`，也就是告诉 kernel「索引里没有无效项」。

`build_ragged_indices_from_dense` 的注释说得很直接：

```python
# Dense rows reserve slots they may not fill, leaving -1 anywhere in the
# first `lengths` entries. Keep only the valid ones, since the consumers
# index the KV pool without checking the sign.
```

ROCm 的 attention kernel **不检查索引是不是 −1**，直接拿去访问 KV 池。如果把带 −1 的稠密行交给它，就会读到错误的地址。所以 ROCm 的 builder 必须多做一步：把 −1 去掉，压成 ragged 形式。好处是 kernel 不用逐项判断，也不会为填充项浪费访存。

### 2.3 这一步为什么让 draft 元数据一直不能录进 graph

vLLM 有一个机制可以把 draft 的元数据构建录进 CUDA graph：builder 实现 `update_draft_decode_metadata`，原地刷新元数据（正文 1.5 节）。但基类的原地更新**只刷新稠密索引**，不刷新 ROCm 多出来的 ragged 索引和 indptr。所以 ROCm builder 一直写着 `supports_draft_decode_metadata_update = False`，draft 的 3 个 group 每步都在 graph 外 eager 重建，每次 8 个 kernel。

优化 B 的 `swa_decode_meta.update()` 用同样的 1–2 次 launch，把 ragged 形式也一起原地刷新了，于是在 gfx950 上把这个开关打开（`supports_draft_decode_metadata_update = _ON_GFX950`）。

---

## 3. 新的两次 launch 是怎么做的

### 3.1 难点：ragged 的写入位置依赖前面所有行

稠密索引每行独立，可以完全并行地算：第 r 行就写到第 r 行。ragged 不行：第 r 行写到 `indptr[r]` 开始的位置，而 `indptr[r]` 等于前面所有行的有效项个数之和。**一行的写入位置依赖前面所有行**，这是并行算法里经典的前缀和依赖。

原来的单 program 版本（#63885）的做法是：一个 program 把整个 batch 放进寄存器，在寄存器里直接做前缀和。这只适用于很小的 batch，所以它限制最多 32 行。

### 3.2 拆成两次 launch

```mermaid
flowchart TB
    subgraph K1["launch 1：_decode_swa_meta_kernel（每个 program 2 行）"]
        A["读 slot、请求号、序列长度、块表"] --> B["写 is_valid、稠密索引、长度"] --> C["数本行有效项个数 → 写 counts[row]"]
    end
    subgraph K2["launch 2：_decode_swa_ragged_kernel（每个 program 2 行）"]
        D["把 counts[0 : 本 program 第一行] 加起来 = offset"] --> E["offset + 本 program 内的前缀和 → 写 indptr"] --> F["把本行有效项写到 ragged[indptr[r] ...]"]
    end
    K1 -->|"kernel 边界保证 counts 全部写好"| K2
```

- **两次 launch 之间的 kernel 边界**，充当了「所有行的 counts 都写好了」这个全局同步点。
- 第二次 launch 里，**每个 program 自己把前面所有行的 counts 加一遍**。这是重复计算：后面的 program 会重复读前面的 counts。但 counts 最多 1024 个 int（4 KB），一次 1024 宽的向量读就加完了，代价可以忽略。换来的是 program 之间完全不需要互相等待。
- 更复杂的做法（比如 decoupled look-back：每个 program 算完把自己的累计和发布出去，后面的 program 去等前面的）在这里没有必要，而且 program 之间的等待在 GPU 上容易出问题。
- **8 行以内**还是用一个 program 两件事一起做，只 launch 一次（`ONE_PROGRAM_ROWS = 8`），因为极小的 batch 少一次 launch 更划算（见 5.3 节）。

一行内「第几个有效项」也是一次前缀和，但只在一行的 128 个数里做，用 Triton 的 `tl.cumsum` 在寄存器里完成：

```python
keep = inside & (slots >= 0)
rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1          # 本行内第几个有效项
tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)
```

---

## 4. 算子新手入门：program、tile、warp 是什么

### 4.1 GPU 怎么执行一个 Triton kernel

写 Triton kernel 时你写的是「**一个 program 做什么**」。launch 时指定 grid（多少个 program），GPU 同时跑很多个 program：

| 概念 | 是什么 | 在这个 kernel 里 |
|---|---|---|
| **program** | Triton 的执行单位，对应硬件上的一个 workgroup（NVIDIA 叫 thread block），被调度到一个 CU 上 | grid = `cdiv(行数, ROWS)` 个 program |
| **tile** | 一个 program 一次处理的那块数据，形状由编译期常数决定 | `ROWS × BLOCK`：`ROWS` 行，每行 `BLOCK` 列 |
| **warp / wavefront** | 硬件一起执行的一组线程。NVIDIA 叫 warp，32 个线程；AMD 叫 wavefront，**64 个线程** | Triton 的 `num_warps` 在 AMD 上就是 wavefront 数 |
| **num_warps** | 一个 program 用几个 warp 来干这个 tile 的活 | program 的线程数 = `num_warps × 64` |

`BLOCK` 是每行宽度向上取到 2 的幂（Triton 的 `tl.arange` 要求 2 的幂）：target 窗口 128 → `BLOCK = 128`；draft 非因果 192 → `BLOCK = 256`。这也是非因果时普遍稍慢一点的原因之一：tile 更大，还有四分之一是空的。

### 4.2 tile 和 warps 合起来决定什么

以选定的「tile 2 行、2 warps」为例（target 侧）：

- tile = 2 行 × 128 列 = **256 个元素**；
- 线程 = 2 warps × 64 = **128 个线程**；
- 每个线程负责 256 / 128 = **2 个元素**。

调这两个参数，本质上是在三件事之间权衡：

| | tile 大（每个 program 行多） | tile 小（每个 program 行少） |
|---|---|---|
| program 个数 | 少：行数少时 CU 闲着 | 多：能铺满 256 个 CU |
| 每个线程的活 | 多：寄存器多、串行指令多 | 少 |
| 每个 program 的固定开销（调度、读前缀 counts 等） | 摊到更多行上 | 每行分摊得多 |

`num_warps` 则是在「同一个 tile 内用多少线程并行」：太少，每个线程要串行处理很多元素；太多，线程没活干（被 mask 掉），还增加 program 的启动和同步开销。

---

## 5. 这个 kernel 是怎么调出「2 行、2 warps」的

### 5.1 先判断：它是什么类型的 kernel

调参前先做一笔粗算，判断瓶颈在哪：
- 每行要写 128 个 int32 稠密索引（512 B）、最多 128 个 ragged 项，读几个块表项和标量，约 1 KB；
- 1020 行约 1 MB；按 5 TB/s 的显存带宽，大约 **0.2 us** 就能搬完（估算）；
- 实测一个 group 约 **5.7 us**，离带宽上限差了约 30 倍。

所以它**既不是算力瓶颈，也不是带宽瓶颈**，而是**延迟瓶颈**：每个 program 里有一条串行的依赖链：

```text
读 slot_mapping、token_to_req → 读 query_start_loc / seq_lens → 算窗口 → 读块表 → 写索引
```

每一步都要等上一次访存回来（几百个时钟周期）。整个 kernel 的时间 ≈ launch 开销 + 一条依赖链的延迟 × 轮数。所以调参目标是：**launch 尽量少、program 尽量多（一轮跑完）、每个 program 的依赖链尽量短**。

### 5.2 扫描过程和结果

graph replay、20 组不同 batch、每组先逐位校验再计时。行数覆盖了服务中真实会出现的范围：因果 6–1020 行，非因果 5–850 行。原始数据见 [data/b_tile_warp_sweep.txt](data/b_tile_warp_sweep.txt)，一共 7 张表。

![tile 行数 × warps 扫描](images/b_tile_warp.svg)

（图中不同配置来自同一天的几轮扫描，「原来 8 个 kernel」取的是同一轮的基线。）

各轮扫描的结论：

| 轮次 | 扫了什么 | 结论 |
|---|---|---|
| 表 1 | 单 program 循环处理 32/64/128 行一块（被否决的方案） | 时间随行数线性增长，1020 行要 157–161 us，比原来的 8 个 kernel（18 us）还慢得多：**一个 program 串行处理整个 batch，并行度为 1** |
| 表 2 | 两次 launch，tile 16/32/64 行，默认 4 warps | 不随行数增长了（好），但 tile 越大越慢：16 行约 8 us，64 行 16–28 us |
| 表 3、4 | tile 4/8/16 行 × 1/2/4 warps | tile 继续缩小有收益；同样的 tile，2 warps 普遍比 1 warp 快 |
| 表 5 | tile 1/2/4 行 × 1/2/4 warps | tile 1 行 1 warp 在小 batch 最快（5.0–5.4 us），但 1020 行变成 6.0 us；**tile 2 行 2 warps 在全范围最平稳（5.3–6.2 us）** |
| 表 6、7 | 定下 tile 2 行 2 warps 后，确定单 program 和两次 launch 的分界 | 6 行时单 program 4.0 us 对两次 launch 5.4 us；12 行持平；18–30 行单 program 反而慢（6.6–8.1 us）→ `ONE_PROGRAM_ROWS = 8` |

### 5.3 为什么是这个结果

- **tile 越大越慢**：1020 行、tile 16 行时只有 64 个 program，256 个 CU 只用了四分之一；每个线程要串行处理 8 个元素，依赖链变长。
- **tile 1 行在大 batch 变慢**：1020 行时有 1020 个 program，超过 256 个 CU，要分几轮跑；每个 program 的固定开销（调度、第二次 launch 里读前面的 counts）也被乘了 1020 次。
- **tile 2 行、2 warps 是折中**：768–1020 行时有 384–510 个 program，大约两轮；6 行时 3 个 program；每个线程 2 个元素，依赖链短。在整个范围内都离最优不远，所以选它。这里**优先选「全范围平稳」**，而不是「某个点上最快」。
- **单 program 的分界在 8 行**：行很少时，多一次 launch 的代价占比最大（6 行时两次 launch 5.4 us，单 program 4.0 us），一次 launch 更快；行多了以后，单 program 要串行处理全部行，就比两次并行的 launch 慢了。

---

## 6. 自己写新算子时，tile 和 warps 怎么调：一套可以照着做的方法

### 第 1 步：先粗算，判断 kernel 的类型

| 类型 | 怎么判断 | 调参目标 |
|---|---|---|
| **算力瓶颈**（如大 GEMM） | FLOPs / 时间 接近峰值算力 | 大 tile 提高数据复用；用矩阵指令（MFMA）友好的形状；`num_warps` 4–8；多级流水（`num_stages`） |
| **带宽瓶颈**（如大张量的逐元素运算、拷贝） | 字节数 / 时间 接近峰值带宽 | 每个线程 16 字节的向量化读写；每线程 4–16 个元素；program 数要足够铺满所有 CU |
| **延迟 / launch 瓶颈**（如本文的元数据 kernel） | 离两个峰值都很远 | 减少 launch 次数；program 多到能一轮铺满 CU；缩短每个 program 的依赖链 |

做法：用「搬了多少字节、算了多少 FLOPs」除以实测时间，和硬件峰值比一下。这一步决定了后面往哪个方向调，比盲目扫参数重要得多。

### 第 2 步：确定参数之间的约束

- Triton 的 `tl.arange` 长度必须是 2 的幂，所以 tile 的每一维都取 2 的幂；
- **每个线程的元素数** = tile 元素数 ÷（`num_warps` × 64），AMD 上 warp 是 64 线程。一般让它落在 1–16 之间：太少说明线程在空转，太多会占寄存器、串行变长；
- **program 数** = 数据量 ÷ tile。对带宽或延迟型 kernel，在你关心的输入规模下，program 数最好不少于 CU 数（MI355X 是 256 个）。

### 第 3 步：按 2 的倍数粗扫，再在最好的附近细扫

- 先在 tile 和 warps 上各取几个 2 的幂做网格扫描（本文从 32/64/128 行一路缩到 1/2/4 行）；
- **输入规模要覆盖真实场景的最小值和最大值**，不要只测一个点。本文就是因为同时测了 6 行和 1020 行，才看出 tile 1 行在大 batch 会退步；
- 多种输入类型也要分别测（本文的因果 / 非因果宽度不同）。

### 第 4 步：测量要干净

- **先校验正确性再计时**（本文每组输入都和原来的 8 个 kernel 逐位比对）；
- 用 **graph replay** 或 CUPTI 计时，**不要用 torch profiler 量微秒级 kernel**：profiler 会把约 2 us 的 kernel 放大到 4.5 us 左右（正文 1.7 节）；
- 用多组不同的输入，避免 cache 命中让结果虚高；多轮交替测，取中位数。

### 第 5 步：选「全范围平稳」的配置，必要时按规模分路径

- 优先选在整个范围内都不差的那一个，而不是某一个点上最快的那一个；
- 如果不同规模的最优配置差别很大，就按规模分路径：本文的 8 行以内走单 program，A 的 fused EP 按 token 数分 6 档。分界点放在实测的交叉点上。

### 第 6 步：结果反常时，看生成的代码

如果某个配置的结果和预期差很多，去看编译出来的机器码：寄存器用量（VGPR）、有没有溢出到内存（spill）、每个 CU 能同时驻留几个 wave（occupancy）。ROCm 上的 Triton 可以设 `AMDGCN_ENABLE_DUMP=1` 打印 AMDGCN 汇编，也可以去 Triton 缓存目录里看 `.amdgcn` 文件。

### 关于 autotune

Triton 有 `@triton.autotune`，可以在运行时自动试多组配置。但对 vLLM 里这种延迟敏感、要录进 CUDA graph 的小 kernel，更常见的做法是**离线扫好、把常数写死，并在注释里写清楚依据**（本文 `swa_decode_meta.py` 开头的注释就记了扫描结果）。这样服务启动时不用额外编译和试跑，结果也稳定可复现。

vLLM 仓库里还有两份相关的 Claude Code skill 可以参考：`vllm/.claude/skills/triton-kernel-writing`（写和审 Triton kernel）、`vllm/.claude/skills/kernel-microbenchmark`（怎么正确地测单个 kernel）。

---

## 附：名词速查

| 名词 | 一句话解释 |
|---|---|
| SWA | 滑动窗口注意力，每个 token 只看最近 `window_size` 个位置 |
| paged KV cache / 块表 | KV 按块分散存放，块表记录逻辑块到物理块的映射 |
| slot | KV 池里的一个物理位置，= 物理块号 × block_size + 块内偏移 |
| KV cache group | 共享块表的一组层，每个 group 各自构建一份元数据 |
| 稠密索引 | 每个 token 一行固定宽度的 slot 列表，不够的填 −1 |
| ragged / CSR | 所有行的有效项首尾相接，加一个 `indptr` 记录每行的起点 |
| 前缀和（scan） | 累加到当前位置的和，算 indptr 和行内位置都要用 |
| program / workgroup | GPU 上的一个执行单位，调度到一个 CU 上 |
| tile | 一个 program 处理的那块数据 |
| warp / wavefront | 硬件一起执行的一组线程：NVIDIA 32 个，AMD 64 个 |
| 延迟瓶颈 | 时间主要花在等待访存返回或 launch 上，而不是算或搬数据 |
