# vLLM 投机解码｜DSv4.1-Flash DSpark 性能优化

## 一、引言

DeepSeek-V4.1-Flash 自带一种叫 DSpark 的投机解码方案：用 3 层 Draft 网络一次前向猜出 5 个 Token，再交给 40 层的 Target 模型验证。在 AMD MI355X 上用 DEP8（8 卡，Attention 部分数据并行、MoE 部分专家并行）跑 Agentic 编程这类高并发负载时，每个 Decode Step 都要跑一次 Target 验证和一次 DSpark Draft。我们在 vLLM 的 Trace 里发现，Draft 这一步每次约 1.7 ms，大约占整个 Decode Step GPU 时间的 10%，而且里面有相当一部分是可以去掉的重复工作。

本文介绍我们在 vLLM ROCm 上针对 DSpark Draft 做的四处优化（下文记为 A、B、C、D）：

- A：Draft 的 MoE 改用一个跨 8 卡的持久化（Persistent）融合 Kernel；
- B：SWA Attention 的 Decode 元数据从每个 KV Cache Group 8 次 Launch 减到 1～2 次，并把 Draft 侧的元数据更新录进 CUDA Graph；
- C：上下文 KV 预计算从「每层一个 GEMM」合并成一个 GEMM，插入 KV Cache 时不再构造无用的 Query；
- D：Draft 末尾的 Post-mix 从 6 个 Torch 算子换成一个融合 Kernel。

四项合入后，在同一台机器上，DSpark 每步的 GPU 时间减少 28%，AgentX c512 端到端吞吐提升 1.6%、p90 交互性提升 5.6%。下面先介绍 DSpark 和 Draft 层的结构，再逐项展开。

## 二、背景：DSpark 与 DSv4.1-Flash 的 Draft 层

### 2.1 DSpark：一次前向猜 5 个 Token

投机解码的思路是：先用一个便宜的 Draft 模型猜出后面 $k$ 个 Token，再让 Target 模型一次前向把这 $k$ 个 Token 全部验证掉。猜得越准（接受长度越长）、Draft 越便宜，收益越大。由于每个 Decode Step 都包含「Target 验证 + Draft 生成下一轮猜测」，Draft 的耗时会直接加在每一步上。

常见的 Draft（如 EAGLE、MTP）是自回归的，猜 $k$ 个 Token 要跑 $k$ 次 Draft 前向。DSpark 则是半自回归的，它的流程如下图所示：

![图：DSpark Draft 的工作方式。左侧 Target 第 37～39 层的 Hidden State 经 main_proj 投影成 main_x，用来给每个 Draft 层预计算上下文 KV；右侧 5 个 Query 一次前向，最后由 Markov Head 顺序采样出 5 个 Draft Token](./images/dspark-principle.svg)

具体地：

1. 取 Target 第 37、38、39 层的 Hidden State 拼接起来（`[T, 3 × 5120]`），经过 `main_proj` + `main_norm` 投影成 `main_x`（`[T, 5120]`）；
2. 每个 Draft 层用自己的 `wkv` 权重把 `main_x` 投影成 KV，写进该层的 SWA KV Cache，这就是「上下文 KV 预计算」，优化 C 针对的就是这一段；
3. 每个请求放 5 个 Query（`dspark_block_size = 5`）：1 个 Anchor Token 加 4 个 Noise Token，3 层 Draft 一次前向同时处理这 5 个位置。这 5 个 Query 之间是**非因果**的，彼此都能看见，同时还能看到前面 128 个位置的上下文 KV；
4. Draft 输出经 LM Head 得到 5 组 Logits，最后由 Markov Head（秩为 256）按顺序采样。它在每一步加上一个由上一个采样 Token 决定的偏置，补回 Token 之间的依赖。

也就是说，5 个 Token 只需要一次 Draft 前向，代价是要把上下文 KV 提前算好。整个 Draft 前向连同 Markov 采样，都被录进一个 CUDA Graph。

### 2.2 Draft 层和 Target 层有什么不同

DSv4.1-Flash 的 Checkpoint 共 43 层：40 层 Target 加 3 层 Draft（`num_nextn_predict_layers = 3`）。Draft 层和 Target 层共用 `DeepseekV4DecoderLayer` 的代码，但形状有几处关键差别：

| | Target 层 | Draft 层 |
|---|---|---|
| Attention | SWA（窗口 128），部分层另有压缩 KV 和 Indexer | 只有 SWA（窗口 128），且非因果 |
| MoE | 384 个专家，Top-6 | **128 个专家，Top-3**（`dspark_n_routed_experts` / `dspark_num_experts_per_tok`） |
| 专家中间维度 | 2304 | 2304 |
| 残差结构 | mHC，`hc_mult = 4` | 相同 |

表里有两处后面会反复用到：

- **MoE 形状不同**：DEP8 下 Target 每卡 48 个专家，Draft 每卡 16 个专家、Top-3。针对 Target 形状写的融合 Kernel，Draft 用不上，这是优化 A 的出发点；
- **mHC（Hyper-Connections）**：DSv4 系列的残差流不是 1 份，而是 4 份。每个子层前用 Pre-mix 把 4 份合成 1 份作为输入，子层算完后用 Post-mix 把输出再写回 4 份；模型最后再把 4 份收拢成 1 份接 LM Head。优化 D 针对的就是 Draft 最后一层的那次 Post-mix。

## 三、Draft 一步的时间花在哪

在动手优化之前，先看一个 Decode Step 里 Draft 相关的部分都做了什么：

![图：一个 Decode Step 的全景。上半部分是 Target 验证，下半部分是 DSpark Draft；A、B、C、D 标出了四处优化的位置，数字是优化前每个 Decode Step 的耗时](./images/draft-step-overview.svg)

图中的数字来自 vLLM 的 Decode Profile：8 卡 MI355X，DEP8，AgentX c512 负载，每张卡每步约 26 个请求，也就是 Draft 约 130 行、Target 验证约 156 行。把 Draft 相关的 Kernel 按功能分桶，每个 Decode Step 的耗时如下：

| 部分 | 耗时（μs / Step） | 可以去掉的工作 |
|---|---:|---|
| Draft 的 MoE（3 层） | 607 | 每层 4 个 Kernel（Prepare、Stage1、Stage2、Combine），阶段之间都要全局同步 |
| Draft 元数据构建（Graph 外，3 个 Group） | 157 | 每个 Group 8 个小 Kernel，而且每步都在 CUDA Graph 外重建 |
| Target 元数据构建（Graph 外） | 238 | 其中大部分同样是每个 SWA Group 的 8 个小 Kernel |
| 上下文 KV（3 层） | 161 | 每层算一遍 `wq_a|wkv` 再丢掉 Q；插入 KV 时构造全零的 Dummy Query |
| Draft 末尾（Post-mix + 收拢 + Norm） | 50 | Post-mix 用的是 Torch 参考实现，6 个 Kernel |
| Draft 其余部分 | 736 | Attention、共享专家、LM Head、Markov 采样等，本文不涉及 |
| **DSpark 合计** | **1711** | 整个 Decode Step 的 GPU 时间约 16425 μs |

关于这组数字的口径，有两点需要说明：

- **取 8 张卡中的最小值**：EP 下各卡步调一致，MoE 这类跨卡 Kernel 会把「等最慢那张卡」的时间算进去。所以每个 Kernel 取 8 张卡中的最小耗时，反映的是 GPU 真正干活的时间；
- **Profiler 会放大小 Kernel**：Torch Profiler 下，一个实际约 2 μs 的 Kernel 会被记成 4.5 μs 左右。B、D 这类「合并小 Kernel」的优化，在 Profile 里的收益会偏大，所以下文每一项都另外用 Graph Replay 的微基准复核。

## 四、优化 A：Draft MoE 改用 Fused EP8 持久化 Kernel

### 4.1 问题：Draft 的形状没有融合 Kernel

一层 EP MoE 要依次做 5 件事：把 Token 量化成 MXFP8，发到专家所在的卡上（Dispatch），算 GEMM1 和 SwiGLU，算 GEMM2 并乘路由权重，最后把结果送回 Token 所在的卡求和（Combine）。

在我们的 DEP8 服务配置里，Target 层的 MoE 走的是 AMD Kernel 库里的 Fused EP8 Kernel，一次 Launch 做完整层。但这个 Kernel 是按形状 `(8 卡, H=5120, I=2304, Top-6)` 编译的，Draft 的形状是 `(8, 5120, 2304, 3)`，查不到对应的实现，于是 Draft 层退回了 AITER MegaMoE 的分阶段路径：Prepare、Stage1、Stage2、Combine，一共 4 个 Kernel。

分阶段的问题在于每个 Kernel 边界都是一次全局同步：下一个 Kernel 必须等上一个 Kernel 在所有卡上的所有 Workgroup 都结束才能开始，阶段之间无法重叠，每次 Launch 的固定开销也要付 4 份。Draft 每卡只有一百多行，这些固定成本占了大头。

### 4.2 做法：一次 Launch 做完整层

我们按 Draft 的形状补了一个 Top-3 版本的 Fused EP8 Kernel。它和 Target 版本用同一套协议，核心是**持久化 Kernel**：

- 普通 Kernel 是「数据切成多少块，就 Launch 多少个 Workgroup」，每个 Workgroup 算一块就退出；
- 持久化 Kernel 只 Launch 刚好能同时驻留在 GPU 上的 Workgroup 数（MI355X 有 256 个 CU，就是 256 个），每个 Workgroup 在一个循环里从原子计数器维护的任务队列里领任务，做完再领，从头活到尾。

这样，原来靠 Kernel 边界实现的阶段同步，就变成了全局内存里的计数器和标志位，可以做得很细：

![图：左边是原来的 4 个 Kernel，每个边界都要等最慢的 Workgroup 和最慢的卡；右边是持久化 Kernel 在一次 Launch 内完成 Dispatch、GEMM1/GEMM2、跨卡回写和 Combine](./images/a-persistent-kernel.svg)

一次调用的过程大致是：

1. **Dispatch**：前 128 个 Workgroup 把本卡 Token 量化成 MXFP8，经 xGMI（AMD GPU 之间的直连链路，作用类似 NVLink）直接写进专家所在卡的接收区。一个 Token 的 3 个专家如果有两个在同一张卡上，这张卡只收一份；
2. **等到齐**：所有 Workgroup 等 8 张卡的到达标志都写好，再根据每个本地专家收到的行数生成「行块」计划；
3. **领任务**：任务队列里先是所有行块的 GEMM1 Tile，后是 GEMM2 Tile。一个 GEMM2 Tile 只需要等它所在行块的 GEMM1 算完，不用等全部 GEMM1；等待期间，它的权重加载已经发出去了；
4. **跨卡回写**：GEMM2 算完后，结果行直接经 xGMI 写回 Token 所在卡的收件箱；
5. **Combine**：等 8 张卡的完成计数到齐后，每个 Token 的 3 个结果按固定顺序在 FP32 里相加，舍入一次。由于不用原子加，结果逐位可复现，也能被 CUDA Graph 录制。

持久化 Kernel 也有约束：Workgroup 会自旋等待别人写的标志位，所以数量不能超过能同时驻留的上限；跨卡时，每张卡每层都必须调用一次，即使这一步本卡没有 Token。

还有一个细节是「分档」：每个专家收到的行会被切成固定大小的行块。行少时用小块，填充浪费少、任务也多；行多时用大块，同一份权重读一次能服务更多行。Kernel 因此按 Token 数编译成 6 档。Top-3、每卡 16 个专家时，同样的 Token 数下每个专家分到的行比 Target 多，我们重新扫描后，把 64 行档的适用上限从 448 个 Token 提到了 640。

### 4.3 效果

单层 Benchmark（8 卡，每卡 160 个 Token，均匀路由，Graph Replay）：原来的 MegaMoE 分阶段路径 227.4 μs，Fused EP8 是 96.5 μs，快 2.36 倍。均匀路由下，每卡 5～1024 个 Token 都更快（1.3～2.7 倍），Token 越少优势越大。合入后的 Decode Profile 里，Draft 3 层 MoE（含 Router）每步从 607 μs 降到 308 μs，是四项里收益最大的一块。

这个 Kernel 已经合入 AMD 的 Kernel 库。Draft 层的 MoE 会按形状自动选用它，vLLM 侧不需要为 Draft 修改模型代码。

## 五、优化 B：SWA Decode 元数据从 8 次 Launch 减到 1～2 次

### 5.1 元数据是什么

SWA（Sliding Window Attention）下，每个 Decode Token 只看本请求最近 128 个位置的 KV。KV Cache 是分页存放的，所以 Attention Kernel 需要先知道：这 128 个位置分别存在 KV 池的哪个物理 Slot 上。每一步都要为 Batch 里的所有 Token 把这些 Slot 算出来，这就是 Attention 的元数据：

$$\text{slot}(p) = \text{block\_table}[r][\lfloor p / \text{block\_size} \rfloor] \times \text{block\_size} + (p \bmod \text{block\_size})$$

举个例子：把窗口缩小成 4，`block_size` 也取 4。Batch 里有 3 个 Token，其中第 3 个是 CUDA Graph 补齐出来的。按上式算出的每行 Slot 如下：

![图：稠密索引和 Ragged 索引。上半部分是同一份元数据的两种形式；下半部分是新实现的两次 Launch：第一次各行独立写稠密索引并数出有效项个数，第二次每个 Program 自己算出前面所有行的偏移，再写 Ragged 形式](./images/b-ragged-two-launch.svg)

vLLM 通用的 Builder 产出的是左上角的**稠密形式**：每个 Token 一行，固定宽度，不够的位置填 −1。ROCm 上的 Attention 走的是 AITER 的 `triton_sparse_mla_fwd`，它接收的是 CSR 形式的 `(indptr, indices)`，而且调用时传了 `has_invalid=False`，Kernel 不会检查索引是不是 −1。所以 ROCm 的 Builder 还要多做一步：把 −1 去掉，压成右上角的 **Ragged 形式**。每行的有效项首尾相接，`indptr[r]` 记录第 r 行从哪开始。

原来每个 SWA Group 要用 8 个小 Kernel 完成这些事：

- `torch.ge` 算 `is_valid_token`；
- 把 Batch 之后的长度清零；
- 算稠密索引和长度；
- 数每行的有效项个数；
- `torch.cumsum` 得到 `indptr`；
- 压缩成 Ragged 形式；
- 两次拷贝，写进 CUDA Graph 读取的固定地址 Buffer。

每步 Target 侧有 4 个 Group，Draft 侧有 3 个。而且 Draft 侧的 Builder 声明了 `supports_draft_decode_metadata_update = False`：基类的原地更新只会刷新稠密索引，不会刷新 ROCm 多出来的 Ragged 索引，所以 Draft 的 3 个 Group 每步都在 CUDA Graph 外重建一遍。

### 5.2 第一次尝试：只把 Draft 元数据录进 Graph

最直接的想法是补上 Ragged 索引的原地更新，把 Draft 元数据的构建录进 CUDA Graph。我们先这样实现了一版，结果是正确的，但 Draft 部分的 GPU 时间从 2088 μs 变成 2085 μs，几乎没有变化。

原因是录进 Graph 省掉的只是 CPU 下发 Kernel 的开销，8 个 Kernel 在 GPU 上照样一个个执行。Graph Replay 实测，原来的 8 个 Kernel 每个 Group 约 16 μs，几乎全花在 Launch 和等待上一个 Kernel 结束上，真正搬的数据只有几百 KB。要省 GPU 时间，就得真正减少 Kernel 的数量。

### 5.3 做法：两次 Launch，每个 Program 自己算偏移

vLLM 里原本有一个单 Launch 的融合实现 `swa_decode_meta`，但它要求一个 Program 把整个 Batch 装进寄存器，只支持 `--monokernel` 且最多 32 行。DEP8 c512 每卡 130～200 行，用不上。

难点在于 Ragged 形式的写入位置：第 r 行要写到 `indptr[r]`，而它等于前面所有行有效项个数之和，是一个依赖全部前序行的前缀和。我们的做法是拆成两次 Launch（`vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`）：

1. `_decode_swa_meta_kernel`：每个 Program 处理 2 行，各行完全独立，写出稠密索引、长度和 `is_valid`，并把本行的有效项个数写进 `counts`；
2. `_decode_swa_ragged_kernel`：每个 Program 先自己把前面所有行的 `counts` 加一遍得到偏移，再写本行的 `indptr` 和 Ragged 项。

```python
# vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py
pid = tl.program_id(0)
row0 = pid * ROWS
offset = 0
for i in range(0, row0, SCAN):  # 本 Program 之前所有行的有效项个数之和
    offs = i + tl.arange(0, SCAN)
    offset += tl.sum(tl.load(counts_ptr + offs, mask=offs < row0, other=0))
```

两次 Launch 之间的 Kernel 边界，正好充当「所有 `counts` 都已写好」的全局同步点。第二次 Launch 里每个 Program 会重复读前面的 `counts`，但最多也就 1024 个 Int，一次向量读就加完了，换来的是 Program 之间完全不用互相等待。Batch 不超过 8 行时，仍然用一个 Program 把两件事一起做，只 Launch 一次。

「每个 Program 2 行、2 个 Warp」这个配置是扫描出来的。这个 Kernel 搬的数据很少，耗时几乎全是访存延迟和 Launch 开销，所以 Program 越多、每个 Program 的依赖链越短越好；同时 Program 太多又会超过 CU 数，要分几轮跑。在 6～1020 行的范围内，这个配置最平稳。

同一套 Launch 也用来实现 Draft 元数据的原地更新。所以在 gfx950 上，ROCm Builder 把 `supports_draft_decode_metadata_update` 打开，Draft 元数据的构建跟着整个 Draft 录进了 CUDA Graph。

### 5.4 效果

Graph Replay 下，每个 Group 的元数据构建从约 16 μs 降到 5.1～6.2 μs（6～1024 行），132 行时是 16.0 → 5.3 μs。合入后的 Decode Profile 里：

- Draft 侧 Graph 外的元数据构建从 157 μs 降到 45 μs，Graph 内多了 39 μs，净减 73 μs；
- Target 侧的元数据构建从 238 μs 降到 135 μs。

两边合计每步少约 176 μs。这部分改动对应 vLLM PR [#71560](https://github.com/vllm-project/vllm/pull/71560)，已合入 Main。由于只在 MI355X（gfx950）上验证过，新路径只在 gfx950 上启用，gfx942 保持原来的行为。

## 六、优化 C：上下文 KV 用一个 GEMM 加只插入 KV

### 6.1 问题：算了用不上的 Q，还造了用不上的 Query

2.1 节提到，每步要把 `main_x` 投影成 3 个 Draft 层各自的上下文 KV。原来的实现直接复用了每层 Attention 里的融合投影 `fused_wqa_wkv`：

```python
# 优化前：vllm/models/deepseek_v41/amd/dspark.py，每层执行一遍
qr_kv, _ = attn.fused_wqa_wkv(main_x)   # 5120 → 1280（q_lora）+ 512（kv）
kv = qr_kv[..., attn.q_lora_rank:]       # 1280 列的 Q 直接丢掉
kv = attn.kv_norm(kv)
_insert_context_kv(attn, kv, context_positions, slot_mapping)
```

这里有两处浪费：

- **GEMM**：上下文 Token 没有 Query，但每层都算了 1792 列再丢掉其中 1280 列；3 层的输入都是同一个 `main_x`，却跑了 3 次 GEMM；
- **插入**：KV 插入复用的是「Q + KV 融合」的 RoPE + 量化 + 插入算子，为此每层要先造一个全零的 Dummy Query（`[n, 64, 512]`），算完再丢掉。

### 6.2 做法

![图：上下文 KV 的计算流程。左边是优化前每层各跑一次 fused_wqa_wkv、丢掉 Q、构造 Dummy Query 再插入；右边是优化后一个 GEMM 算出 3 层的 KV，再分别走只插入 KV 的算子](./images/c-context-kv.svg)

优化后，3 层的 `wkv` 权重被拼成一个 `MergedColumnParallelLinear`（`context_wkv_proj`，`5120 → 3 × 512`），一次 GEMM 算出 3 层的 KV，再按层拆开；插入改用只处理 KV 的 `fused_deepseek_v4_kv_rope_insert`，不再需要 Dummy Query：

```python
# 优化后：vllm/models/deepseek_v41/amd/dspark.py
all_kv = self.context_wkv_proj(main_x).view(
    main_x.shape[0], self.num_dspark_layers, self.config.head_dim
)
for i, (layer, kv) in enumerate(zip(self.layers, all_kv.unbind(1), strict=True)):
    ...
    kv = attn.kv_norm(kv)
    _insert_context_kv(attn, kv, context_positions, slot_mapping)
```

`context_wkv_proj` 的权重在加载时从各层的 `wkv` 复制而来，各层自己的 `fused_wqa_wkv` 照常加载。代价是每张卡多存一份 Draft 的 `wkv` 权重，约 7.5 MiB。NVIDIA 路径上已经有同样的两处优化，这次是把它们带到 ROCm 的 DSv4.1 DSpark 模型上。

### 6.3 效果

KV 插入单独计时（3 层，Graph Replay）：130 行时从 39.8 μs 降到 8.4 μs。旧路径的耗时随行数线性增长（2048 行时 231.6 μs），因为要处理 64 个 Dummy Head；新路径基本是 3 次 Launch 的固定开销（8.2～8.6 μs）。合入后的 Decode Profile 里，上下文 KV 这一段每步从 161 μs 降到 96 μs。

这部分改动对应 vLLM PR [#71581](https://github.com/vllm-project/vllm/pull/71581)，已合入 Main。它合并并取代了 [#68865](https://github.com/vllm-project/vllm/pull/68865) 中 DSv4.1 的部分和 [#60076](https://github.com/vllm-project/vllm/pull/60076)，两个原 PR 的作者都是共同作者。

## 七、优化 D：Draft 末尾的 Post-mix 改用 MHCPostOp

### 7.1 Post-mix 在算什么

2.2 节提到，mHC 把每层的残差流扩成了 4 份。Post-mix 负责把子层输出 `x` 写回 4 份残差流，对每个 Token：

$$\text{out}[j] = \sum_{i=0}^{3} \text{comb}[i][j] \cdot \text{residual}[i] + \text{post}[j] \cdot x, \quad j = 0, 1, 2, 3$$

其中 `comb` 是一个 4×4 的混合矩阵，`post` 是 4 个系数，都是每个 Token 一份；`residual[i]`、`x` 和 `out[j]` 都是 5120 维的向量。

![图：Post-mix 的计算过程和两种实现。上半部分：同一个 Hidden 位置上，读 4 个 Residual 和 1 个 x，算出 4 个 Out，和其他位置无关；下半部分：Torch 实现用 6 个 Kernel，FP32 中间结果在显存里来回读写，融合实现只用 1 个 Kernel](./images/d-post-mix.svg)

从上图可以看出它为什么适合融合：对于同一个 Token 的同一个 Hidden 位置 h，4 个输出只依赖这个位置上的 4 个 Residual 值和 1 个 `x` 值，计算量很小，耗时几乎全在读写显存上。一个 Kernel 读一遍 BF16 输入，在寄存器里用 FP32 算完，再写一遍 BF16 输出，就是最省的做法。

### 7.2 问题：Draft 用的是 Torch 参考实现

在 Decoder 层之间，上一层的 Post-mix 已经和下一层的 Pre-mix 融合成了一个 Kernel，因为两者读的是同一份残差流。但最后一层后面没有下一层，它的 Post-mix 只能单独做。Target 模型在这个位置调用的是融合算子 `MHCPostOp`，而 DSpark Draft 调用的是 `mhc_post_torch`：

```python
# vllm/model_executor/kernels/mhc/torch.py
mixed_residual = torch.einsum(
    "...ij,...ih->...jh", comb_res_mix.to(torch.float32), residual.to(torch.float32)
)
post_term = post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
return (mixed_residual + post_term).to(residual.dtype)
```

这几行 Torch 代码会展开成 6 个 Kernel：两次 BF16 → FP32 的拷贝、一个 K = 4 的 FP32 GEMM（Einsum）、一次乘法、一次加法和一次 FP32 → BF16 的拷贝。每一步的 FP32 中间结果都要写回显存，再被下一步读出来。

### 7.3 做法和效果

核心改动只有一行：DSpark 的 `forward` 末尾改为调用最后一层自带的 `MHCPostOp`。它在 ROCm 上走 AITER 的 `mhc_post`，没有 AITER 时依次回退到 TileLang 和同一个 Torch 参考实现：

```python
# vllm/models/deepseek_v41/amd/dspark.py
hidden_states = self.layers[-1].mhc_post(hidden_states, residual, post_mix, res_mix)
```

单独计时（Graph Replay）：160 行时 Post-mix 从 41.4 μs 降到 4.4 μs（9.5 倍），5～640 行范围内是 6.8～10.8 倍。只有 0.0035% 的元素和 Torch 实现不同，差别都是 1 个 BF16 ULP。合入后的 Decode Profile 里，Draft 末尾这一段（Post-mix 加上收拢和 Norm）每步从 50 μs 降到 18 μs。这部分改动对应 vLLM PR [#71525](https://github.com/vllm-project/vllm/pull/71525)，已合入 Main。

## 八、合入后的整体效果

### 8.1 单项与 Decode Profile

先把四项各自的微基准放在一起看：

![图：四项优化各自的微基准，每项以优化前的耗时为 100%](./images/perf-microbench.svg)

单项加速比在 2.4～9.5 倍之间，但这几个 Kernel 在一个 Decode Step 里的占比各不相同。为了看四项叠加之后的实际效果，我们在同一台机器上对比了两组：基线是不带这四项的 vLLM 服务分支，另一组在它之上合入 A、B、C、D。两组都在 AgentX c512 负载下各抓了 3 个 Profile 窗口（每组约 165 个 Decode Step）。两组窗口里的 Batch 大小不完全一样，所以每一项都按「最忙那张卡的请求数」做线性拟合，对齐到同一个 Batch（26 个请求）后再比较：

![图：合入前后各部分每个 Decode Step 的耗时](./images/perf-profile-buckets.svg)

| 每个 Decode Step（μs） | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| DSpark 合计 | 1711.0 | 1229.8 | −481.2（−28.1%） |
| Target 40 层（CUDA Graph） | 14130.7 | 14184.7 | +54.0（在波动范围内） |
| 整个 Decode Step 的 GPU 时间 | 16425.3 | 15895.8 | −529.5（−3.2%） |

DSpark 合计少了 481 μs，其中 A 贡献约 300 μs，B 在 Draft 侧贡献 73 μs，C、D 分别贡献 65 μs 和 33 μs。B 在 Target 侧省下的 103 μs 不在 DSpark 范围内，但同样算进了整步的 GPU 时间。Target 主体没有改动，前后的差异在波动范围内。

### 8.2 AgentX c512 端到端

最后看用户真正关心的吞吐和交互性。测试负载是 AgentX（Agentic 编程场景的 Trace 回放），DEP8，并发 512，持续 3600 s，两组仍然只差 A、B、C、D 这四项：

| AgentX c512，3600 s | Requests/s | Output tok/s/GPU | 总吞吐 tok/s/GPU | TTFT p50 / p90（s） | 交互性 p50 / p90（tok/s/用户） | TPOT p50 / p90（ms） |
|---|---:|---:|---:|---:|---:|---:|
| 优化前 | 20.25 | 2601.9 | 355,434 | 1.51 / 4.82 | 149.9 / 127.0 | 6.67 / 7.87 |
| 优化后 | 20.50 | 2638.1 | 361,270 | 1.50 / 4.35 | 156.6 / 134.1 | 6.38 / 7.46 |
| 变化 | +1.2% | +1.4% | **+1.6%** | −0.7% / −9.8% | +4.5% / **+5.6%** | −4.3% / −5.2% |

DSpark 少了 28%，端到端却只提升了几个百分点，原因在于 Draft 本身只占一个 Decode Step 的 10% 左右，40 层 Target 才是大头。折算到整步，GPU 时间减少 3.2%；TPOT 降了 4～5%，比 3.2% 略多，因为 B 还省掉了一批 Eager Launch 的 CPU 开销，这部分 Profile 的 GPU 口径统计不到。需要说明的是，两组各只跑了一次，单次 3600 s 的 p90 交互性存在一定波动，+5.6% 这类小幅变化还需要重复测试来确认。

## 九、总结

本文介绍了我们在 vLLM ROCm 上针对 DeepSeek-V4.1-Flash DSpark Draft 做的四处优化。它们的思路是一样的：在 Draft 的一步里找到多余的工作，然后去掉它。A 把分阶段的 4 个 MoE Kernel 合成一个跨卡的持久化 Kernel，去掉阶段之间的全局同步；B 用两次 Launch 替代 8 个元数据小 Kernel，并让 Draft 的元数据跟着 CUDA Graph 录制；C 去掉了上下文 KV 里多算的 Q 和无用的 Dummy Query；D 让 Draft 的 Post-mix 复用 Target 已有的融合算子。四项合入后，DSpark 每步少 28%，AgentX c512 吞吐提升 1.6%、p90 交互性提升 5.6%。

做这类「合并小 Kernel」的优化时，有两点经验值得一提：Torch Profiler 会把微秒级 Kernel 放大一倍左右，收益要用 Graph Replay 复核；把工作录进 CUDA Graph 只能省 CPU 下发，要省 GPU 时间，必须真正减少 Kernel 的数量。B、C、D 的代码都已合入 vLLM Main，A 的 Kernel 已合入 AMD 的 Kernel 库。DSpark 之外，Target 的 40 层仍占 Decode Step 的八成以上，后续的优化重点也会转向那里。

本文是先由我的 [`vllm-technical-blog-writer`](https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer) Skill 根据我口述的要点生成初稿，再由我微调完成的。

## 十、参考资料

- PR #71560（SWA Decode 元数据 1～2 次 Launch 与 Draft 原地更新）：[vllm-project/vllm#71560](https://github.com/vllm-project/vllm/pull/71560)
- PR #71581（DSpark 上下文 KV 合并 GEMM 与只插入 KV）：[vllm-project/vllm#71581](https://github.com/vllm-project/vllm/pull/71581)
- PR #71525（DSpark Draft 最后一层 Post-mix 改用 MHCPostOp）：[vllm-project/vllm#71525](https://github.com/vllm-project/vllm/pull/71525)
- 被 #71581 合并取代的 PR：[vllm-project/vllm#68865](https://github.com/vllm-project/vllm/pull/68865)、[vllm-project/vllm#60076](https://github.com/vllm-project/vllm/pull/60076)
- DSpark Draft 模型（ROCm）：[vllm/models/deepseek_v41/amd/dspark.py](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/amd/dspark.py)
- SWA Decode 元数据 Kernel：[vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py)
- mHC 算子：[vllm/model_executor/layers/mhc.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mhc.py)
- DSpark Speculator：[vllm/v1/worker/gpu/spec_decode/dspark/speculator.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py)
