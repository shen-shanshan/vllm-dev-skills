# vLLM × AMD-Kernels｜为 MI355X GPUs 解锁极致性能

## 一、引言

在 8 张 AMD Instinct MI355X 上以 DEP8 部署 DeepSeek-V4.1-Flash 时，同一张卡这一步可能只处理 16 行 Token，下一步就变成了几百行。权重没有变，但“哪个 Kernel 更快”却会变：以 Attention 入口处融合了 `wq_a` 与 `wkv` 的 MXFP8 GEMM 为例，16 行时 amd-kernels 中按这个 Shape 调优的 FlyDSL Kernel 只要 5.78 µs，vLLM 原有路径要 7.01 µs；到了 768 行，前者变成 22.53 µs，反而比原有路径的 20.71 µs 更慢。因此，推理引擎需要按每一步的实际 Shape 决定每个算子用哪个 Kernel。

vLLM PR [#69415](https://github.com/vllm-project/vllm/pull/69415) 把这套机制做进了上游：它通过 [amd-kernels](https://github.com/Inferact/amd-kernels)（一个只面向 gfx950、用 [FlyDSL](https://github.com/ROCm/FlyDSL) 编写的 Kernel 库）引入了“路由”，每条路由只在实测更快的行数区间替换原有 Kernel，其余情况仍然走 vLLM 原来的路径。

本文将先补充 GPU 的基础知识，从 CDNA4 的硬件特点解释为什么在 MI355X 上“按 Shape 特化 Kernel”的收益格外大；再以上面的 GEMM 为例，沿着源码看 amd-kernels 如何组织特化 Kernel、vLLM 如何按行数在它和原有路径之间做选择；最后以 MiniMax-M3.1-Flash 为例，看看单算子收益和端到端效果。本文分析的代码基于 vLLM Main [`afee139e11`](https://github.com/vllm-project/vllm/tree/afee139e11)、amd-kernels [`4e5d7fd`](https://github.com/Inferact/amd-kernels/tree/4e5d7fd)（即 vLLM 当前固定的版本），以及 MiniMax-M3.1-Flash 路由所在的 PR [#67850](https://github.com/vllm-project/vllm/pull/67850)（`9a0f730bd8`）。

## 二、前置知识：GPU 是怎么算矩阵乘法的

这一节面向没有写过 GPU Kernel 的读者，用尽量少的篇幅介绍后文要用到的硬件概念。如果你已经熟悉 AMD GPU 的硬件结构和 Kernel 编程，可以跳过本节，直接从第三节开始阅读。

### 2.1 硬件结构与存储层次

先认识几个最基本的名词：

- Kernel：在 GPU 上运行的一个函数。CPU 每发射（Launch）一次 Kernel，GPU 就启动成千上万个线程同时执行它，每个线程负责数据的一小部分；
- Wave：AMD GPU 把 64 个线程编成一组，组内线程在同一时刻执行同一条指令，相当于 NVIDIA 的 Warp。后文说“一个 Wave 发出一条指令”，就是这 64 个线程一起执行了它；
- Workgroup：若干个 Wave 组成一个 Workgroup（相当于 NVIDIA 的 Thread Block），它们运行在同一个 CU 上，可以通过 LDS 共享数据。

下图左侧是 MI355X 从大到小的硬件结构：8 个 XCD（计算芯粒），每个 XCD 有 32 个 CU（Compute Unit），每个 CU 又有 4 个 SIMD，Wave 就在 SIMD 上执行，每个 SIMD 还配有一个专门做矩阵乘法的矩阵单元。右侧是数据从显存到计算单元要经过的存储层次：

![图：MI355X 的硬件结构（左）与存储层次（右），越靠近计算单元的存储越快、越小](./images/gpu-arch.svg)

其中有三种存储需要特别了解：VGPR 是每个线程私有的向量寄存器，矩阵乘的操作数和累加结果都放在这里；SGPR 是整个 Wave 共享的标量寄存器，存放指针、循环计数、Kernel 参数这类对所有线程都相同的值；LDS 是每个 CU 上 160 KB 的片上共享内存（相当于 NVIDIA 的 Shared Memory），放什么由程序自己决定。规律很简单：越靠近计算单元的存储越快，但也越小。矩阵单元只能从寄存器里读操作数，因此一个高性能 Kernel 的大部分工作，就是把数据从 HBM 一级一级搬进寄存器，并且在搬运的同时不让矩阵单元闲着。

### 2.2 GEMM 是怎么分块计算的

GEMM（通用矩阵乘法）是大模型推理中最主要的计算，模型里的一个 Linear 层就是一次 `Y = X · Wᵀ`：`X [M, K]` 是激活，这一步的每个 Token 占一行；`W [N, K]` 是权重；`Y [M, N]` 是输出。以引言中的 GEMM 为例，`N = 1792`、`K = 5120` 是固定的，而 M 随每一步的 Batch 变化，本文说的“行数”指的就是 M。

如下图所示，GEMM 会把输出 Y 切成一块块的 Tile，每个 Workgroup 负责一块；算一块 Tile 时，再沿 K 方向切成若干个 K 步，每个 K 步依次做 ① 搬进 LDS、② 读进寄存器、③ 发出 MFMA 累加，这个循环叫主循环（Main Loop）。所有 K 步做完后，进入尾部（Epilogue），把结果转成 BF16 或量化后 ④ 写回显存。

![图：GEMM 的分块计算。左为输出 Tile 与沿 K 方向切分的 K 步，右为一个 Workgroup 内主循环与 Epilogue 的数据流](./images/gemm-tiling.svg)

值得注意的是，M 的大小会改变 GEMM 的瓶颈：Decode 时 M 只有十几行，时间主要花在把几 MB 的权重从 HBM 读进来（访存瓶颈）；M 变大到几百行以后，瓶颈逐渐转向矩阵单元的算力（计算瓶颈）。amd-kernels 的 [`mxfp8_n1792_k5120` README](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md) 就给出了两端的上限：16 行时受限于 HBM 带宽，768 行时受限于 FP8 MFMA 算力。瓶颈不同，最优实现自然也不同。

### 2.3 MFMA 与等待计数器

MFMA（Matrix Fused Multiply-Add）是 CDNA 架构的矩阵指令：一个 Wave 发出一条 MFMA，矩阵单元就算出一个小矩阵乘并累加到寄存器上。CDNA4 上一条 MFMA 的输出块最大只有 32×32，常用的是 16×16，而 NVIDIA SM100 的一条 `tcgen05.mma` 可以算到 256×256。NVIDIA 新架构上还有三个省事的硬件特性，CDNA4 都没有：TMA（专门搬数据的硬件单元，一条指令搬一整块 Tensor）、Warp Specialization（一部分 Warp 专门搬运、另一部分专门计算）和 TMEM（专门存放矩阵乘结果的独立存储）。因此在 CDNA4 上，一个 Wave 既要自己发 `buffer_load` 和 LDS Read 搬数据，又要自己发 MFMA 计算，各类指令怎么穿插基本只能靠手工控制。

另一个关键点是访存指令是异步的：Wave 发出 `buffer_load` 后不会停下来等，而是继续执行后面的指令，这样才能“边搬边算”。代价是使用数据之前，必须用 `s_waitcnt` 确认它已经到了，这依赖两个计数器：`vmcnt` 统计还没完成的显存读写，`lgkmcnt` 统计还没完成的 LDS 读写和标量读（`s_load`）。它们就像一张只记“还有几个快递没到”、却不记单号的清单，只能按发射顺序计数：

![图：vmcnt 按发射顺序计数，等一条 Load 就要把它之前的指令一起等完；lgkmcnt 中的 s_load 会乱序返回，只能等到 0](./images/waitcnt.svg)

也就是说，想等某一条 Load 回来，就必须把它之前发出的指令一起等完；而 `s_load` 会乱序返回，只要还有一条在路上，就只能写 `lgkmcnt(0)`，把所有 LDS Read 也一起卡住。

## 三、为什么要按 Shape 特化 Kernel

有了上面的前置知识，下面我们来看 CDNA4 上的 Kernel 调优到底在调什么，以及为什么它让“每个 Shape 一个 Kernel”变得划算。

### 3.1 指令交错：把搬运藏进 MFMA 下面

既然没有 TMA 和异步的矩阵乘，CDNA4 上大部分的性能调优，本质上就是在做指令级的交错排布。一条 FP8 MFMA 发出去之后，要在矩阵单元里执行 32 个时钟周期（Cycle），这段时间里同一个 Wave 可以继续发搬运指令（Co-issue）。因此，最理想的排法是每条 MFMA 后面只跟一条搬运指令，把搬运开销完全藏进 MFMA 的执行时间里。下图是 amd-kernels 中 GEMM 的两个真实例子（排布为示意，周期为实测值）：

![图：同样的指令，不同的排布。左为 GEMM 主循环从 Ping-pong 改为环形缓冲，右为 BF16 GEMM 尾部把 Store 与最后几条 MFMA 重叠](./images/mfma-schedule.svg)

- 主循环（左）：原来用两块缓冲区做 Ping-pong，预取指令全堆在每块开头，还要先用 `vmcnt(0)` 把上一轮的 Load 全部等完，矩阵单元因此空转；改成环形缓冲、提前 3 个 K 步预取后，搬运被拆散到每条 MFMA 后面，从 62.3 降到 37.6 Cycle/MFMA，离 32 的理论下限已经不远；
- 尾部（右）：原来等最后两个 K 步的 MFMA 全部算完，再集中写出 48 个 Store；改成每算完一个 16 行的块就立刻写出后，45 个 Store 藏进了 MFMA 下面，总周期减少 17%，结果逐位一致。

### 3.2 Hazard 与参数 Preload

除了指令排布，还有两个硬件细节值得了解，如下图所示：

![图：左为指令 Hazard，MFMA 的结果写回之前去读会读到旧值；右为参数 Preload，参数提前放进 SGPR 后 Kernel 一启动就能发数据加载](./images/hazard-preload.svg)

第一个是指令 Hazard（冒险）。一条 MFMA 要过几十个 Cycle 才会把结果写回寄存器，而 AMD 硬件不会在所有这类依赖上自动停下来等，需要编译器在两条指令之间隔出足够多的指令（不够时用 `s_nop` 补齐），否则读到的就是旧值。类似的情况还有 VALU 刚写完的寄存器马上被 MFMA 读、写完 `m0` 马上发 LDS DMA、MFMA 还在读累加输入时寄存器就被改写等。正常编译时，LLVM 后端会自动补齐这些间隔，但它无法完整分析 Inline Asm（内联汇编）里的指令，因此 Kernel 中一旦混入 Inline Asm，这些间隔就要自己负责。

第二个是参数 Preload。Kernel 参数原本放在显存里，Kernel 开头要用 `s_load` 读进 SGPR，这会碰上上一节说的 `lgkmcnt` 问题，在第一条数据加载发出之前白白多等一次访存往返。gfx950 支持在启动前把参数直接预装进 User SGPR（见 [LLVM AMDGPU 文档](https://llvm.org/docs/AMDGPUUsage.html#preloaded-kernel-arguments)），但最多只有 16 个，而一个 64 位指针就要占 2 个。按 Shape 特化正好可以缓解这个问题：N、K、Stride 这些加载时就已知的量都写成编译期常量，运行时只剩几个指针和行数。以 amd-kernels 中的 `activation/clamp_silu_mul_mxfp8_i2304/kernel.py` 为例：

```python
I = 2304  # 中间维度写死在 Shape Package 里
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}

@flyc.jit
def launch_clamp_silu_mul_mxfp8(arg_x: fx.Int64, arg_codes: fx.Int64, arg_scale: fx.Int64,
                                i32_m: fx.Int32, i32_sx: fx.Int32, i32_limit: fx.Int32, stream: fx.Stream):
    ...
```

运行时参数只有 3 个指针和 3 个 `int32`，一共 9 个 SGPR，可以全部 Preload；编译期常量还能让编译器提前算好地址、彻底展开循环。

### 3.3 每个 Shape 一个 Kernel

最优的指令排布会随矩阵尺寸和 Tile 大小而变化，在通用 Kernel 里做这类底层调度，改一处很容易误伤其他 Shape，最后代码里堆满各种 Flag 分支；而按 Shape 拆开后，每个 Shape 单独一份代码，就可以放开手脚做激进的调度。**在 CDNA4 上，性能调优的核心是指令排布，而最优排布因 Shape 而异，所以与其维护一份通用 Kernel，不如为每个 Shape 写一个特化 Kernel。**

即使是同一个 Shape，最优实现也会随行数 M 而变。以一个 N = 2048+128、K = 7168 的 MXFP8 GEMM 为例：M 很小时，操作数直接从显存读进寄存器，因为先过一遍 LDS 反而是纯开销；M 变大以后，再切到 4 个 Wave 各算一个象限、操作数放进 LDS 复用的实现。从 M = 1 到 32768，这一个 Shape 就切换了 7 种主循环与尾部的组合，每个分界点都是实测出来的：比如为 M = 129～256 换上专用主循环后，M = 129 从 27.9 µs 降到了 16.2 µs；而能加速 Decode 的更深预取，用在 Prefill 上反而会慢 1%～19%。也就是说，一个快的 Kernel 除了实现本身，还需要一张“在什么行数下用哪个实现，以及什么时候干脆不用”的表。

## 四、amd-kernels 的源码组织

### 4.1 规则与 Op Entry

为了让大量特化 Kernel 保持可控，amd-kernels 的 [README](https://github.com/Inferact/amd-kernels/blob/4e5d7fd/README.md) 定了几条规则：只支持 gfx950、只用 FlyDSL 编写；每个算子有一个 Torch Reference 作为正确性标准；允许每个 Shape 单独一个 Kernel，目录名同时写明计算和 Shape（如 `mxfp8_n1792_k5120`）；所有变体在服务前编译完成；不对输出做 Atomic Add，保证结果逐位可复现。

vLLM 从不直接 Import 某个 Kernel，而是通过 Op Entry 访问（规范见 [`docs/op_entries.md`](https://github.com/Inferact/amd-kernels/blob/4e5d7fd/docs/op_entries.md)）。它分为 Category（如 `amd_kernels.gemm`，只做 Re-export）、Family（如 `mxfp8_common`，持有 Op Entry 函数和 Shape → Package 的映射）和 Shape Package（某个 Shape 的 Kernel 与行表）三层，对调用方提供两个接口：

- `prepare_<op>(...)`：加载期把权重转换成 Kernel 需要的布局，并编译所有可能用到的变体，返回一个 Handle，或者返回无法服务的原因；
- `<op>_blocker(...)`：运行时、调用之前询问“这次调用能不能交给我”。它只读 Shape、Dtype 等 Host 端元数据，不会引入 GPU 同步，在 CUDA Graph Capture 期间也可以安全调用；只有能处理这次调用、**且**在这个行数下实测比 vLLM 原有路径更快时才返回 `None`，否则返回原因。

下图以 DeepSeek-V4.1-Flash 的 `wq_a + wkv` GEMM 为例，展示了 vLLM 调用 amd-kernels 的完整链路：

![图：vLLM 通过 Op Entry 调用 amd-kernels 的分层结构，以 DeepSeek-V4.1-Flash 的 fused wq_a + wkv GEMM 为例](./images/amd-kernels-layers.svg)

### 4.2 一个 GEMM 的完整链路：`mxfp8_n1792_k5120`

DeepSeek-V4.1-Flash 把 `wq_a` 和 `wkv` 两个投影合并成了一个 `fused_wqa_wkv`，权重为 MXFP8 的 `[1792, 5120]`。加载期，vLLM 调用 `prepare_mxfp8_linear()`，它检查 `(N, K)` 是否有调优过的 Shape Package，把权重重排成 Kernel 读取的布局，编译 1～1024 行可能用到的变体，返回一个 `Mxfp8Linear` Handle。

运行时，Handle 的 `blocker()` 会通过注册表 `_SHAPE_HOSTS` 找到 `(1792, 5120)` 对应的 Shape Package，再调用它的 `covers(m)` 查询行表 `LINEAR`（`amd_kernels/gemm/mxfp8_n1792_k5120/kernel.py`，省略了 `config`）：

```python
# (kind, rows <=, serves, config)
LINEAR = (
    ("fq", 16, True, ...),       # GEMM 在寄存器里顺手量化激活，一次 Launch
    ("fq", 32, True, ...),
    ("common", 64, True, ...),   # 先单独量化，再调用 mxfp8_common 的 Decode GEMM
    ("common", 128, True, ...),
    ("common", 192, True, ...),
    ("common", 256, True, ...),
    ("common", 384, False, ...),
    ("common", 512, True, ...),
    ("common", 768, False, ...),
)
```

每一行都是一次参数 Sweep（Tile、Split-K 等）在 Graph Replay 下的最优结果：`rows <=` 表示这一档覆盖到多少行，`kind` 决定用哪种实现，`serves` 表示这一档在 Benchmark 中是否比 vLLM 原有路径快。Blocker 放行之后，调用会按这一档的 `kind` 和 `config` 分发到具体的 Kernel；而 384 和 768 这两档为 `False`，Blocker 会直接拒绝，调用方回到原有路径。下图是这个 GEMM 和 Sparse MLA Decode 的单算子延迟（单张 MI355X，Graph Replay，数据来自 amd-kernels 的 [Sparse MLA](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/README.md#performance) 和 [Q/KV 投影](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md#performance) README）：

![图：DeepSeek-V4.1-Flash 两个算子在不同行数下的延迟对比，左为 Sparse MLA Decode，右为 fused wq_a + wkv GEMM](./images/kernel-shape.svg)

Sparse MLA 的 FlyDSL Kernel 顺带融合了逆 RoPE 和 MXFP8 输出量化，在所有行数下都更快；而这个 GEMM 到了 768 行就输给了原有路径，384 行也只快约 2%，所以都交回原有路径。值得注意的是，这张表放在 amd-kernels 里，vLLM 侧不保存副本：Kernel 重新调优之后，vLLM 只需更新 amd-kernels 的版本。

### 4.3 Warm-up：服务开始前编译所有变体

FlyDSL Kernel 是 JIT 编译的，如果某个变体第一次被调用时才编译，碰到的那个请求延迟就会直接飙升。因此 amd-kernels 中每个 Entry 都通过 `amd_kernels/warm_up.py` 的 `@entry(...)` 注册自己会用到的行数（如上面行表中的 16～768），第一次调用时用多个进程并行地把这些变体全部编译好；调用方完成 Warm-up 后，`compile_watch.py` 会对之后发生的任何编译打出带调用位置的 Warning，用来发现漏掉的变体。

## 五、vLLM 侧的路由机制

下面来看 vLLM 这一侧。在 vLLM 中，选择以**路由**（Route）为单位进行：一条路由是模型某个调用点上的一个具名选择，可以替换一个算子，也可以替换一串算子。本节以 Main 上 DeepSeek-V4.1-Flash 的实现为例。

### 5.1 配置与路由声明

路由的开关是 `KernelConfig` 下的 `AmdKernelsConfig`（`vllm/config/kernel.py`），最常用的是 `enabled`（默认 `True`）和按名字关闭个别路由的 `disabled_routes`，通过 `--kernel-config '{"amd_kernels": {...}}'` 传入。每个模型再用 `AmdKernelsRoutes` 声明自己有哪些路由、路由之间有什么依赖（`vllm/models/deepseek_v41/amd/akr_routes.py`，节选）：

```python
ROUTES = AmdKernelsRoutes(
    "deepseek_v41",
    ("rope_insert", "norm_dual", "compressor", "kv_score", "dense_gemm", "wq_b", ...),
    needs={
        "wq_b": ("norm_dual",),  # wq_b 读的是 norm_dual 写出的 MXFP8 行
        "wo_b": ("wo_a",),
        ...
    },
)
```

`needs` 描述的是数据格式上的依赖：如果 `norm_dual` 被关闭，`wq_b` 也就没有输入可用。`AmdKernelsRoutes.resolve()` 在构建模型时算出本进程启用的路由：先去掉被关闭的路由，再反复剔除前置路由不在集合中的路由，直到集合不再变化。路由只在 ROCm gfx950 上且 `amd_kernels` 可以 Import 时才会启用，因此其他平台完全不受影响。

### 5.2 调用点：显式分支

路由不会 Monkey Patch 任何模块，每个调用点都显式地写出分支。还是以 `wq_a + wkv` GEMM 为例，它对应 `dense_gemm` 路由（`vllm/models/deepseek_v41/amd/rocm.py`）：

```python
def _fused_wqa_wkv_gemm(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.akr is not None:
        # amd_kernels route `dense_gemm` (gemm.mxfp8_linear)
        out = akr_attn.dense_gemm(self, hidden_states)
        if out is not None:
            return out
    ...  # vLLM 原有路径
```

`akr_attn.dense_gemm()` 取出加载期准备好的 Handle，交给 `linear_call()` 依次检查两件事：`decode_rows(m)` 要求 `1 <= m <= 1024`，即只服务 Decode 尺寸的 Step；`gemm.blocker(x)` 就是 4.2 节的行表查询。任何一项不满足就返回 `None`，调用方回到原有路径。这里的 `m` 是 Padding 之后的静态行数，因此同一个 CUDA Graph 每次 Replay 都会走同一个分支。

### 5.3 集合通信路由与加载期处理

大多数路由只影响本卡的计算，各个 DP Rank 可以各自决定。但 `fused_ep8` 把 Token Dispatch、两个 Routed Expert GEMM 和 Combine 合并成了一次 Launch，包含跨 8 张卡的通信，如果一部分 Rank 走它、另一部分走 MegaMoE，集合通信就会对不上。因此它按 DP 组内**最大**的行数做决定：`dp_max_tokens()` 从 Forward Context 中读取本步各 Rank 的 Token 数（本来就在 CPU 上，不引入 GPU 同步），只要有一个 Rank 超过 1024 行，整个 DP 组就一起走原有路径。

其余在运行时决定不安全的事情，都放到加载期处理：

- Prepare：`akr_hooks.run_post_load()` 按依赖顺序调用各路由的 `prepare_<op>()`，如 `dense_gemm` 会调用 4.2 节的 `prepare_mxfp8_linear()`；
- 失败降级：Prepare 返回原因或抛出异常时，`ROUTES.fail()` 会在整个进程内关闭该路由及依赖它的路由，并打印一次 Warning；
- 预热：Prefill 尺寸的变体原本会在服务中首次 Launch 时才被 Trace（每个 0.3～7 s），由于 DP Rank 步调一致，一个 Rank 卡住，所有 Rank 都要等，新启动的 DEP8 服务前五分钟累计有 289 Rank·秒花在了这上面。`prefill_warmup()` 在 Graph Capture 之前把这些变体提前编译好，代价是启动时间增加约 90 s。

把上面几步串起来，一条路由从加载到每一步的判定过程如下图所示：

![图：一条路由在加载期（解析、Prepare、失败降级、预热）和每一步（路由开启、行数、DP 组最大行数、Blocker）的判定流程](./images/amd-kernels-route.svg)

## 六、MiniMax-M3.1-Flash：10 条路由与单算子收益

下面换到 MiniMax-M3.1-Flash，看看这套机制在另一个模型上的效果。它在 4 张 MI355X 上以 TP4 部署 MXFP4 Checkpoint，10 条路由由 #67850 添加，这个 PR 尚未合入 Main，但已经随 `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1` 镜像发布。下图按模块对这些路由做了分组，并标出了每条路由替换的内容和前置依赖：

![图：MiniMax-M3.1-Flash TP4 的 10 条 amd-kernels 路由，按 Attention、MoE 与 Norm、DSpark Draft 与采样分组，标注了替换内容和前置依赖](./images/minimax-routes.svg)

和 DeepSeek-V4.1-Flash 相比，MiniMax-M3.1-Flash 的路由粒度更粗：一条 `moe` 路由就覆盖了整个 MoE Block，`qkv` 也覆盖了从投影到 KV 写入的一整串算子。融合的好处在单算子层面非常直接，下表是各路由相对 vLLM 原有路径的加速比（单算子 Benchmark，不是端到端吞吐）：

| 路由 | 一个 Kernel 中完成的计算 | 相对原有路径的加速比 |
| --- | --- | --- |
| `moe` | Routed Experts + Shared Expert | Decode 1.28～1.45×，Prefill 1.39～2.04× |
| `qkv` | QKV GEMM + Norm + RoPE + KV 写入 | 8 / 256 / 1024 行分别为 1.11× / 1.25× / 1.21× |
| `attention` | Sparse Attention Decode，1～128 个请求 | 1.37～1.82× |
| `indexer` | Decode 打分 + Top-16 | 32K 上下文 1.27～1.41×，192K 上下文 1.32～1.37× |
| `norm` | TP4 All-Reduce + Residual Add + RMSNorm | 8 行 1.33×；MoE Block 之后 8 行 1.91× |
| `sp_prefill` | Prefill 中 MoE 尾部求和 + Reduce-Scatter + Norm | 4096 Token 1.39×，32768 Token 1.42× |

## 七、AgentX 端到端效果

单算子快了多少，并不等于用户能感受到多少，端到端收益还取决于负载实际走到了哪些路由，以及其他部分各占多少时间。我们用 SemiAnalysis [InferenceX](https://inferencex.semianalysis.com/) 公开的 AgentX CI 结果来看 MiniMax-M3.1-Flash 开启 amd-kernels 前后的变化。AgentX 回放的是真实 Coding Agent 的多轮会话，比固定输入输出长度的压测更接近真实的 Agent 流量。InferenceX 中 MiniMax-M3.1-Flash 从 [#5035](https://github.com/SemiAnalysisAI/InferenceX/pull/5035) 开始使用 amd-kernels，我们取它和前一次的 [#4866](https://github.com/SemiAnalysisAI/InferenceX/pull/4866) 对比：

| | Before：#4866 | After：#5035 |
| --- | --- | --- |
| CI Run | [42224368840](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42224368840) | [43171131215](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43171131215) |
| 镜像 | `nightly-4fab5a07`（vLLM Nightly，不含 amd-kernels） | `minimax-m31-flash-75bc8cf1`（同一 vLLM 提交 + MiniMax-M3.1 ROCm 服务栈 + amd-kernels） |
| 路由 | 无 | 10 条全部开启 |
| 部署 | TP4，c1～c64 | TP4，c1～c64 |

![图：MiniMax-M3.1-Flash 在 MI355X 上的 AgentX 曲线，蓝色为 #4866（无 amd-kernels），红色为 #5035（10 条路由全开），After 曲线在每个并发下都位于右上方](./images/minimax-agentx.svg)

上图横轴是 P90 Interactivity（`1 / P90 ITL`，tok/s/user），纵轴是每 GPU 的总吞吐，每个点是一次 3600 s 的 AgentX 运行。可以看到：

- **After 曲线在每个并发下都位于 Before 的右上方，而且并发越高，收益越大**；
- c16、c32、c64 的 P90 Interactivity 分别从 204.5、133.9、59.7 提升到 371.7、248.8、114.7 tok/s/user，提升 82%～92%，每 GPU 总吞吐同时提升 3.5%、9.3% 和 24.7%；
- 低并发下，c2～c8 的 P90 Interactivity 提升 35%～66%，c1 只提升约 5%。

需要说明的是，这个对比并不是只改了路由：#5035 还同时调整了 Recipe（改用 NVFP4 KV Cache 并开启 DBO、c32 改用 CPU KV Cache 分层、开启 Batch-Sharded Sampling 等），因此上面的提升是镜像、路由和 Recipe 共同作用的结果。精度方面，两次 Run 的 GSM8K（1319 题，Strict Match）都在 0.96 左右（Before c64 为 0.9598 ± 0.0054，After c64 为 0.9636 ± 0.0052），处于同一误差范围内。

## 八、如何使用

使用包含 #69415 的 ROCm vLLM 构建即可，`docker/Dockerfile.rocm` 会安装经过验证的 amd-kernels 版本（Main 上目前为 `v20261215.01+4e5d7fd`）。在设置 `VLLM_ROCM_USE_AITER=1` 且 `amd_kernels` 可以 Import 的情况下，路由默认全部开启，启动日志会列出启用的路由，并可以通过 `--kernel-config` 整体或逐条开关：

```bash
# 只用 vLLM 原有 Kernel，比如用来做对照实验
--kernel-config '{"amd_kernels": {"enabled": false}}'

# 关闭部分路由；前置路由被关闭的路由也会一起关闭
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8", "lm_head"]}}'
```

MiniMax-M3.1-Flash 在 `minimax-m31-flash-75bc8cf1` 镜像中使用相同的开关。路由的单元测试也已经由 [#72408](https://github.com/vllm-project/vllm/pull/72408) 加入了 ROCm CI。

## 九、总结

本文从 CDNA4 的硬件特点出发，梳理了 vLLM 在 MI355X 上按 Shape 和行数选择 Kernel 的整套机制。在没有 TMA、Warp Specialization 和 TMEM 的 CDNA4 上，性能调优的核心是 MFMA 与搬运指令的交错排布，加上顺序计数的等待机制、指令 Hazard 和参数 Preload 这些细节，最优实现会随 Shape 和行数而变，这正是 amd-kernels “每个 Shape 一个 Kernel”的出发点。实现上，amd-kernels 用 Op Entry 和行表回答“能不能服务、在哪些行数下更快”；vLLM 则用路由在调用点显式分支，对集合通信路由按 DP 组的最大行数统一决策，并把 Prepare、失败降级和预热都放在加载期完成。**一个快的 Kernel 只是一半，另一半是一张实测出来的“什么时候用它”的表。**

在 InferenceX AgentX 上，MiniMax-M3.1-Flash 换上开启 10 条路由的镜像后，c16～c64 的 P90 Interactivity 提升了 82%～92%，不过这一结果同时包含了 Recipe 的调整。关于每个 FlyDSL Kernel 的具体实现，感兴趣的读者可以从 amd-kernels 中各个 Shape Package 的 README 和行表读起。

> 🤖 本文由我的 [`vllm-technical-blog-writer`](https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer) Skill 生成初稿，再由我微调完成。

## 十、参考资料

- vLLM PR #69415（amd-kernels 集成与 DeepSeek-V4.1-Flash DEP8 路由）：[vllm-project/vllm#69415](https://github.com/vllm-project/vllm/pull/69415)
- vLLM 文档：[amd_kernels routes on ROCm (DeepSeek-V4.1-Flash)](https://docs.vllm.ai/en/latest/features/amd_kernels/)
- vLLM PR #67850（MiniMax-M3.1-Flash 路由）：[vllm-project/vllm#67850](https://github.com/vllm-project/vllm/pull/67850)
- vLLM PR #72408（路由测试加入 CI）：[vllm-project/vllm#72408](https://github.com/vllm-project/vllm/pull/72408)
- amd-kernels 仓库：[Inferact/amd-kernels](https://github.com/Inferact/amd-kernels)
- amd-kernels Op Entry 规范：[docs/op_entries.md](https://github.com/Inferact/amd-kernels/blob/4e5d7fd/docs/op_entries.md)
- amd-kernels `mxfp8_n1792_k5120` Shape Package：[amd_kernels/gemm/mxfp8_n1792_k5120](https://github.com/Inferact/amd-kernels/tree/4e5d7fd/amd_kernels/gemm/mxfp8_n1792_k5120)
- FlyDSL：[ROCm/FlyDSL](https://github.com/ROCm/FlyDSL)
- AMD CDNA 4 白皮书：[AMD CDNA 4 Architecture Whitepaper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)
- LLVM AMDGPU 文档：[Preloaded Kernel Arguments](https://llvm.org/docs/AMDGPUUsage.html#preloaded-kernel-arguments)
- InferenceX PR #4866（Before 曲线）：[SemiAnalysisAI/InferenceX#4866](https://github.com/SemiAnalysisAI/InferenceX/pull/4866)
- InferenceX PR #5035（amd-kernels 开始启用）：[SemiAnalysisAI/InferenceX#5035](https://github.com/SemiAnalysisAI/InferenceX/pull/5035)
- InferenceX：[SemiAnalysis InferenceX](https://inferencex.semianalysis.com/)
