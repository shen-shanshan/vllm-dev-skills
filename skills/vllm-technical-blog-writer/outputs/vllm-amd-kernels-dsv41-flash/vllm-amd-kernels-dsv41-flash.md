# vLLM × AMD-Kernels｜解锁 MI355X GPUs 的极致性能

## 一、引言

在 AMD Instinct MI355X 上用 DEP8（8 卡 Data Parallel Attention + Expert Parallel）部署 DeepSeek-V4.1-Flash 时，同一张卡这一步可能只处理 16 行 Token，下一步就变成了几百行。权重没有变，但同一个算子最快的实现却会随行数变化：以 `wq_a` + `wkv` 融合投影为例，16 行时 amd-kernels 中调优过的 FlyDSL Kernel 更快，到了 768 行反而是 AITER 原有的 GEMM 更快。因此，推理引擎需要在服务过程中，按每一步的实际 Shape 为每个算子挑选更快的那个 Kernel。

vLLM PR [#69415](https://github.com/vllm-project/vllm/pull/69415) 把这件事做进了上游：它通过 [amd-kernels](https://github.com/Inferact/amd-kernels)（Inferact 与 AMD 在 [AITER](https://github.com/ROCm/aiter) 之上共建的 FlyDSL Kernel 库）为 DeepSeek-V4.1-Flash 的 DEP8 路径接入了 21 条“路由”，每条路由只在实测更快的行数区间替换原生 Kernel，其余情况仍然走原来的路径。

本文将以 DeepSeek-V4.1-Flash 为例，先介绍 amd-kernels 是什么、vLLM 如何通过 Op Entry 调用它，再结合源码梳理路由机制的配置、调用点分支、集合通信路由和加载期处理，最后展示这 21 条路由以及 InferenceX AgentX 上开启 amd-kernels 前后的性能变化。本文分析的代码基于 vLLM Main [`88fadd431e`](https://github.com/vllm-project/vllm/tree/88fadd431ee83eab06ac8854915b221bbcb10562)。

## 二、amd-kernels 是什么

### 2.1 为什么需要一个暂存库

新模型的 Day-0 支持往往需要针对它的 Shape、数据类型和算子融合写新的 Kernel，而这些改动合入 AITER 需要时间。amd-kernels 就是这些 Kernel 的“暂存区”：其中大多是针对新模型改写过的 AITER Kernel，每个都注明了来自 AITER 的哪个文件或 PR；等价的实现合入 AITER 之后，vLLM 改为直接调用 AITER，amd-kernels 中的副本随即删除。

为了让这个库保持精简、可控，它的 [README](https://github.com/Inferact/amd-kernels/blob/ce97074/README.md) 定了几条规则：

- 只支持 gfx950（MI355X、MI350X），只用 [FlyDSL](https://github.com/ROCm/FlyDSL) 编写；
- 每个算子有一个 Torch Reference 实现，作为正确性的标准；
- 允许每个 Shape 单独一个 Kernel，以便把每个 Shape 调到极限；
- 所有 Kernel 变体在开始服务之前编译完成；
- 不对输出做 Atomic Add，保证结果可以逐位复现。

### 2.2 Op Entry：vLLM 如何调用一个 Kernel

vLLM 从不直接 Import 某个 Kernel。自 [amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18) 起，所有 Kernel 都通过 Op Entry 访问（规范见 [`docs/op_entries.md`](https://github.com/Inferact/amd-kernels/blob/main/docs/op_entries.md)），它分为三层：

- Category：如 `amd_kernels.gemm`，只负责 Re-export，调用方只 Import 这一层；
- Family：如 `gemm/mxfp8_common`，持有 Op Entry 函数、`Routes` 表（Shape Key → Shape Package）和 `Rows`（实测比调用方原生路径更快的行数区间）；
- Shape Package：如 `gemm/mxfp8_n1792_k5120`，即某一个 Shape 的 FlyDSL Kernel，第一次用到对应 Key 时才会被 Import。

![图：vLLM 通过 Op Entry 调用 amd-kernels 的分层结构，以及 Kernel 从 AITER 到 amd-kernels 再回到 AITER 的生命周期](./images/amd-kernels-layers.svg)

对调用方来说，一个 Op Entry 主要回答两个问题：

- `<op>_blocker(...)`：在运行时、调用 `<op>` 之前询问“这次调用能不能交给我”。它与 `<op>` 的参数完全相同，只读 Shape、Dtype、Stride 等 Host 端元数据，因此不会引入 GPU 同步，在 CUDA Graph Capture 期间调用也是安全的。只有当某个 Shape Package 能处理这次调用、**且**在这个行数下实测比原生路径更快时，它才返回 `None`，否则返回一个原因字符串；
- `prepare_<op>(...)`：在加载期把权重从 Checkpoint 布局转换成 Kernel 需要的布局，构建 Workspace 和通信器，并编译所有可能用到的变体，返回一个 `Prepared` Handle，或者返回无法服务的原因。

以 MXFP8 线性层为例，对应的三个入口分别是 `prepare_mxfp8_linear()`、`mxfp8_linear_blocker()` 和 `mxfp8_linear()`，`Routes` 表中目前登记了 23 个 Shape Package。值得注意的是，“在哪些行数下更快”这张表放在 amd-kernels 的 `Rows` 里，vLLM 侧不需要保存一份副本：Kernel 重新调优之后，只需在 vLLM 中更新 amd-kernels 的版本即可。

## 三、为什么要按行数选择 Kernel

在了解了 amd-kernels 的调用方式之后，让我们先来看两个 DeepSeek-V4.1 Attention 中的算子，直观感受一下“更快的 Kernel 取决于 Batch”这件事。下图数据来自 amd-kernels 的 [Sparse MLA](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/README.md#performance) 和 [Q/KV 投影](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md#performance) 两个 README，是单张 MI355X 上 Graph Replay 的单算子延迟，而不是端到端吞吐。

![图：DeepSeek-V4.1-Flash 两个算子在不同行数下的延迟对比，左为 Sparse MLA Decode，右为 wq_a + wkv 融合投影](./images/kernel-shape.svg)

- Sparse MLA Decode（左）：FlyDSL Kernel 把逆 RoPE 和 MXFP8 输出量化融合进了 Attention Kernel。对比的原生路径是 AITER Triton Sparse MLA 加上单独的 Cast 和量化，64 行时延迟从 20.7 µs 降到 14.6 µs，约降低 29%，且在 16～768 行的所有测量点上都更快；
- `wq_a` + `wkv` 融合投影（右）：对比的原生路径是 vLLM Triton 量化加 AITER 0.1.29 的 Block-Scaled GEMM。16 行时 FlyDSL 更快（7.01 µs → 5.78 µs），但到了 768 行，FlyDSL 需要 22.53 µs，AITER 只要 20.71 µs，所以这个 Entry 的 Blocker 会把 768 行的调用交还给 AITER。

也就是说，一个快的 Kernel 除了实现本身，还需要一条“什么时候用它”的分发规则，而这条规则就是 Blocker 背后的行数区间。

## 四、vLLM 中的路由机制

在 vLLM 中，这种选择以**路由**（Route）为单位进行：一条路由是模型某个调用点上的一个具名选择，它可以替换一个算子，也可以替换一串算子。下面按“配置 → 声明 → 调用 → 集合通信 → 加载期”的顺序，看看 #69415 是如何实现路由机制的。

### 4.1 配置入口：`KernelConfig.amd_kernels`

路由的开关挂在 `KernelConfig` 下，由 `AmdKernelsConfig` 定义（`vllm/config/kernel.py`）：

```python
class AmdKernelsConfig:
    enabled: bool = True
    serving_transient_gib: float | None = Field(default=None, ge=0)
    disabled_routes: list[str] = Field(default_factory=list)
    indexer_max_ctx: int = 0
    prefill_warmup: bool = True
```

其中最常用的是前两个开关：`enabled` 默认为 `True`，`disabled_routes` 用于按名字关闭个别路由。它们通过 `--kernel-config '{"amd_kernels": {...}}'` 传入。另外几个字段与 DeepSeek-V4.1 的具体路由有关：`serving_transient_gib` 为路由运行时的额外显存增长预留空间（在关闭 Extensible KV Cache 时生效），`indexer_max_ctx` 限定 `indexer` 路由的最长行，`prefill_warmup` 控制下文 4.5 节介绍的预热。

### 4.2 声明与解析路由：`AmdKernelsRoutes`

每个模型通过 `AmdKernelsRoutes` 一次性声明自己有哪些路由、路由之间有什么依赖。DeepSeek-V4.1 的声明位于 `vllm/models/deepseek_v41/amd/akr_routes.py`（节选）：

```python
ROUTES = AmdKernelsRoutes(
    "deepseek_v41",
    ("rope_insert", "norm_dual", "compressor", "kv_score", "dense_gemm", "wq_b", ...),
    needs={
        "mhc_wo_b": ("mhc_seam", "wo_a"),
        "mhc_ffn": ("mhc_seam", "shared_expert"),
        "wq_b": ("norm_dual",),  # wq_b 读的是 norm_dual 写出的 MXFP8 行
        "wo_b": ("wo_a",),
    },
    serving_transient_gib=20.0,
)
```

`needs` 描述的是数据格式上的依赖：如 `wq_b` 消费的是 `norm_dual` 输出的 MXFP8 激活，如果 `norm_dual` 被关闭，`wq_b` 也就没有输入可用。`AmdKernelsRoutes.resolve()`（`vllm/model_executor/amd_kernels_routes.py`）在第一次构建模型时，根据开关和平台算出本进程启用的路由集合：

```python
def resolve(self, enabled, disabled, available) -> frozenset[str]:
    if not enabled or not available:
        return frozenset()
    on = set(self.names) - set(disabled)
    changed = True
    while changed:
        changed = False
        for route in list(on):
            if not set(self.needs.get(route, ())) <= on:
                on.discard(route)
                changed = True
    return frozenset(on)
```

这里有两点值得注意：

- `available()` 只有在 ROCm gfx950 上且 `amd_kernels` 可以 Import 时才为真，因此其他 GPU、其他模型以及未安装 amd-kernels 的环境完全不受影响；
- 依赖关系会传递：不断剔除“前置路由不在集合中”的路由，直到集合不再变化。

解析结果会打印在启动日志中（`amd_kernels routes (deepseek_v41): ...`），方便确认哪些路由处于启用状态。

### 4.3 调用点：显式分支

路由不会 Monkey Patch 任何模块，每个调用点都显式地写出分支，并在注释中标明路由名和对应的 amd-kernels Entry。以 Attention 的 `wq_b` 投影为例（`vllm/models/deepseek_v41/amd/rocm.py`）：

```python
def _wq_b_proj(self, qr, qr_scale=None):
    if self.akr is not None:
        # amd_kernels route `wq_b` (gemm.mxfp8_linear)
        q = akr_attn.wq_b(self, qr)
        if q is not None:
            return q
    return super()._wq_b_proj(qr, qr_scale)
```

`akr_attn.wq_b()` 最终会走到 `akr_routes.py` 中的 `linear_call()`，它依次检查行数和 Blocker：

```python
def linear_call(gemm, x) -> torch.Tensor | None:
    if isinstance(x, QuantizedActivation):
        if len(x.orig_shape) != 2 or not decode_rows(x.data.shape[0]):
            return None
        if not covered(gemm.op, gemm.blocker(x.data, x.scale)):
            return None
        return gemm(x.data, x.scale)
    ...
```

- `decode_rows(m)` 要求 `1 <= m <= MAX_ROWS`（`MAX_ROWS = 1024`），即路由只服务 Decode 尺寸的 Step，Prefill 尺寸的 Step 一律走原生 Kernel，因为这些路由是在 CUDA Graph 捕获的 Decode 尺寸上测出来的；
- `covered()` 在 Blocker 返回原因时只打印一次日志，然后返回 `False`，调用方随即回到原生路径。

这里的行数 `m` 是一次调用 Padding 之后的静态 Token 行数，而不是请求并发数。因此，同一个捕获的 CUDA Graph 每次 Replay 都会走同一个分支，仅凭并发数也无法判断某一步用了哪条路由。

### 4.4 集合通信路由：`fused_ep8` 与 `dp_max_tokens`

大多数路由只影响本卡的计算，各个 DP Rank 可以各自决定。但 `fused_ep8` 不一样：它把 Token Dispatch、两个 Routed Expert GEMM 和 Combine 合并成一次 Launch，其中包含跨 8 张卡的通信。如果一部分 Rank 走 `fused_ep8`，另一部分走 MegaMoE，集合通信就会对不上。

因此，`fused_ep8` 按 DP 组内**最大**的行数做决定（`vllm/models/deepseek_v41/amd/akr_experts.py`）：

```python
def serves(experts, m: int) -> bool:
    return (
        getattr(experts, "akr", None) is not None
        and decode_rows(m)
        and dp_max_tokens(m) <= MAX_ROWS
    )
```

`dp_max_tokens()` 从 Forward Context 的 `dp_metadata.num_tokens_across_dp_cpu` 中读取本步各 Rank 的 Token 数并取最大值。这个值本来就在 CPU 上，读取它不会引入额外的 GPU 同步。只要有一个 Rank 超过 1024 行，整个 DP 组就一起走原有的 MegaMoE 路径。

### 4.5 加载期：Prepare、失败降级与 Warm-up

所有在运行时决定不安全的事情，都放到加载期处理。模型加载完成后，`akr_hooks.run_post_load()` 按依赖顺序调用各路由模块的 `post_load`，在其中调用 `prepare_<op>()`：

```python
for load, routes in steps:
    if not any(ROUTES.on(r) for r in routes):
        continue
    try:
        load(model, draft)
    except Exception as e:
        logger.exception("amd_kernels post_load of %s failed", routes)
        for r in routes:
            ROUTES.fail(r, f"post_load: {type(e).__name__}: {e}")
```

- `prepare_<op>()` 返回原因或者抛出异常时，`ROUTES.fail()` 会把该路由在整个进程内关闭，依赖它的路由也随之关闭，并打印一次 Warning，之后这些调用点都走原生路径；
- `fail()` 只允许在加载期调用：CUDA Graph 一旦捕获，分支就固定了，运行中再关闭路由没有意义。

最后一步是预热。FlyDSL 0.5 在查找磁盘缓存之前会先 Trace Kernel 变体，因此每个变体在进程中第一次 Launch 要花 0.3～7 s。启动时只运行了 Decode 尺寸的 Graph Capture 和一次 Profile Step，Prefill 尺寸才会用到的变体会在服务过程中才被 Trace。由于各个 DP Rank 步调一致，一个 Rank 卡住几秒，所有 Rank 都要跟着等：在一个新启动的 DEP8 服务上，前五分钟累计有 289 Rank·秒花在了 Trace 上。`akr_warmup.prefill_warmup()` 在 KV Cache 分配之后、Graph Capture 之前，按 AITER 的 GEMM 分桶和几个 Prefill 尺寸各跑一遍，把这些变体提前编译好，代价是启动时间增加约 90 s。

把上面几步串起来，一条路由从加载到每一步的判定过程如下图所示：

![图：一条路由在加载期（解析、prepare、失败降级、预热）和每一步（路由开启、行数、DP 组最大行数、Blocker）的判定流程](./images/amd-kernels-route.svg)

## 五、DeepSeek-V4.1-Flash 的 21 条路由

到此为止，路由机制本身已经介绍完了。下面我们来看 DeepSeek-V4.1-Flash 在 DEP8 下具体声明了哪些路由。它们最初由 [#69097](https://github.com/vllm-project/vllm/pull/69097) 在 DeepSeek-V4.1-Flash 的 ROCm 镜像分支上实现，#69415 将它们移植到了 Main。下图按所在模块对 21 条路由做了分组，每个节点的第二行是它生效的行数 `m`（以 Main 上 Pin 的 `AMD_KERNELS_TAG=v20261207.03+84f1871` 为准，见 [`docs/features/amd_kernels.md`](https://github.com/vllm-project/vllm/blob/88fadd431ee83eab06ac8854915b221bbcb10562/docs/features/amd_kernels.md)）：

![图：DeepSeek-V4.1-Flash DEP8 的 21 条 amd-kernels 路由，按 Attention、MoE、mHC 和 DSpark Draft 分组，标注了生效行数和前置依赖](./images/dsv41-routes.svg)

- Attention（10 条）：`norm_dual` 用一次 Launch 完成 q 和 kv 的 RMSNorm，并把 q 直接写成 MXFP8；`dense_gemm` 负责 `wq_a` + `wkv` 融合投影和 Indexer 的 `wq_b`；`wq_b` 只在 769～1024 行接管 Attention 的 `wq_b`；`kv_score` 把 Compressor 的 `kv_score` 和 Indexer 的 `weights_proj` 合成一个 GEMM；`compressor` 与 `rope_insert` 分别融合了压缩池化、RoPE 和 KV Cache 写入；`indexer` 和 `sparse_mla` 只接管 Decode 行；`wo_a` 带 MXFP8 Epilogue，`wo_b` 在 769～1024 行使用 `wo_a` 的 BF16 输出；
- MoE（3 条）：`router` 是 384 选 6 的路由 Top-K；`shared_expert` 融合了 Shared Expert 的 `gate_up` 和 Clamped SiLU-Mul；`fused_ep8` 即 4.4 节介绍的一次 Launch 的 EP8 MoE；
- mHC（4 条）：`mhc_seam` 和 `mhc_tail` 替换 AITER 的 mHC Post-Mix / Pre-Mix / Sinkhorn / RMSNorm 链；`mhc_wo_b` 和 `mhc_ffn` 进一步把 mHC 的混合作为 `wo_b` 和 Shared Expert Down 投影的 Epilogue，所以它们分别依赖 `mhc_seam` + `wo_a` 和 `mhc_seam` + `shared_expert`；
- DSpark Draft 与输出（4 条）：`main_proj` 是 Draft 的输入投影；`draft_router` 是 Draft 层 128 选 3 的路由；`markov` 把 DSpark 顺序执行的 Markov Draft 步骤合成一次 Launch；`lm_head` 只在 113～128 和 496～512 两个行数区间接管 BF16 的 LM Head GEMM。

从行数区间可以看出，并不是每条路由都覆盖 1～1024 行，像 `mhc_seam`、`lm_head` 这样的路由只在少数几个区间生效，其余行数都交给原生 Kernel，这正是第三节所说“按行数选择 Kernel”的体现。

## 六、AgentX 端到端效果

单算子快了多少，并不等于用户能感受到多少。端到端收益取决于负载实际走到了哪些路由，以及 Attention、专家通信、调度和 Token 生成各自占了多少时间。我们用 SemiAnalysis [InferenceX](https://inferencex.semianalysis.com/infx/inference/deepseek-v41-flash) 公开的 AgentX CI 结果来看 DeepSeek-V4.1-Flash 在 MI355X 上开启 amd-kernels 前后的变化。

在 InferenceX 的合入记录中，MI355X vLLM 的 DeepSeek-V4.1-Flash 是从 [#5195](https://github.com/SemiAnalysisAI/InferenceX/pull/5195)（2026-12-03 合入）开始使用 amd-kernels 的，因此我们取它和前一次整条曲线重跑的 [#5151](https://github.com/SemiAnalysisAI/InferenceX/pull/5151) 进行对比：

| | Before：#5151 | After：#5195 |
| --- | --- | --- |
| CI Run | [44689368479](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/44689368479)（看板日期 2026-11-20） | [45218564620](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45218564620)（看板日期 2026-11-23） |
| 镜像 | `nightly-9c1d45c2`（vLLM Main，不含 amd-kernels） | `deepseek-v41-flash-8a13616`（Main `647a76866` + 50 个提交，含 #69097 的路由） |
| c1～c64 | TP4 / TP2 / TP8 | 同左，`amd_kernels.enabled=false` |
| c128～c384 | DP2 c128，DP2 + UMBP c256 / c384 | 同左，`amd_kernels.enabled=false` |
| c256～c1024 | 无 | 新增 DEP8，全部路由开启 |

![图：DeepSeek-V4.1-Flash 在 MI355X 上的 AgentX 曲线，蓝色为 #5151（无 amd-kernels），红色为 #5195（DEP8 点开启全部路由）](./images/dsv41-agentx.svg)

上图横轴是 P90 Interactivity（`1 / P90 ITL`，tok/s/user），纵轴是每 GPU 的总吞吐（对数坐标），每个点是一次 3600 s 的 AgentX 运行。可以看到：

- DEP8 以外的 13 个点两次 Run 基本重合：P90 Interactivity 相差在 2% 以内，每 GPU 吞吐相差约 3% 以内。这是预期中的结果，因为这些点在 #5195 中显式设置了 `amd_kernels.enabled=false`，只换了镜像；
- 高并发段的前沿整体向右上方移动。新增的三个 DEP8 点分别为 c256 200.0 tok/s/user、207.0k tok/s/GPU，c512 101.7、353.7k，c1024 32.7、515.6k。按 Before 曲线相邻两点线性插值，在同等 P90 Interactivity 下，每 GPU 吞吐分别约为 Before 的 1.88 倍、2.04 倍和 1.45 倍。

需要说明的是，这个对比**并不是只改了路由**：除了开启全部 amd-kernels 路由，#5195 的 DEP8 点还同时换成了 DEP8 拓扑（基于 MoRI 的 AITER MegaMoE、Per-Tensor FP8 KV Cache），并启用了跨 DP 的 Prefill Delayer（#65655，目前已关闭，没有合入 Main）和每 Rank 49 个槽位的静态专家布局 S49（后来由 [#72383](https://github.com/vllm-project/vllm/pull/72383) 合入 Main），这些因素都包含在上面的倍数里。

一个更接近的参照是 #5195 的前身 [#5056](https://github.com/SemiAnalysisAI/InferenceX/pull/5056)。它在 CI Run [43778210028](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43778210028) 中用不含 amd-kernels 的 Nightly 镜像跑了同样的 DEP8 点，也没有开启 Delayer。与之相比，#5195 在 c256 时 P90 Interactivity 从 107.4 升到 200.0，吞吐从 185.6k 升到 207.0k tok/s/GPU；在 c512 时分别从 37.3 升到 101.7、从 258.7k 升到 353.7k。这组对比同为 DEP8，但仍然包含 Delayer、S49 和镜像版本的差异，因此只能作为参考。

精度方面，InferenceX 在两次 Run 中都跑了 GSM8K（1319 题，Strict Match）：Before 为 0.9750（TP2 c64）和 0.9719（DP2 UMBP c384）；After 在开启全部路由的 DEP8 c1024 上两次 Eval 分别为 0.9719 和 0.9750，处于同一误差范围内。

## 七、如何使用

使用包含 #69415 的 ROCm vLLM 构建即可。`docker/Dockerfile.rocm` 会安装经过验证的 amd-kernels 版本（`AMD_KERNELS_TAG`，Main 上目前为 `v20261207.03+84f1871`），它需要 AITER 0.1.29.post1 及以上和 FlyDSL 0.5.0。在设置 `VLLM_ROCM_USE_AITER=1` 且 `amd_kernels` 可以 Import 的情况下，路由默认全部开启，并可以通过 `--kernel-config` 整体或逐条开关：

```bash
# 开启全部路由（安装 amd-kernels 后的默认行为）
--kernel-config '{"amd_kernels": {"enabled": true}}'

# 只用原生 Kernel，比如用来做对照实验
--kernel-config '{"amd_kernels": {"enabled": false}}'

# 关闭部分路由；前置路由被关闭的路由也会一起关闭
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8", "lm_head"]}}'
```

路由的单元测试也已经由 [#72408](https://github.com/vllm-project/vllm/pull/72408) 精简并加入了 ROCm CI。

## 八、总结

本文以 DeepSeek-V4.1-Flash 为例，梳理了 vLLM 通过 amd-kernels 按行数选择 Kernel 的整体机制：amd-kernels 用 Op Entry 把“能不能服务、在哪些行数下更快”封装在 Blocker 和 Rows 里；vLLM 用 `AmdKernelsRoutes` 声明路由及其依赖，在调用点显式分支，对 `fused_ep8` 这样的集合通信路由按 DP 组的最大行数统一决策，并把 `prepare`、失败降级和预热都放在加载期完成。在 InferenceX AgentX 上，开启全部路由的 DEP8 点把 DeepSeek-V4.1-Flash 在 MI355X 上的高并发前沿明显推向了右上方，不过这一收益同时包含了拓扑、调度和专家布局的变化。

关于每个 FlyDSL Kernel 的实现细节，本文不再展开，感兴趣的读者可以阅读 amd-kernels 中各个 Shape Package 的 README。

> 🤖 本文由我的 [`vllm-technical-blog-writer`](https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer) Skill 生成初稿，再由我微调完成。

## 九、参考资料

- vLLM PR #69415（amd-kernels 集成与 DeepSeek-V4.1-Flash DEP8 路由）：[vllm-project/vllm#69415](https://github.com/vllm-project/vllm/pull/69415)
- vLLM 文档：[amd_kernels routes on ROCm (DeepSeek-V4.1-Flash)](https://github.com/vllm-project/vllm/blob/88fadd431ee83eab06ac8854915b221bbcb10562/docs/features/amd_kernels.md)
- vLLM PR #69097（DSv4.1-Flash DEP8 路由的原始实现）：[vllm-project/vllm#69097](https://github.com/vllm-project/vllm/pull/69097)
- vLLM PR #72383（静态专家布局）：[vllm-project/vllm#72383](https://github.com/vllm-project/vllm/pull/72383)
- vLLM PR #72408（路由测试加入 CI）：[vllm-project/vllm#72408](https://github.com/vllm-project/vllm/pull/72408)
- amd-kernels 仓库：[Inferact/amd-kernels](https://github.com/Inferact/amd-kernels)
- amd-kernels Op Entry 规范：[docs/op_entries.md](https://github.com/Inferact/amd-kernels/blob/main/docs/op_entries.md)
- amd-kernels PR #18（Op Entry 约定）：[Inferact/amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18)
- AITER：[ROCm/aiter](https://github.com/ROCm/aiter)
- FlyDSL：[ROCm/FlyDSL](https://github.com/ROCm/FlyDSL)
- InferenceX PR #5151（Before 曲线）：[SemiAnalysisAI/InferenceX#5151](https://github.com/SemiAnalysisAI/InferenceX/pull/5151)
- InferenceX PR #5195（amd-kernels 开始启用）：[SemiAnalysisAI/InferenceX#5195](https://github.com/SemiAnalysisAI/InferenceX/pull/5195)
- InferenceX PR #5056（不含 amd-kernels 的 DEP8 参照）：[SemiAnalysisAI/InferenceX#5056](https://github.com/SemiAnalysisAI/InferenceX/pull/5056)
- InferenceX 看板：[DeepSeek-V4.1-Flash](https://inferencex.semianalysis.com/infx/inference/deepseek-v41-flash)
