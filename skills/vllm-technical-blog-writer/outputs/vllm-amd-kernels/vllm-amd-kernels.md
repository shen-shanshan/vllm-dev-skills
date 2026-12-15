# vLLM × AMD-Kernels｜解锁 MI355X GPUs 的极致性能

## 一、引言

在 4 张 AMD Instinct MI355X 上以 TP4 部署 MiniMax-M3.1-Flash 时，同一张卡这一步可能只处理 8 行 Token，下一步就变成了上千行。权重没有变，但同一个 Kernel 带来的收益却会随行数剧烈变化：以整个 MoE Block 为例，8 行时 amd-kernels 中调优过的 FlyDSL Kernel 比 Baseline 快约 42%，到了 64～512 行只快 3%～8%，1024 行时又快了约 30%。因此，推理引擎需要在服务过程中，按每一步的实际 Shape 决定每个算子用哪个 Kernel。

vLLM PR [#69415](https://github.com/vllm-project/vllm/pull/69415) 把这套机制做进了上游：它通过 [amd-kernels](https://github.com/Inferact/amd-kernels)（Inferact 与 AMD 在 [AITER](https://github.com/ROCm/aiter) 之上共建的 FlyDSL Kernel 库）引入了“路由”，每条路由只在实测更快的行数区间替换原生 Kernel，其余情况仍然走原来的路径。#69415 首先为 DeepSeek-V4.1-Flash 的 DEP8 路径接入了 21 条路由，MiniMax-M3.1-Flash 的 10 条路由则由 [#67850](https://github.com/vllm-project/vllm/pull/67850) 添加。

本文将以 MiniMax-M3.1-Flash 为例，先介绍 amd-kernels 是什么、vLLM 如何通过 Op Entry 调用它，以及为什么要按行数选择 Kernel；再结合 Main 上 DeepSeek-V4.1-Flash 的源码，梳理路由机制的配置、调用点分支、集合通信路由和加载期处理；最后展示 MiniMax-M3.1-Flash 的 10 条路由，以及 InferenceX AgentX 上开启 amd-kernels 前后的性能变化。本文分析的代码基于 vLLM Main [`88fadd431e`](https://github.com/vllm-project/vllm/tree/88fadd431ee83eab06ac8854915b221bbcb10562) 和 #67850 的 `9a0f730bd8`。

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

- Category：如 `amd_kernels.moe`，只负责 Re-export，调用方只 Import 这一层；
- Family：如 `moe/mxfp4_moe_common`，持有 Op Entry 函数、`Routes` 表（Shape Key → Shape Package），以及按需提供的 `Rows`（实测比调用方原生路径更快的行数区间）；
- Shape Package：如 `moe/mxfp4_h6144_i768_e128_top4`，即某一个 Shape 的 FlyDSL Kernel，第一次用到对应 Key 时才会被 Import。

![图：vLLM 通过 Op Entry 调用 amd-kernels 的分层结构，以及 Kernel 从 AITER 到 amd-kernels 再回到 AITER 的生命周期](./images/amd-kernels-layers.svg)

对调用方来说，一个 Op Entry 主要回答两个问题：

- `<op>_blocker(...)`：在运行时、调用 `<op>` 之前询问“这次调用能不能交给我”。它与 `<op>` 的参数完全相同，只读 Shape、Dtype、Stride 等 Host 端元数据，因此不会引入 GPU 同步，在 CUDA Graph Capture 期间调用也是安全的。只有当某个 Shape Package 能处理这次调用、**且**在这个行数下实测比原生路径更快时，它才返回 `None`，否则返回一个原因字符串；
- `prepare_<op>(...)`：在加载期把权重从 Checkpoint 布局转换成 Kernel 需要的布局，构建 Workspace 和通信器，并编译所有可能用到的变体，返回一个 `Prepared` Handle，或者返回无法服务的原因。

以 MiniMax-M3.1-Flash 的 MoE Block 为例，对应的三个入口分别是 `prepare_mxfp4_moe_weights()`、`mxfp4_moe_blocker()` 和 `mxfp4_moe()`：加载期根据 Checkpoint 权重的 Shape 选出 Shape Package，TP4（每卡 Intermediate 768）对应 `mxfp4_h6144_i768_e128_top4`，TP2（每卡 Intermediate 1536）对应 `mxfp4_h6144_i1536_e128_top4`。值得注意的是，对于有行数限制的 Entry，“在哪些行数下更快”这张表放在 amd-kernels 的 `Rows` 里，vLLM 侧不需要保存一份副本：Kernel 重新调优之后，只需在 vLLM 中更新 amd-kernels 的版本即可。

## 三、为什么要按行数选择 Kernel

在了解了 amd-kernels 的调用方式之后，让我们先来看 MiniMax-M3.1-Flash 的两个算子，直观感受一下“Kernel 的收益取决于 Batch”这件事。下图数据来自 amd-kernels 的 [MoE Block](https://github.com/Inferact/amd-kernels/blob/76d63ae/amd_kernels/moe/mxfp4_h6144_i768_e128_top4/README.md#performance) 和 [Top-p](https://github.com/Inferact/amd-kernels/blob/76d63ae/amd_kernels/sampling/top_p_mask_f32_v200064/README.md#performance) 两个 README，是单张 MI355X 上 Graph Replay 的单算子延迟，而不是端到端吞吐。

![图：MiniMax-M3.1-Flash 两个算子在不同行数下的延迟对比，左为 TP4 的 MoE Block，右为 Top-p 采样](./images/kernel-shape.svg)

- MoE Block（左，`moe` 路由）：FlyDSL Kernel 把 Router、Top-4、MXFP4 Routed Experts 和 MXFP8 Shared Expert 放进了一个 Entry。与 README 中的 Baseline MoE Block 相比，8 行时延迟从 102.6 µs 降到 59.7 µs，约降低 42%；到了 64～512 行，收益只剩 3%～8%，README 还特别注明，在这个区间内 Baseline 在真实服务 Trace 中反而更快；1024～4096 行，收益又回到了 28%～36%；
- Top-p 采样（右，`top_p` 路由）：在不带 Top-k 的情况下，vLLM 在 64 行以内用一条 7 次 Launch 的 Triton Split 链完成 Top-p，FlyDSL Kernel 把它合成一次 Launch 且逐位一致，1 行时从 52.0 µs 降到 28.4 µs，64 行时从 280.5 µs 降到 142.1 µs。超过 64 行后 vLLM 本身就换用了 `_topk_topp_kernel`，所以这条路由只接管 64 行以内的调用。

也就是说，一个快的 Kernel 除了实现本身，还需要一条“什么时候用它”的分发规则：在 MiniMax-M3.1-Flash 中，`top_p` 只服务 64 行以内的调用，`sp_prefill` 只在 Prefill 达到 4096 Token 时开启；在 DeepSeek-V4.1-Flash 中，这条规则则写在 Op Entry 的 `Rows` 里，如 `dense_gemm` 只服务 1～768 行，`lm_head` 只服务 113～128 和 496～512 行。

## 四、vLLM 中的路由机制

在 vLLM 中，这种选择以**路由**（Route）为单位进行：一条路由是模型某个调用点上的一个具名选择，它可以替换一个算子，也可以替换一串算子。由于 MiniMax-M3.1-Flash 的路由还在 #67850 中、尚未合入 Main，本节以 Main 上 DeepSeek-V4.1-Flash 的实现为例，按“配置 → 声明 → 调用 → 集合通信 → 加载期”的顺序，看看 #69415 是如何实现路由机制的。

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

其中最常用的是前两个开关：`enabled` 默认为 `True`，`disabled_routes` 用于按名字关闭个别路由。它们通过 `--kernel-config '{"amd_kernels": {...}}'` 传入。`serving_transient_gib` 为路由运行时的额外显存增长预留空间（在关闭 Extensible KV Cache 时生效，默认取各模型声明的最大值）；`indexer_max_ctx` 和 `prefill_warmup` 是 DeepSeek-V4.1 专用的字段，分别限定 `indexer` 路由的最长行和控制下文 4.5 节介绍的预热。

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

![图：一条路由在加载期（解析、Prepare、失败降级、预热）和每一步（路由开启、行数、DP 组最大行数、Blocker）的判定流程](./images/amd-kernels-route.svg)

## 五、MiniMax-M3.1-Flash 的 10 条路由

到此为止，路由机制本身已经介绍完了。下面回到 MiniMax-M3.1-Flash：它在 4 张 MI355X 上以 TP4 部署 MXFP4 Checkpoint，10 条路由由 #67850 添加。这个 PR 目前仍在 Review 中、尚未合入 Main，但已经随 `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1` 镜像发布。

与 Main 上的 `AmdKernelsRoutes` 略有不同，#67850 把路由名写成 `vllm/config/kernel.py` 中的 `AmdKernelsRoute`（一个 `Literal`），依赖关系则写在 `vllm/models/minimax_m3/amd/akr_config.py` 中，解析逻辑与 4.2 节相同：

```python
_NEEDS = {
    "indexer": ("attention",),
    "norm": ("gemm", "moe"),
    "sampling": ("draft",),
    "sp_prefill": ("gemm", "moe"),
}
```

下图按所在模块对这 10 条路由做了分组，每个节点的第二行是它替换的内容：

![图：MiniMax-M3.1-Flash TP4 的 10 条 amd-kernels 路由，按 Attention、MoE 与 Norm、DSpark Draft 与采样分组，标注了替换内容和前置依赖](./images/minimax-routes.svg)

- Attention（4 条）：`gemm` 接管 `qkv_proj`、`o_proj` 等稠密 MXFP8 Linear；`qkv` 把 QKV GEMM、Norm、RoPE 和 NVFP4 KV Cache 写入合成一步；`attention` 负责 Sparse Attention 的 Decode 和 Prefill；`indexer` 选出 Top-16 的 KV Block，它依赖 `attention`；
- MoE 与 Norm（3 条）：`moe` 把整个 MoE Block 放进一个 MXFP4 Kernel；`norm` 把 TP4 的 All-Reduce、Residual Add 和 RMSNorm 融合在一起；`sp_prefill` 在 Prefill 达到 4096 Token 时改用序列并行，后两者都依赖 `gemm` 和 `moe`；
- DSpark Draft 与采样（3 条）：`draft` 接管 Draft 模型的 Attention、Context K/V、Linear 和 LM Head；`sampling` 负责 Logits 交换和 Markov Draft Steps，依赖 `draft`；`top_p` 把 Top-p 采样链合成一次 Launch，最多服务 64 行。

和 DeepSeek-V4.1-Flash 相比，MiniMax-M3.1-Flash 的路由粒度更粗：一条 `moe` 路由就覆盖了整个 MoE Block，`qkv` 也覆盖了从投影到 KV 写入的一整串算子。

## 六、AgentX 端到端效果

单算子快了多少，并不等于用户能感受到多少。端到端收益取决于负载实际走到了哪些路由，以及 Attention、专家通信、调度和 Token 生成各自占了多少时间。我们用 SemiAnalysis [InferenceX](https://inferencex.semianalysis.com/) 公开的 AgentX CI 结果，来看 MiniMax-M3.1-Flash 在 MI355X 上开启 amd-kernels 前后的变化。

在 InferenceX 的合入记录中，MiniMax-M3.1-Flash 是从 [#5035](https://github.com/SemiAnalysisAI/InferenceX/pull/5035)（2026-11-12 合入）开始使用 amd-kernels 的。我们取它和前一次的 [#4866](https://github.com/SemiAnalysisAI/InferenceX/pull/4866) 进行对比：

| | Before：#4866 | After：#5035 |
| --- | --- | --- |
| CI Run | [42224368840](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42224368840) | [43171131215](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43171131215) |
| 镜像 | `nightly-4fab5a07`（vLLM Nightly，不含 amd-kernels） | `minimax-m31-flash-75bc8cf1`（同一 vLLM 提交 `4fab5a074` + MiniMax-M3.1 ROCm 服务栈 + amd-kernels） |
| 路由 | 无 | 10 条全部开启 |
| 部署 | TP4，c1～c64 | TP4，c1～c64 |

![图：MiniMax-M3.1-Flash 在 MI355X 上的 AgentX 曲线，蓝色为 #4866（无 amd-kernels），红色为 #5035（10 条路由全开），After 曲线在每个并发下都位于右上方](./images/minimax-agentx.svg)

上图横轴是 P90 Interactivity（`1 / P90 ITL`，tok/s/user），纵轴是每 GPU 的总吞吐（对数坐标），每个点是一次 3600 s 的 AgentX 运行。可以看到：

- After 曲线在每个并发下都位于 Before 的右上方；
- 并发越高，收益越大：c16、c32、c64 的 P90 Interactivity 分别从 204.5 提升到 371.7、从 133.9 提升到 248.8、从 59.7 提升到 114.7 tok/s/user，提升 82%～92%；每 GPU 总吞吐同时提升 3.5%、9.3% 和 24.7%，c64 达到 112,879 tok/s/GPU；
- 低并发下，c2～c8 的 P90 Interactivity 提升 35%～66%，c1 只提升约 5%。

需要说明的是，这个对比**并不是只改了路由**。除了换上带 amd-kernels 的镜像，#5035 还同时调整了 Recipe：所有点都改用 NVFP4 KV Cache 并开启 DBO，去掉了 c1～c8 的 Mono Decode 配置，c32 改用 CPU KV Cache 分层，并从 c2 起开启 Batch-Sharded Sampling。这些设置是新的服务栈调优时一起使用的，因此上面的提升是镜像、路由和 Recipe 共同作用的结果。

精度方面，InferenceX 在两次 Run 中都跑了 GSM8K（1319 题，Strict Match）：Before 在 c8、c32、c64 上分别为 0.9606、0.9629 和 0.9598 ± 0.0054，After 在 c64 上为 0.9636 ± 0.0052，处于同一误差范围内。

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

MiniMax-M3.1-Flash 在 `minimax-m31-flash-75bc8cf1` 镜像中使用相同的开关。路由的单元测试也已经由 [#72408](https://github.com/vllm-project/vllm/pull/72408) 精简并加入了 ROCm CI。

## 八、总结

本文以 MiniMax-M3.1-Flash 为例，梳理了 vLLM 通过 amd-kernels 按行数选择 Kernel 的整体机制：amd-kernels 用 Op Entry 把“能不能服务、在哪些行数下更快”封装在 Blocker 和 Rows 里；以 Main 上的 DeepSeek-V4.1-Flash 为例，vLLM 用 `AmdKernelsRoutes` 声明路由及其依赖，在调用点显式分支，对 `fused_ep8` 这样的集合通信路由按 DP 组的最大行数统一决策，并把 `prepare`、失败降级和预热都放在加载期完成。在 InferenceX AgentX 上，MiniMax-M3.1-Flash 换上开启 10 条路由的镜像后，整条曲线都移到了右上方，c16～c64 的 P90 Interactivity 提升了 82%～92%，不过这一结果同时包含了 Recipe 的调整。

关于每个 FlyDSL Kernel 的实现细节，本文不再展开，感兴趣的读者可以阅读 amd-kernels 中各个 Shape Package 的 README。

> 🤖 本文由我的 [`vllm-technical-blog-writer`](https://github.com/shen-shanshan/vllm-dev-skills/tree/master/skills/vllm-technical-blog-writer) Skill 生成初稿，再由我微调完成。

## 九、参考资料

- vLLM PR #69415（amd-kernels 集成与 DeepSeek-V4.1-Flash DEP8 路由）：[vllm-project/vllm#69415](https://github.com/vllm-project/vllm/pull/69415)
- vLLM 文档：[amd_kernels routes on ROCm (DeepSeek-V4.1-Flash)](https://github.com/vllm-project/vllm/blob/88fadd431ee83eab06ac8854915b221bbcb10562/docs/features/amd_kernels.md)
- vLLM PR #67850（MiniMax-M3.1-Flash 路由）：[vllm-project/vllm#67850](https://github.com/vllm-project/vllm/pull/67850)
- vLLM PR #72408（路由测试加入 CI）：[vllm-project/vllm#72408](https://github.com/vllm-project/vllm/pull/72408)
- amd-kernels 仓库：[Inferact/amd-kernels](https://github.com/Inferact/amd-kernels)
- amd-kernels Op Entry 规范：[docs/op_entries.md](https://github.com/Inferact/amd-kernels/blob/main/docs/op_entries.md)
- amd-kernels PR #18（Op Entry 约定）：[Inferact/amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18)
- AITER：[ROCm/aiter](https://github.com/ROCm/aiter)
- FlyDSL：[ROCm/FlyDSL](https://github.com/ROCm/FlyDSL)
- InferenceX PR #4866（Before 曲线）：[SemiAnalysisAI/InferenceX#4866](https://github.com/SemiAnalysisAI/InferenceX/pull/4866)
- InferenceX PR #5035（amd-kernels 开始启用）：[SemiAnalysisAI/InferenceX#5035](https://github.com/SemiAnalysisAI/InferenceX/pull/5035)
- InferenceX：[SemiAnalysis InferenceX](https://inferencex.semianalysis.com/)
