---
layout: post
title: "amd-kernels in vLLM: Choosing the Faster Kernel at Every Batch Size on AMD Instinct MI355X"
author: "AMD and Inferact"
summary: "vLLM now calls amd-kernels, FlyDSL kernels staged on top of AITER, through per-model routes that pick the faster kernel per batch size. How it works, and what it does for DeepSeek-V4.1-Flash, Kimi-K3.1-Pro and MiniMax-M3.1-Flash on MI355X."
image: /assets/figures/2026-12-10-amd-kernels-vllm-mi355x/kernel-shape.png
tags:
  - performance
  - kernels
  - amd
  - rocm
  - agentic
---

When you serve DeepSeek-V4.1-Flash, the same GPU may see 16 token rows in one decode step and hundreds in the next. The model weights have not changed, but the fastest way to run an operation can. On AMD Instinct™ MI355X, a tuned FlyDSL projection is quicker at 16 rows; at 768 rows, the existing AITER path is quicker. You want the server to make that choice as the workload changes.

[vLLM #69415](https://github.com/vllm-project/vllm/pull/69415) brings this approach to upstream vLLM through [amd-kernels](https://github.com/Inferact/amd-kernels), an Inferact and AMD effort built on [AITER](https://github.com/ROCm/aiter). vLLM selects a tuned kernel for one operation and keeps the existing implementation for the next, within the same serving run. The first integration covers DeepSeek-V4.1-Flash on gfx950 GPUs, validated on one node with eight MI355X GPUs using data-parallel attention (DP8, TP1) and eight-way expert parallelism with AITER MegaMoE. The same mechanism serves Kimi-K3.1-Pro ([#69172](https://github.com/vllm-project/vllm/pull/69172)) and MiniMax-M3.1-Flash ([#67850](https://github.com/vllm-project/vllm/pull/67850)) in their model images today.

On the AgentX benchmark, the routes raise total throughput per GPU at [TODO] tokens/s/user P90 interactivity by **[TODO]%** for DeepSeek-V4.1-Flash, **[TODO]%** for Kimi-K3.1-Pro and **[TODO]%** for MiniMax-M3.1-Flash, each against the same image and recipe with the routes off.

This post shows why the kernel choice changes with the batch, what amd-kernels is, how vLLM picks a route, what the routes cover in each model, what the serving measurements show so far, and how to try it.

## Why the kernel choice changes with the batch

Consider two operations in the DeepSeek-V4.1 attention block. In sparse multi-head latent attention (MLA), the FlyDSL implementation folds the inverse rotary position embedding and the MXFP8 output quantization into the attention kernel, producing the format the next projection consumes. At 64 rows, the published microbenchmark takes **20.7 µs** with AITER Triton plus the separate conversion and **14.6 µs** with the fused path, about **29% lower latency** for that operation.

The fused query and KV input projection (`wq_a` + `wkv`) tells a different story. At 16 rows, the FlyDSL path takes **5.78 µs**, versus **7.01 µs** for the existing path. At 768 rows, it takes **22.53 µs**, versus **20.71 µs**. The kernel package keeps the existing path at that shape. This is why a fast kernel needs a dispatch rule as much as it needs a good implementation.

![Two DeepSeek-V4.1-Flash operator latency sweeps on one MI355X: FlyDSL lowers sparse MLA latency at every measured row count, while the existing projection path wins at 768 rows](./assets/figures/2026-12-10-amd-kernels-vllm-mi355x/kernel-shape.png)

*Figure 1: Graph-replay microbenchmarks on one MI355X, per operation, not serving throughput. Left: against AITER Triton sparse MLA plus cast and quantization. Right: against the vLLM Triton quantizer plus AITER 0.1.29's block-scaled GEMM. Replotted from the published [sparse MLA](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/README.md#performance) and [Q/KV projection](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md#performance) timings.*

## What amd-kernels is

New models arrive with new shapes, dtypes and fusion opportunities, and day-0 support on AMD GPUs needs kernels for them before those changes can land in AITER, the ROCm kernel library vLLM already uses. amd-kernels is the staging area for those kernels. Most of them are AITER kernels with small changes for a new model's shapes, dtypes or fusions, and each file names the AITER file or PR it came from. Once an equivalent implementation is merged upstream, vLLM calls AITER directly and the staged copy is deleted. The library serves vLLM only, and its Python API follows what vLLM's model code needs.

A few rules keep the library small and reviewable ([README](https://github.com/Inferact/amd-kernels/blob/ce97074/README.md)):

- **gfx950 and FlyDSL only.** Kernels target MI355X and MI350X and are written in [FlyDSL](https://github.com/ROCm/FlyDSL), with no Triton, Gluon or HIP sources. FlyDSL covers tile-level ops, direct buffer loads, LDS DMA, MFMA and inline assembly, so one language gives one set of tools and tests.
- **The torch reference is the contract.** Each op has one `reference.py` that states where each rounding and quantization happens and what tolerance the tests use. Tests run the served shapes, including the padding rows of CUDA graph batch sizes. This follows [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed).
- **One kernel per served shape is allowed.** The best tile, pipeline depth and MFMA interleaving differ between shapes, so a new shape may get its own copy instead of another branch in a shared kernel. Names carry the computation and the shape, for example `moe/mxfp4_h6144_i768_e128_top4`.
- **Every variant compiles before serving.** Entries warm themselves up during vLLM's warm-up and CUDA graph capture, and a compile watch reports any kernel compiled later, with its call site.
- **Deterministic outputs.** No atomic adds into outputs: split-K and expert partials are summed in a fixed order, so results reproduce bit for bit run to run.

vLLM never imports a kernel package directly. [amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18) settled one convention for how callers reach a kernel, documented in the [op entries guide](https://github.com/Inferact/amd-kernels/blob/ce97074/docs/op_entries.md). A caller imports only a category such as `amd_kernels.attention` and asks an *op entry* (`<category>/<op>_common`), which maps the call's shape key to a *shape package*: one FlyDSL kernel with its host code, reference and README. Each entry gives the caller three functions:

- **`<op>_blocker(...)`** takes the same arguments as the op and reads host metadata only (shapes, dtypes, strides), so it adds no GPU synchronization and is safe during graph capture. It returns `None` when a kernel serves the call *and* beats the path the caller would otherwise run, or the reason it does not. The row counts where each kernel measured faster than vLLM's stock path live in the library (`Rows`), so vLLM does not keep its own copy of those tables. This is how the projection in Figure 1 hands 768 rows back to AITER.
- **`prepare_<op>(...)`**, for ops that bind a weight or build state, takes the weight in the checkpoint's layout, moves it into the kernel's layout, builds workspaces and communicators, compiles every variant, and returns a `Prepared` handle or a reason.
- **`<op>(...)`** runs the kernel.

![Three layers: vLLM model code with per-model routes and call sites; amd-kernels op entries with prepare, blocker and Routes table; FlyDSL shape packages; plus the stock fallback path and the kernel lifecycle from AITER to amd-kernels and back to AITER](./assets/figures/2026-12-10-amd-kernels-vllm-mi355x/amd-kernels-layers.svg)

*Figure 2: How vLLM reaches an amd-kernels kernel. vLLM imports only the category module and asks the op entry; any call the entry declines runs vLLM's stock AITER, Triton or torch path. Right: a kernel moves back to AITER once an equivalent is merged upstream.*

## How vLLM picks a route

A **route** is a named choice at a model call site. It can replace one operation or a chain of them. [#69415](https://github.com/vllm-project/vllm/pull/69415) adds the shared pieces, independent of any model:

- **`KernelConfig.amd_kernels`**, set with `--kernel-config '{"amd_kernels": {...}}'`: `enabled` (default `true`), `disabled_routes`, and two DeepSeek-V4.1 keys. The compile-cache factors include the active routes and the installed amd-kernels revision, so a cached graph never mixes kernels from two configurations.
- **`AmdKernelsRoutes`** (`vllm/model_executor/amd_kernels_routes.py`): a model declares its route names and the prerequisites between them once. At model construction the routes resolve from the user's switches, the platform (ROCm gfx950 with `amd_kernels` importable) and the prerequisites, and the startup log lists the result, for example `amd_kernels routes (deepseek_v41): rope_insert, norm_dual, ...`.

Everything is off unless the package imports on gfx950, so other GPUs and other models are untouched. At a call site the replacement is explicit: no module is patched and no method is replaced. The model binds each route's handle at load and branches on it where the stock kernel would run. This is DeepSeek-V4.1's attention `wq_b` projection on main (`vllm/models/deepseek_v41/amd/rocm.py`):

```python
def _wq_b_proj(self, qr, qr_scale=None):
    if self.akr is not None:
        # amd_kernels route `wq_b` (gemm.mxfp8_linear)
        q = akr_attn.wq_b(self, qr)
        if q is not None:
            return q
    return super()._wq_b_proj(qr, qr_scale)
```

The entry checks shape, data type and layout before it launches anything; if the call does not qualify, vLLM takes its existing path and logs the reason once. Row limits apply to the padded token rows in a call, so a captured CUDA graph takes the same branch every time it is replayed. Request concurrency is a different quantity: it does not tell you which route a given decode step will use.

Some choices depend on neighboring operations. The `wq_b` route consumes the MXFP8 output of `norm_dual`, so vLLM disables `wq_b` when its prerequisite is disabled. Some choices have to agree across GPUs. `fused_ep8` combines token dispatch, the two routed-expert matrix multiplications and the combine step in one launch; for this route, vLLM checks the **maximum** padded row count across the data-parallel group, and if one rank is over the 1,024-row limit, the whole group takes the regular MegaMoE path together. Choices that cannot be made safely at run time are made at load: a route whose `prepare_<op>` returns a reason is taken out for the whole process with one warning, and a warm-up before graph capture compiles every kernel variant so FlyDSL never compiles while serving.

![Load-time checks (route on, prerequisites on, prepare returns a handle, warm-up) and per-step checks (static row count, DP-group maximum for collective routes, blocker returns None) leading to the amd-kernels op or the stock kernel](./assets/figures/2026-12-10-amd-kernels-vllm-mi355x/amd-kernels-route.svg)

*Figure 3: One route from load time to every step. A "no" at load time keeps the stock kernel for the process; at run time, only for that call.*

The [route documentation](https://docs.vllm.ai/en/latest/features/amd_kernels/) lists every route with the stock kernels it replaces, its row range and its prerequisites.

## DeepSeek-V4.1-Flash: 21 routes at DEP8

DeepSeek-V4.1-Flash is served with attention data parallelism and expert parallelism on eight GPUs (DEP8: `--data-parallel-size 8 --enable-expert-parallel --moe-backend aiter_mega_moe`). Its 21 routes cover nearly every kernel of a decode step: the attention projections and KV path, sparse MLA and its top-512 indexer, the mHC residual-stream seams, the router, shared and routed experts, the LM head, and the DSpark draft model. Several replace a chain of stock kernels with one launch, such as `kv_score`, which merges the compressor score and the indexer weight projection into one GEMM, or `mhc_wo_b`, which runs `wo_b` with the attention post-mix as its epilogue.

![The 21 DeepSeek-V4.1-Flash routes grouped into attention, mHC, MoE, and LM head plus DSpark draft, each with the token rows it serves](./assets/figures/2026-12-10-amd-kernels-vllm-mi355x/dsv41-routes.svg)

*Figure 4: Where the 21 routes run and the row counts each serves. Routes serve decode-sized steps of up to 1,024 rows; prefill-sized steps keep the stock kernels. `dense_gemm` (1–768 rows) and `wq_b` (769–1,024) split the row range between them, like the projection in Figure 1.*

The largest single route is `fused_ep8`. Under MegaMoE, the routed experts of each layer run as one persistent launch per rank: MXFP8 quantization, dispatch, the first GEMM with clamped SwiGLU, the second GEMM and the combine. It reads the expert weights MegaMoE already holds, without a copy, and MegaMoE stays the fallback for every call. The same route runs the three DSpark draft layers.

The merged PR reports CPU tests for route selection and dependency handling, plus MI355X tests that compare each route with the stock path it replaces, inside and outside its rows, in eager execution and graph replay. On the eight-GPU setup with real DSpark rejection sampling, accuracy is unchanged within run-to-run variation:

| Evaluation | Routes on | Routes off / vLLM main |
|---|---|---|
| GSM8K strict-match (InferenceX eval, 1,319 questions) | 97.27%, 97.42% (two runs) | 97.73% (routes off, same PR build) |
| DSpark mean acceptance length during GSM8K | 3.948 | 3.933 (routes off) |
| GPQA-Diamond, mean ± std over three seeds | 85.19% (std 0.77 points) | 85.44% (std 1.02 points, previous main) |

DEP8 serving also benefits from where the experts sit. [#72383](https://github.com/vllm-project/vllm/pull/72383), merged on December 9, lets EPLB start from a shipped expert placement and keep it (`--enable-eplb --eplb-config '{"initial_placement":"expert_plan_S49.npz","rebalance":false}'`, 49 expert slots per rank). With the routes on, it measured 2.7% higher total throughput and 9.9% higher P90 interactivity than the default placement at AgentX concurrency 512 (one 3,600-second run each on 8× MI355X).

## Kimi-K3.1-Pro: TP8 with decode context parallelism

Kimi-K3.1-Pro runs on one node at TP8 with decode context parallelism (DCP8), DSpark speculative decoding and a CPU KV-cache tier from concurrency 16. [#69172](https://github.com/vllm-project/vllm/pull/69172) adds ten routes: `attention`, `indexer`, `kda`, `moe`, `gemm`, `norm`, `collectives`, `draft`, `sampling` and `overlap`. They cover the DSA attention and its MXFP4 indexer under DCP, the KDA linear-attention layers in decode and chunked prefill, the latent MoE with its all-reduce, the AttnRes all-reduce and RMSNorm, the vocabulary-sharded embedding and LM-head logits exchange, the DSpark drafter and sampling.

The same rule as Figure 1 applies here. The KDA prefill route declines mixed decode and prefill steps with fewer than 10,240 prefill tokens, where it measured 0.72–0.98× of the stock path, while pure prefill runs 1.2–1.9× faster per layer call. The `moe` route serves up to 192 rows per step and the attention routes up to 256, the sizes their kernels were measured at.

With every route on, GSM8K at concurrency 16 scores 99.2% with a mean acceptance length of 4.005, against 99.2% and 4.04 with every route off (250 questions, real acceptance). #69172 merged on December 8 into `k31-amd-tracking`, the branch that holds the Kimi-K3.1 model code for MI355X; until that code reaches main, the routes ship in `vllm/vllm-openai-rocm:kimi-k31-020490a`, the image the [vLLM Kimi-K3.1-Pro recipe](https://github.com/vllm-project/vllm/blob/cf1f2823a1e34d5087c0926b27d7028d6166acdd/recipes/models/moonshotai/Kimi-K3.1-Pro.yaml) and the InferenceX AgentX runs use. In the AgentX recipe the routes are off at concurrency 1, which runs without DCP because the DSA and draft routes need DCP equal to TP, and on from concurrency 4 up.

## MiniMax-M3.1-Flash: TP4

MiniMax-M3.1-Flash serves the `amd/MiniMax-M3.1-Flash-Quark-MXFP4` checkpoint on four GPUs. [#67850](https://github.com/vllm-project/vllm/pull/67850), still in review, adds ten routes: `gemm`, `moe`, `qkv`, `attention`, `indexer`, `norm`, `draft`, `sampling`, `top_p` and `sp_prefill`. Among them:

- **`moe`**: the whole MoE block on one MXFP4 kernel for its shape (`moe/mxfp4_h6144_i768_e128_top4`), followed by the stock TP all-reduce.
- **`qkv`**, **`attention`** and **`indexer`**: the QKV GEMM with norms, RoPE and NVFP4 KV inserts in one step, sparse decode and prefill on the NVFP4 cache, and the top-16 indexer inside the same layer's sparse decode.
- **`norm`**: the TP4 all-reduce, residual add and Gemma RMSNorm as one op at both sites of each layer.
- **`sp_prefill`**: sequence-parallel prefill from 4,096 tokens, where each rank keeps a shard of the residual stream and the layer's all-reduces become hand-offs.
- **`draft`**, **`sampling`** and **`top_p`**: the DSpark drafter on a fused TP4 block, batch-sharded sampling and the top-p chain in one launch.

The vLLM tree in `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`, which the InferenceX AgentX runs for this model use, equals the PR before its merge with main. [TODO: accuracy check with routes on vs. off, e.g. GSM8K and DSpark acceptance length.]

## What the serving measurements show

How much of a kernel gain reaches the user? It depends on which routes the workload actually exercises and how much of the time goes to attention, expert communication, scheduling or token generation. As a reference point, [an earlier development build](https://github.com/vllm-project/vllm/pull/69097) ran DeepSeek-V4.1-Flash on the [AgentX](https://vllm.ai/blog/2026-09-08-vllm-agentx) workload on eight MI355X GPUs. As request concurrency rose from 256 to 1,024, output throughput increased from **1,415 to 3,781 tokens/s/GPU**, while P90 interactivity fell from **194.8 to 29.4 tokens/s/user** and P90 time to first token rose from **3.66 to 5.71 seconds**. Where you want to run on that curve depends on the response time your application needs.

![Three AgentX operating points from the earlier DeepSeek-V4.1-Flash DEP8 development stack: raising concurrency from 256 to 1,024 increases output throughput per GPU and lowers P90 interactivity](./assets/figures/2026-12-10-amd-kernels-vllm-mi355x/dev-agentx-points.png)

*Figure 5: The earlier DEP8 development stack from vLLM #69097, with static expert placement, a prefill scheduling change, and synthetic DSpark acceptance fixed at 3.51; one 3,600-second run per point, the dashed line guides the eye. It shows operating points for that configuration and does not isolate the routes that landed in #69415.*

To isolate the routes, we swept each model's InferenceX MI355X recipe twice on the **same** image: once as shipped, with the routes on, and once with every route off, keeping the hardware, scheduler, KV cache, expert placement and speculative-decoding settings fixed. Both arms replay the same AgentX trace; each point is one 3,600-second run after a full warm-up, with the synthetic acceptance length from the InferenceX golden curve. We report throughput per GPU at the same P90 interactivity, alongside P90 time to first token. Setup details are in the [benchmark notes](#benchmark-notes).

[TODO: Figure 6, `agentx-onoff.png` from `src/plot_agentx.py`: total tokens/s/GPU vs. P90 interactivity, routes on vs. off, one panel per model.]

| Model | Layout | Concurrency | P90 interactivity, on / off (tokens/s/user) | Total tokens/s/GPU, on / off | P90 TTFT, on / off (s) |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | DEP8 | 256 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 512 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 1024 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| Kimi-K3.1-Pro | TP8/DCP8 | 4 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 16 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 32 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 48 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| MiniMax-M3.1-Flash | TP4 | 4 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 16 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 32 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |
| | | 64 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] / [TODO] |

[TODO: one or two sentences per model on where the gain comes from, e.g. which routes ran (startup log) and which dominate at which concurrency, backed by a profile or a route ablation such as `disabled_routes: ["fused_ep8"]`.]

On the public [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) AgentX curves, these images place vLLM on MI355X as follows ([TODO: snapshot date and run IDs]):

[TODO: Figure 7, InferenceX public curves for the three models with the MI355X vLLM points marked, and the comparison the post makes (e.g. against the same model on NVIDIA B300 or another MI355X engine), with the dashboard link and snapshot date in the caption.]

| Model | Comparison | Metric at [TODO] tokens/s/user P90 interactivity | MI355X vLLM | [TODO: comparison system] |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |
| Kimi-K3.1-Pro | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |
| MiniMax-M3.1-Flash | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |

## Try it

Start with a ROCm vLLM build that contains [the #69415 merge commit](https://github.com/vllm-project/vllm/commit/890899c762a48256ce48e1775f1ed8ac9cb7d435) and its pinned kernel package (`AMD_KERNELS_TAG` in `docker/Dockerfile.rocm`; the merge pinned `v20261203.00+f439e0c`, and main pins `v20261207.03+84f1871` today). amd-kernels needs AITER 0.1.29.post1 or newer with FlyDSL 0.5.0. On the supported DEP8 configuration, eligible routes are on by default when `VLLM_ROCM_USE_AITER=1` and `amd_kernels` can be imported. This is the command validated in #69415:

```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 MORI_SHMEM_HEAP_SIZE=64G OMP_NUM_THREADS=1
vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
  --all2all-backend mori --moe-backend aiter_mega_moe \
  --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --engram-config '{"cpu_offload":false,"embedding_across_dp":true}' \
  --block-size 128 --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.9 \
  --max-model-len 1048576 --max-num-batched-tokens 32768 --max-num-seqs 128 \
  --long-prefill-token-threshold 8192 --max-cudagraph-capture-size 1024 \
  --prefill-schedule-interval 96 --language-model-only \
  --reasoning-parser deepseek_v41 --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'
```

The startup log on every rank lists the active routes (`amd_kernels routes (deepseek_v41): ...`, `fused_ep8 on 40 layers`). To add the static expert placement of #72383, append `--enable-eplb --eplb-config '{"initial_placement":"expert_plan_S49.npz","rebalance":false}'`. For a control run, add one of these arguments to the same launch command:

```bash
# Keep the same ROCm/AITER configuration; turn off all amd-kernels routes.
--kernel-config '{"amd_kernels":{"enabled":false}}'

# Or isolate the fused expert-parallel route.
--kernel-config '{"amd_kernels":{"disabled_routes":["fused_ep8"]}}'
```

For Kimi-K3.1-Pro and MiniMax-M3.1-Flash, use the model images until their routes reach main, with the InferenceX recipes as the reference serving configuration:

```bash
docker pull vllm/vllm-openai-rocm:kimi-k31-020490a
docker pull vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1
```

- [Kimi-K3.1-Pro MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/kimik3.1/vllm/mi355x-fp4-mtp/agentic.yaml): set `VLLM_KIMI_AKR=0` to turn every route off.
- [MiniMax-M3.1-Flash MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/vllm/mi355x-fp4/agentic.yaml): add `--kernel-config '{"amd_kernels":{"enabled":false}}'` to turn every route off.
- [DeepSeek-V4.1-Flash MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml) (the `override_dep8_*` points).

## Putting the fast path upstream

The projection in Figure 1 captures the idea: use the tuned FlyDSL path at 16 rows and keep the existing AITER path at 768. vLLM can now make that choice as batches change. amd-kernels gives model-specific kernels a place to land while their equivalents move into AITER; once an equivalent is available there, vLLM calls it directly and retires the staged copy.

For each new kernel, the bar is clear: show where it wins, verify correctness against the fallback, and measure throughput at the same interactivity. The next steps follow that bar:

- **Kimi-K3.1-Pro and MiniMax-M3.1-Flash on main**, with their own matched routes-on and routes-off sweeps; their operator shapes and serving recipes differ from DeepSeek's. Both predate `AmdKernelsRoutes` and keep their own route tables (`akr_config.py`), while the user-facing switch, `--kernel-config '{"amd_kernels": ...}'`, is already the same.
- **The route tests in CI** ([#72408](https://github.com/vllm-project/vllm/pull/72408)), and keeping the amd-kernels serving transient free without the extensible KV cache ([#71249](https://github.com/vllm-project/vllm/pull/71249)).
- **Back to AITER**, kernel by kernel. If you build on a kernel from amd-kernels, the [downstream-use issue](https://github.com/Inferact/amd-kernels/issues/33) is where to tell us.

The goal is a fast path you can ship and a speedup your users can see.

## Acknowledgements

amd-kernels and its vLLM integration are the work of Taoyu Zhu (Inferact), Shanshan Shen (AMD), Fangzhou Ai (AMD), Felix Li (AMD), Chao Xu (AMD), Yichao Zhu (AMD) and Seungrok Jung (AMD). We thank the [AITER](https://github.com/ROCm/aiter) and [FlyDSL](https://github.com/ROCm/FlyDSL) teams, whose kernels and compiler every kernel here builds on, the authors of [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed) for the kernel contract the library follows, and SemiAnalysis for the AgentX benchmark. [TODO: reviewers and anyone else to thank.]

## Benchmark notes

- **Microbenchmarks (Figure 1).** One MI355X, CUDA graph replay over 100 distinct inputs, as described in each kernel's README at amd-kernels `ce97074`.
- **Hardware.** [TODO: node type, CPU, host memory] with 8× AMD Instinct™ MI355X (288 GB HBM3E) GPUs.
- **Images.** DeepSeek-V4.1-Flash: [TODO: a main nightly after #69415 and #72383, with its date, or `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`]. Kimi-K3.1-Pro: `vllm/vllm-openai-rocm:kimi-k31-020490a`. MiniMax-M3.1-Flash: `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`.
- **Recipes.** InferenceX at [`8a4bef4`](https://github.com/SemiAnalysisAI/InferenceX/tree/8a4bef40012d6f4fc906eb8dced7771e3728d31f): the DeepSeek-V4.1-Flash `override_dep8_*` points, the Kimi-K3.1-Pro and MiniMax-M3.1-Flash agentic points. "Routes off" is the same recipe with `--kernel-config '{"amd_kernels":{"enabled":false}}'` (Kimi-K3.1-Pro: `VLLM_KIMI_AKR=0`), with the same expert placement on both arms.
- **Workload.** AgentX traces replayed with the InferenceX client (agentx-harness [TODO: version]), full warm-up, one 3,600-second measurement per point, synthetic acceptance lengths from the InferenceX golden curves ([TODO: values per model]).
- **Metrics.** Total tokens/s/GPU counts input and output tokens; P90 interactivity is the reciprocal of the P90 inter-token latency and excludes time to first token.

## Disclaimer

Testing by [TODO: team] as of [TODO: date], measuring AgentX throughput and P90 interactivity on AMD Instinct™ MI355X platforms. Microbenchmark and accuracy numbers are taken from the linked amd-kernels READMEs and vLLM pull requests, measured by their authors on AMD Instinct™ MI355X systems with the settings described there.

**Hardware Configuration**

- MI355X: [TODO: CPU, e.g. 2× AMD EPYC™ 9575F 64-Core Processors] server with 8× AMD Instinct™ MI355X (288GB, 1400W) GPUs, [TODO: NPS, memory, BIOS]

**Software Configuration**

[TODO: OS and kernel], ROCm [TODO], PyTorch [TODO], vLLM [TODO: version string per image], AITER 0.1.29.post1, FlyDSL 0.5.0, amd-kernels [TODO: tag per image]

Server manufacturers may vary configurations, yielding different results. Performance may vary based on configuration, software, vLLM version, and the use of the latest drivers and optimizations.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

Results shown are from specific test configurations and may vary based on workload, model, and system configuration.

AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, AMD ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. PyTorch, the PyTorch logo, vLLM, and any related marks are trademarks of The Linux Foundation. All other trademarks and product names referenced in this publication, including DeepSeek, Kimi, MiniMax, InferenceX and Hugging Face, are the property of their respective owners.

© 2026 Advanced Micro Devices, Inc. All rights reserved.
