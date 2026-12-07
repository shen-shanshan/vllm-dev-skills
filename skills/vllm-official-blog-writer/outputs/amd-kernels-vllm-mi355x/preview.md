---
layout: post
title: "amd-kernels in vLLM: Day-0 FlyDSL Kernels for Agentic Serving on AMD Instinct MI355X"
author: "AMD and Inferact"
summary: "How vLLM integrates amd-kernels, a staging library of FlyDSL kernels on top of AITER, through per-model routes, and how the routes serve DeepSeek-V4.1-Flash, Kimi-K3.1-Pro and MiniMax-M3.1-Flash on MI355X for AgentX."
image: /assets/figures/2026-12-07-amd-kernels-vllm-mi355x/amd-kernels-layers.png
tags:
  - performance
  - kernels
  - amd
  - rocm
  - agentic
---

vLLM now calls [amd-kernels](https://github.com/Inferact/amd-kernels), a library of FlyDSL kernels for AMD Instinct™ MI355X, through one shared mechanism: per-model *routes* that replace a stock kernel with a tuned one only at the token counts where it measured faster. On the AgentX benchmark, the routes raise total throughput per GPU at [TODO] tokens/s/user P90 interactivity by **[TODO]%** for DeepSeek-V4.1-Flash (DEP8, 8× MI355X), **[TODO]%** for Kimi-K3.1-Pro (TP8/DCP8, 8× MI355X) and **[TODO]%** for MiniMax-M3.1-Flash (TP4, 4× MI355X), each against the same image and recipe with the stock kernels.

The integration landed on vLLM main in [#69415](https://github.com/vllm-project/vllm/pull/69415), together with its first user, DeepSeek-V4.1-Flash at DEP8 (21 routes), and the ROCm image installs a pinned amd-kernels release ([#70981](https://github.com/vllm-project/vllm/pull/70981)). The routes for Kimi-K3.1-Pro ([#69172](https://github.com/vllm-project/vllm/pull/69172)) and MiniMax-M3.1-Flash ([#67850](https://github.com/vllm-project/vllm/pull/67850)) are in review; today they ship in the model images `vllm/vllm-openai-rocm:kimi-k31-020490a` and `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`, which the InferenceX AgentX runs for these models use.

This post explains what amd-kernels is, the contract between it and vLLM, how a route decides whether to run, what the routes cover in each of the three models, and how they perform on AgentX.

## What amd-kernels is

New models arrive with new shapes, dtypes and fusion opportunities, and day-0 support on AMD GPUs needs kernels for them before they can land in [AITER](https://github.com/ROCm/aiter), the ROCm kernel library vLLM already uses. amd-kernels is the staging area for those kernels. Most of them are AITER kernels with small changes for a new model's shapes, dtypes or fusions, and each file names the AITER file or PR it came from. Once the change is merged upstream, vLLM calls AITER directly and the copy in amd-kernels is deleted. The library serves vLLM only, and its Python API follows what vLLM's model code needs.

A few rules keep the library small and reviewable ([README](https://github.com/Inferact/amd-kernels/blob/c6f54379fc8d925e6467241393202e207730ad91/README.md)):

- **gfx950 and FlyDSL only.** Kernels target MI355X and MI350X and are written in [FlyDSL](https://github.com/ROCm/FlyDSL): no Triton, Gluon or HIP sources. FlyDSL covers tile-level ops, direct buffer loads, LDS DMA, MFMA and inline assembly, so one language gives one set of tools and tests.
- **The torch reference is the contract.** Each op has one `reference.py` that states where each rounding and quantization happens and what tolerance the tests use. Tests run the served shapes, including the padding rows of CUDA graph batch sizes. This follows [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed).
- **One kernel per served shape is allowed.** The best tile, pipeline depth and MFMA interleaving differ between shapes, so a new shape may get its own copy instead of another branch in a shared kernel. Names carry the computation and the shape, for example `moe/mxfp4_h6144_i768_e128_top4`.
- **Every variant compiles before serving.** Entries warm themselves up during vLLM's warm-up and CUDA graph capture, and a compile watch reports any kernel compiled later, with its call site.
- **Deterministic outputs.** No atomic adds into outputs: split-K and expert partials are summed in a fixed order, so results reproduce bit for bit run to run.

The repository started on November 11, 2026. Its kernels are grouped into 11 categories (attention, MoE, GEMM, indexer, collectives, norm, sampling and others) and 38 op families.

## The op-entry contract

vLLM never imports a kernel package. [amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18) settled one convention for how callers reach a kernel, documented in the [op entries guide](https://github.com/Inferact/amd-kernels/blob/c6f54379fc8d925e6467241393202e207730ad91/docs/op_entries.md), and moved every kernel family onto it:

- **Category** (`amd_kernels.attention`, `amd_kernels.moe`, ...): the only module callers import. It re-exports its families and holds no logic, so importing it imports no FlyDSL code.
- **Family** (`<category>/<op>_common`): the op entry. A `Routes` table maps a shape key to the shape package that serves it, imported on first use.
- **Shape package**: the FlyDSL kernel for one shape, with its host code, `reference.py` and README.

Each entry gives the caller three functions. `<op>_blocker(...)` takes the same arguments as the op and reads host metadata only (shapes, dtypes, strides), so it adds no GPU synchronization and is safe during graph capture. It returns `None` when a kernel serves the call *and* beats the path the caller would otherwise run, or the reason it does not. The second half matters: the row counts where each kernel measured faster than vLLM's stock path live in the library (`Rows`), so vLLM does not keep its own copy of those tables. `prepare_<op>(...)`, for ops that bind a weight or build state, takes the weight in the checkpoint's layout, moves it into the kernel's layout, builds workspaces and communicators, compiles every variant, and returns a `Prepared` handle or a reason. The op itself runs the kernel.

![Three layers: vLLM model code with per-model routes and call sites; amd-kernels op entries with prepare, blocker and Routes table; FlyDSL shape packages; plus the stock fallback path and the kernel lifecycle from AITER to amd-kernels and back to AITER](./assets/figures/2026-12-07-amd-kernels-vllm-mi355x/amd-kernels-layers.svg)

*Figure 1: How vLLM reaches an amd-kernels kernel. vLLM imports only the category module and asks the op entry; any call the entry declines runs vLLM's stock AITER, Triton or torch path. Right: a kernel moves back to AITER once its changes are merged upstream.*

## Routes: how vLLM calls amd-kernels

On the vLLM side, a *route* replaces one stock kernel, or a chain of them, with one amd-kernels op. [#69415](https://github.com/vllm-project/vllm/pull/69415) adds the shared pieces, independent of any model:

- **`KernelConfig.amd_kernels`**, set with `--kernel-config '{"amd_kernels": {...}}'`: `enabled` (default `true`), `disabled_routes`, and two DeepSeek-V4.1 keys. The compile-cache factors include the active routes and the installed amd-kernels revision, so a cached graph never mixes kernels from two configurations.
- **`AmdKernelsRoutes`** (`vllm/model_executor/amd_kernels_routes.py`): a model declares its route names and the prerequisites between them once. At model construction the routes resolve from the user's switches, the platform (ROCm gfx950 with `amd_kernels` importable) and the prerequisites, and the server logs the result, for example `amd_kernels routes (deepseek_v41): rope_insert, norm_dual, ...`.

Everything is off unless the package imports on gfx950, so other GPUs and other models are untouched, and `amd_kernels` is imported lazily only after a route is on.

At a call site the replacement is explicit. No module is patched and no method is replaced: the model binds each route's handle at load and branches on it where the stock kernel would run. This is DeepSeek-V4.1's attention `wq_b` projection on main (`vllm/models/deepseek_v41/amd/rocm.py`):

```python
def _wq_b_proj(self, qr, qr_scale=None):
    if self.akr is not None:
        # amd_kernels route `wq_b` (gemm.mxfp8_linear)
        q = akr_attn.wq_b(self, qr)
        if q is not None:
            return q
    return super()._wq_b_proj(qr, qr_scale)
```

Every decision is made where it is safe under CUDA graphs and data parallelism (Figure 2):

- **Load time.** A route whose prerequisite is off, or whose `prepare_<op>` returns a reason, is taken out for the whole process with one warning (`amd_kernels route X disabled: <reason>`). Before graph capture, a warm-up runs every linear layer at the token buckets above the captured sizes plus a few prefill-sized steps (`prefill_warmup`, about 90 s of extra startup for DeepSeek-V4.1), so FlyDSL never compiles a variant while serving.
- **Every step.** The blocker sees the static, padded row count, so a captured graph takes one branch. Routes that run collectives, such as the fused expert-parallel MoE, decide on the largest row count in the data-parallel group so all EP ranks take the same branch. A declined call runs the stock kernel and logs the reason once.

![Load-time checks (route on, prerequisites on, prepare returns a handle, warm-up) and per-step checks (static row count, DP-group maximum for collective routes, blocker returns None) leading to the amd-kernels op or the stock kernel](./assets/figures/2026-12-07-amd-kernels-vllm-mi355x/amd-kernels-route.svg)

*Figure 2: One route from load time to every step. A "no" at load time keeps the stock kernel for the process; at run time, only for that call.*

To compare with the stock kernels, or to isolate one route:

```bash
# stock kernels only
--kernel-config '{"amd_kernels": {"enabled": false}}'
# every route except the fused EP8 MoE
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8"]}}'
```

The vLLM ROCm image installs the amd-kernels release this vLLM version was validated with (`AMD_KERNELS_TAG` in `docker/Dockerfile.rocm`, `v20261203.00+f439e0c` on main today). amd-kernels needs AITER 0.1.29.post1 or newer with FlyDSL 0.5.0.

## DeepSeek-V4.1-Flash: 21 routes at DEP8

DeepSeek-V4.1-Flash is served with attention data parallelism and expert parallelism on eight GPUs (DEP8: `--data-parallel-size 8 --enable-expert-parallel --moe-backend aiter_mega_moe`). Its 21 routes cover nearly every kernel of a decode step: the attention projections and KV path, sparse MLA and its top-512 indexer, the mHC residual-stream seams, the router, shared and routed experts, the LM head, and the DSpark draft model. Several replace a chain of stock kernels with one launch, such as `kv_score`, which merges the compressor score and the indexer weight projection into one GEMM, or `mhc_wo_b`, which runs `wo_b` with the attention post-mix as its epilogue.

![The 21 DeepSeek-V4.1-Flash routes grouped into attention, mHC, MoE, and LM head plus DSpark draft, each with the token rows it serves](./assets/figures/2026-12-07-amd-kernels-vllm-mi355x/dsv41-routes.svg)

*Figure 3: Where the 21 routes run and the row counts each serves (from `docs/features/amd_kernels.md` for amd-kernels `v20261203.00+f439e0c`). Routes serve decode-sized steps of up to 1024 rows; prefill-sized steps keep the stock kernels.*

The largest single route is `fused_ep8`. Under MegaMoE, the routed experts of each layer run as one persistent launch per rank: MXFP8 quantization, dispatch, the first GEMM with clamped SwiGLU, the second GEMM and the combine. It reads the expert weights MegaMoE already holds, without a copy, and MegaMoE stays the fallback for every call, including steps above 1024 rows per rank. The same route runs the three DSpark draft layers.

Accuracy is unchanged within run-to-run noise ([#69415](https://github.com/vllm-project/vllm/pull/69415), DEP8 on 8× MI355X, DSpark with five draft tokens and real rejection sampling):

| Evaluation | Routes on | Routes off / vLLM main |
|---|---|---|
| GSM8K strict-match (InferenceX eval, 1,319 questions) | 0.9727, 0.9742 (two runs) | 0.9773 (routes off) |
| DSpark mean acceptance length during GSM8K | 3.948 | 3.933 (routes off) |
| GPQA-Diamond, mean ± std over three sampled runs | 0.8519 ± 0.0077 | 0.8544 ± 0.0102 (main at `f10d8e4c45`) |

In the InferenceX AgentX recipe for MI355X, the routes are on at the DEP8 points (concurrency 256, 512 and 1024), the high-throughput end of the curve. The TP2 and TP4 points keep the stock path they were tuned on. The InferenceX image also applies a static expert placement (`expert_perm`, 49 expert slots per rank), which is not part of #69415 and not yet on main.

## Kimi-K3.1-Pro: TP8 with decode context parallelism

Kimi-K3.1-Pro runs on one node at TP8 with decode context parallelism (DCP8), DSpark speculative decoding and a CPU KV-cache tier from concurrency 16. [#69172](https://github.com/vllm-project/vllm/pull/69172) adds ten routes: `attention`, `indexer`, `kda`, `moe`, `gemm`, `norm`, `collectives`, `draft`, `sampling` and `overlap`. They cover the DSA attention and its MXFP4 indexer under DCP, the KDA linear-attention layers in decode and chunked prefill, the latent MoE with its all-reduce, AttnRes all-reduce and RMSNorm, the vocabulary-sharded embedding and LM-head logits exchange, the DSpark drafter and sampling.

Two details show how the routes stay where they help. The KDA prefill route declines mixed decode and prefill steps with fewer than 10,240 prefill tokens, where it measured 0.72–0.98× of the stock path, while pure prefill runs 1.2–1.9× faster per layer call. The `moe` route serves up to 192 rows per step and the attention routes up to 256, the sizes their kernels were measured at; larger steps keep the stock kernels.

With every route on, GSM8K at concurrency 16 scores 99.2% with a mean acceptance length of 4.005, against 99.2% and 4.04 with every route off (250 questions, real acceptance; [#69172](https://github.com/vllm-project/vllm/pull/69172)). The PR builds on the `k31-amd-tracking` branch that holds the Kimi-K3.1 model code for MI355X; until it merges, the routes ship in `vllm/vllm-openai-rocm:kimi-k31-020490a`, the image that the [vLLM Kimi-K3.1-Pro recipe](https://github.com/vllm-project/vllm/blob/cf1f2823a1e34d5087c0926b27d7028d6166acdd/recipes/models/moonshotai/Kimi-K3.1-Pro.yaml) and the InferenceX AgentX runs use. In the AgentX recipe the routes are off at concurrency 1, which runs without DCP because the DSA and draft routes need DCP equal to TP, and on from concurrency 4 up. At concurrency 4 two more amd-kernels launches for the specialized decode path are also on (`VLLM_KIMI_AKR_K1`, `VLLM_KIMI_AKR_K2`).

## MiniMax-M3.1-Flash: TP4

MiniMax-M3.1-Flash serves the `amd/MiniMax-M3.1-Flash-Quark-MXFP4` checkpoint on four GPUs. [#67850](https://github.com/vllm-project/vllm/pull/67850) adds ten routes: `gemm`, `moe`, `qkv`, `attention`, `indexer`, `norm`, `draft`, `sampling`, `top_p` and `sp_prefill`. Among them:

- **`moe`**: the whole MoE block on one MXFP4 kernel for its shape (`moe/mxfp4_h6144_i768_e128_top4`), followed by the stock TP all-reduce.
- **`qkv`**, **`attention`** and **`indexer`**: the QKV GEMM with norms, RoPE and NVFP4 KV inserts in one step, sparse decode and prefill on the NVFP4 cache, and the top-16 indexer inside the same layer's sparse decode.
- **`norm`**: the TP4 all-reduce, residual add and Gemma RMSNorm as one op at both sites of each layer.
- **`sp_prefill`**: sequence-parallel prefill from 4,096 tokens, where each rank keeps a shard of the residual stream and the layer's all-reduces become hand-offs.
- **`draft`**, **`sampling`** and **`top_p`**: the DSpark drafter on a fused TP4 block, batch-sharded sampling and the top-p chain in one launch.

The vLLM tree in `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`, which the InferenceX AgentX runs for this model use, equals the PR before its merge with main. [TODO: accuracy check with routes on vs. off, e.g. GSM8K and DSpark acceptance length.]

## AgentX results

[AgentX](https://vllm.ai/blog/2026-09-08-vllm-agentx) replays real coding-agent session traces with long, highly shared prefixes, so it stresses both prefill with cache reuse and high-concurrency decode. We ran each model's InferenceX MI355X recipe twice on the same image: once as shipped, with the amd-kernels routes on, and once with every route off. Each point is one 3,600-second run after a full warm-up, with the synthetic acceptance length from the InferenceX golden curve. Setup details are in the [benchmark notes](#benchmark-notes).

[TODO: Figure 4, `agentx-onoff.png` from `src/plot_agentx.py`: total tokens/s/GPU vs. P90 interactivity, routes on vs. off, one panel per model.]

| Model | Layout | Concurrency | P90 interactivity, on / off (tokens/s/user) | Total tokens/s/GPU, on / off | Change |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | DEP8 | 256 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 512 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 1024 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| Kimi-K3.1-Pro | TP8/DCP8 | 4 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 16 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 32 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 48 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| MiniMax-M3.1-Flash | TP4 | 4 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 16 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 32 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |
| | | 64 | [TODO] / [TODO] | [TODO] / [TODO] | [TODO] |

[TODO: one or two sentences per model on where the gain comes from, e.g. which routes dominate at which concurrency, backed by a profile or a route ablation.]

On the public [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) AgentX curves, these images place vLLM on MI355X as follows ([TODO: snapshot date and run IDs]):

[TODO: Figure 5, InferenceX public curves for the three models with the MI355X vLLM points marked, and the comparison the post makes (e.g. against the same model on NVIDIA B300 or another MI355X engine), with the dashboard link and snapshot date in the caption.]

| Model | Comparison | Metric at [TODO] tokens/s/user P90 interactivity | MI355X vLLM | [TODO: comparison system] |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |
| Kimi-K3.1-Pro | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |
| MiniMax-M3.1-Flash | [TODO] | Total tokens/s/GPU | [TODO] | [TODO] |

## Run it

DeepSeek-V4.1-Flash runs on vLLM main with the ROCm image built from it, which includes amd-kernels. The routes are on by default; this is the DEP8 command validated in [#69415](https://github.com/vllm-project/vllm/pull/69415):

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

At startup every rank logs the active routes, for example `amd_kernels routes (deepseek_v41): ...` and `fused_ep8 on 40 layers`.

For Kimi-K3.1-Pro and MiniMax-M3.1-Flash, use the model images until their PRs merge, with the InferenceX recipes as the reference serving configuration:

```bash
docker pull vllm/vllm-openai-rocm:kimi-k31-020490a
docker pull vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1
```

- [Kimi-K3.1-Pro MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/kimik3.1/vllm/mi355x-fp4-mtp/agentic.yaml): set `VLLM_KIMI_AKR=0` to turn every route off.
- [MiniMax-M3.1-Flash MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/vllm/mi355x-fp4/agentic.yaml): add `--kernel-config '{"amd_kernels":{"enabled":false}}'` to turn every route off.
- [DeepSeek-V4.1-Flash MI355X AgentX recipe](https://github.com/SemiAnalysisAI/InferenceX/blob/8a4bef40012d6f4fc906eb8dced7771e3728d31f/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml) (`override_dep8_*` points).

The route tables, defaults and configuration keys are in [docs/features/amd_kernels.md](https://github.com/vllm-project/vllm/blob/cf1f2823a1e34d5087c0926b27d7028d6166acdd/docs/features/amd_kernels.md).

## What comes next

- **Kimi-K3.1-Pro and MiniMax-M3.1-Flash on main.** Both PRs are in review. They predate `AmdKernelsRoutes` and keep their own route tables (`akr_config.py`), while the user-facing switch, `--kernel-config '{"amd_kernels": ...}'`, is already the same.
- **More of the DeepSeek-V4.1 DEP8 stack.** Keeping the amd-kernels serving transient free without the extensible KV cache ([#71249](https://github.com/vllm-project/vllm/pull/71249)) and online EPLB on the fused EP8 route ([#71043](https://github.com/vllm-project/vllm/pull/71043)) are in review.
- **Back to AITER.** Kernels move upstream into AITER as their changes merge there, and vLLM then calls AITER directly. If you build on a kernel from amd-kernels, the [downstream-use issue](https://github.com/Inferact/amd-kernels/issues/33) is where to tell us.

## Acknowledgements

amd-kernels and its vLLM integration are the work of Taoyu Zhu (Inferact), Shanshan Shen (AMD), Fangzhou Ai (AMD), Felix Li (AMD), Chao Xu (AMD), Yichao Zhu (AMD) and Seungrok Jung (AMD). We thank the [AITER](https://github.com/ROCm/aiter) and [FlyDSL](https://github.com/ROCm/FlyDSL) teams, whose kernels and compiler every kernel here builds on, the authors of [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed) for the kernel contract the library follows, and SemiAnalysis for the AgentX benchmark. [TODO: reviewers and anyone else to thank.]

## Benchmark notes

- **Hardware.** [TODO: node type, CPU, host memory] with 8× AMD Instinct™ MI355X (288 GB HBM3E) GPUs.
- **Images.** DeepSeek-V4.1-Flash: `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616` [TODO: or a main nightly after #69415, with its date]. Kimi-K3.1-Pro: `vllm/vllm-openai-rocm:kimi-k31-020490a`. MiniMax-M3.1-Flash: `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`.
- **Recipes.** InferenceX at [`8a4bef4`](https://github.com/SemiAnalysisAI/InferenceX/tree/8a4bef40012d6f4fc906eb8dced7771e3728d31f): the DeepSeek-V4.1-Flash `override_dep8_*` points, the Kimi-K3.1-Pro and MiniMax-M3.1-Flash agentic points. "Routes off" is the same recipe with `--kernel-config '{"amd_kernels":{"enabled":false}}'` (Kimi-K3.1-Pro: `VLLM_KIMI_AKR=0`). [TODO: for DeepSeek-V4.1-Flash, state whether the routes-off run keeps the static expert placement.]
- **Workload.** AgentX traces replayed with the InferenceX client (agentx-harness [TODO: version]), full warm-up, one 3,600-second measurement per point, synthetic acceptance lengths from the InferenceX golden curves ([TODO: values per model]).
- **Metrics.** Total tokens/s/GPU counts input and output tokens; P90 interactivity is the reciprocal of the P90 inter-token latency and excludes time to first token.

## Disclaimer

Testing by [TODO: team] as of [TODO: date], measuring AgentX throughput and P90 interactivity on AMD Instinct™ MI355X platforms.

**Hardware Configuration**

- MI355X: [TODO: CPU, e.g. 2× AMD EPYC™ 9575F 64-Core Processors] server with 8× AMD Instinct™ MI355X (288GB, 1400W) GPUs, [TODO: NPS, memory, BIOS]

**Software Configuration**

[TODO: OS and kernel], ROCm [TODO], PyTorch [TODO], vLLM [TODO: version string per image], AITER 0.1.29.post1, FlyDSL 0.5.0, amd-kernels [TODO: tag per image]

Server manufacturers may vary configurations, yielding different results. Performance may vary based on configuration, software, vLLM version, and the use of the latest drivers and optimizations.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

Results shown are from specific test configurations and may vary based on workload, model, and system configuration.

AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, AMD ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. PyTorch, the PyTorch logo, vLLM, and any related marks are trademarks of The Linux Foundation. All other trademarks and product names referenced in this publication, including DeepSeek, Kimi, MiniMax, InferenceX and Hugging Face, are the property of their respective owners.

© 2026 Advanced Micro Devices, Inc. All rights reserved.
