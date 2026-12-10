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

When you serve DeepSeek-V4.1-Flash, the same GPU may see 16 token rows in one decode step and hundreds in the next. The weights have not changed, but the fastest way to run an operation can: on AMD Instinct™ MI355X, a tuned FlyDSL projection is quicker at 16 rows, and the existing AITER path is quicker at 768. You want the server to make that choice as the workload changes.

[vLLM #69415](https://github.com/vllm-project/vllm/pull/69415) brings this to upstream vLLM through [amd-kernels](https://github.com/Inferact/amd-kernels), an Inferact and AMD effort built on [AITER](https://github.com/ROCm/aiter). vLLM picks a tuned kernel for one operation and keeps the existing one for the next, within the same serving run. The first user is DeepSeek-V4.1-Flash on eight MI355X GPUs with data-parallel attention and expert parallelism (DEP8); Kimi-K3.1-Pro and MiniMax-M3.1-Flash use the same mechanism in their model images. On AgentX, the routes raise total throughput per GPU at [TODO] tokens/s/user P90 interactivity by **[TODO]%**, **[TODO]%** and **[TODO]%** for the three models, against the same image with the routes off.

## What amd-kernels is

Day-0 support for a new model needs kernels for its shapes, dtypes and fusions before those changes can land in AITER. amd-kernels is where they are staged: mostly AITER kernels adapted for a new model, each naming the AITER file or PR it came from. Once an equivalent is merged upstream, vLLM calls AITER directly and the copy is deleted. Its [rules](https://github.com/Inferact/amd-kernels/blob/ce97074/README.md) keep it small: gfx950 (MI355X, MI350X) and [FlyDSL](https://github.com/ROCm/FlyDSL) only; one torch reference per op as the correctness contract; one kernel per served shape allowed, so each shape can be tuned to its limit; every variant compiled before serving; and no atomic adds into outputs, so results reproduce bit for bit.

vLLM never imports a kernel directly. Since [amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18), every kernel is reached through an *op entry* ([guide](https://github.com/Inferact/amd-kernels/blob/ce97074/docs/op_entries.md)) that maps the call's shape key to a FlyDSL *shape package*. The entry answers two questions. `<op>_blocker(...)` takes the op's arguments, reads host metadata only (so it is safe during graph capture), and returns `None` only when a kernel serves the call **and** measured faster than vLLM's stock path at that row count; those row ranges live in the library, so vLLM keeps no copy of them. `prepare_<op>(...)` moves a weight from the checkpoint layout into the kernel's, builds workspaces and compiles every variant at load time.

![Three layers: vLLM model code with per-model routes and call sites; amd-kernels op entries with prepare, blocker and Routes table; FlyDSL shape packages; plus the stock fallback path and the kernel lifecycle from AITER to amd-kernels and back to AITER](/assets/figures/2026-12-10-amd-kernels-vllm-mi355x/amd-kernels-layers.svg)

*Figure 1: How vLLM reaches an amd-kernels kernel. Any call the entry declines runs vLLM's stock AITER, Triton or torch path. Right: a kernel's way back to AITER.*

## How vLLM picks a route

Which kernel is faster depends on the batch. Take two operations of the DeepSeek-V4.1 attention block. In sparse multi-head latent attention (MLA), the FlyDSL kernel folds the inverse rotary embedding and the MXFP8 output quantization into the attention kernel. At 64 rows it takes **14.6 µs**, against **20.7 µs** for AITER Triton plus the separate conversion: about 29% lower latency. The fused query and KV input projection (`wq_a` + `wkv`) tells a different story: the FlyDSL path wins at 16 rows (**5.78 µs** vs **7.01 µs**) but loses at 768 (**22.53 µs** vs **20.71 µs**), so its blocker hands those rows back to AITER. A fast kernel needs a dispatch rule as much as a good implementation, and that rule is the blocker's row range.

![Two DeepSeek-V4.1-Flash operator latency sweeps on one MI355X: FlyDSL lowers sparse MLA latency at every measured row count, while the existing projection path wins at 768 rows](/assets/figures/2026-12-10-amd-kernels-vllm-mi355x/kernel-shape.svg)

*Figure 2: Per-operation graph-replay microbenchmarks on one MI355X, not serving throughput. Left: against AITER Triton sparse MLA plus cast and quantization. Right: against the vLLM Triton quantizer plus AITER 0.1.29's block-scaled GEMM. Data from the [sparse MLA](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/README.md#performance) and [Q/KV projection](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md#performance) READMEs.*

In vLLM, the choice is made per **route**: a named choice at a model call site, replacing one operation or a chain. #69415 adds `KernelConfig.amd_kernels` (`--kernel-config '{"amd_kernels": {...}}'`, on by default) and `AmdKernelsRoutes`, where a model declares its routes and their prerequisites once. Routes are active only on ROCm gfx950 with `amd_kernels` importable, so other platforms and models are untouched, and the startup log lists the active ones. At each call site the branch is explicit; nothing is patched:

```python
def _wq_b_proj(self, qr, qr_scale=None):
    if self.akr is not None:
        # amd_kernels route `wq_b` (gemm.mxfp8_linear)
        q = akr_attn.wq_b(self, qr)
        if q is not None:
            return q
    return super()._wq_b_proj(qr, qr_scale)
```

Row limits apply to the padded token rows of a call, so a captured CUDA graph takes the same branch on every replay; request concurrency does not tell you which route a step uses. Some choices depend on neighbors: `wq_b` consumes the MXFP8 output of `norm_dual`, so it is off when `norm_dual` is. Some must agree across GPUs: `fused_ep8` runs token dispatch, both routed-expert GEMMs and the combine in one launch, so vLLM checks the **maximum** padded row count across the data-parallel group, and if one rank exceeds 1,024 rows the whole group takes the regular MegaMoE path. Anything unsafe to decide at run time is decided at load: a route whose `prepare_<op>` fails is turned off for the process with one warning, and a warm-up compiles every variant before graph capture. The [route documentation](https://docs.vllm.ai/en/latest/features/amd_kernels/) lists every route with its row range and prerequisites.

![Load-time checks (route on, prerequisites on, prepare returns a handle, warm-up) and per-step checks (static row count, DP-group maximum for collective routes, blocker returns None) leading to the amd-kernels op or the stock kernel](/assets/figures/2026-12-10-amd-kernels-vllm-mi355x/amd-kernels-route.svg)

*Figure 3: One route from load time to every step.*

## Three models on MI355X

**DeepSeek-V4.1-Flash (DEP8, on main).** Its 21 routes cover nearly every kernel of a decode step: attention projections and KV path, sparse MLA and its indexer, the mHC residual-stream seams, router, shared and routed experts, the LM head and the DSpark draft model. Several fuse a chain into one launch; the largest, `fused_ep8`, runs the routed experts of each layer as one persistent launch per rank (quantization, dispatch, both GEMMs, combine) on the weights MegaMoE already holds, with MegaMoE as the fallback.

![The 21 DeepSeek-V4.1-Flash routes grouped into attention, mHC, MoE, and LM head plus DSpark draft, each with the token rows it serves](/assets/figures/2026-12-10-amd-kernels-vllm-mi355x/dsv41-routes.svg)

*Figure 4: The 21 routes and the token rows each serves. Prefill-sized steps keep the stock kernels; `dense_gemm` (1–768 rows) and `wq_b` (769–1,024) split the range like the projection in Figure 2.*

**Kimi-K3.1-Pro (TP8 with DCP8).** [#69172](https://github.com/vllm-project/vllm/pull/69172) adds ten routes covering DSA attention and its MXFP4 indexer under decode context parallelism, the KDA linear-attention layers, the latent MoE, the AttnRes all-reduce, the sharded embedding and LM head, the DSpark drafter and sampling. The same rule as Figure 2 applies: KDA prefill declines mixed steps with fewer than 10,240 prefill tokens, where it measured 0.72–0.98× of stock, while pure prefill runs 1.2–1.9× faster per layer call. The PR merged on December 8 into `k31-amd-tracking`, the branch with the Kimi-K3.1 model code for MI355X; until that reaches main, the routes ship in `vllm/vllm-openai-rocm:kimi-k31-020490a`.

**MiniMax-M3.1-Flash (TP4).** [#67850](https://github.com/vllm-project/vllm/pull/67850), in review, adds ten routes for the MXFP4 checkpoint, including the whole MoE block on one kernel, QKV with norms, RoPE and NVFP4 KV inserts in one step, sparse attention with its top-16 indexer, the TP4 all-reduce fused with the residual add and RMSNorm, sequence-parallel prefill, and the DSpark drafter. It ships in `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`.

Turning the routes on leaves model accuracy unchanged: in the PR validations, GSM8K and GPQA-Diamond scores with the routes on stay within run-to-run variation of the stock kernels. [TODO: confirm for MiniMax-M3.1-Flash.]

## What the serving measurements show

How much of a kernel gain reaches the user depends on which routes the workload exercises and how much time goes to attention, expert communication, scheduling and token generation. To isolate the routes, we ran each model's InferenceX MI355X recipe on the same image with the routes on and off, keeping hardware, scheduler, KV cache, expert placement and speculative decoding fixed, and compared throughput per GPU at the same P90 interactivity alongside P90 time to first token.

[TODO: Figure 5, `agentx-onoff.png` from `src/plot_agentx.py`: total tokens/s/GPU vs. P90 interactivity, routes on vs. off, one panel per model.]

| Model | Concurrency | P90 interactivity, on / off (tokens/s/user) | Total tokens/s/GPU, on / off | P90 TTFT, on / off (s) |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash (DEP8) | 256 / 512 / 1024 | [TODO] | [TODO] | [TODO] |
| Kimi-K3.1-Pro (TP8/DCP8) | 4 / 16 / 32 / 48 | [TODO] | [TODO] | [TODO] |
| MiniMax-M3.1-Flash (TP4) | 4 / 16 / 32 / 64 | [TODO] | [TODO] | [TODO] |

[TODO: one or two sentences on where the gain comes from (which routes ran and dominate), and where these images sit on the public SemiAnalysis InferenceX curves, with the snapshot date.]

## Try it

Use a ROCm vLLM build that contains [the #69415 merge](https://github.com/vllm-project/vllm/commit/890899c762a48256ce48e1775f1ed8ac9cb7d435) and its pinned kernel package (`AMD_KERNELS_TAG` in `docker/Dockerfile.rocm`, `v20261207.03+84f1871` on main today; amd-kernels needs AITER 0.1.29.post1 or newer with FlyDSL 0.5.0). With `VLLM_ROCM_USE_AITER=1` and `amd_kernels` importable, the routes are on by default for a model that declares them, and the startup log lists the active ones. `--kernel-config` turns them on or off, all at once or one by one:

```bash
# All routes (the default once amd-kernels is installed)
--kernel-config '{"amd_kernels": {"enabled": true}}'

# Stock kernels only, e.g. for a control run
--kernel-config '{"amd_kernels": {"enabled": false}}'

# All routes except some; a route whose prerequisite is disabled is off too
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8", "lm_head"]}}'
```

Kimi-K3.1-Pro and MiniMax-M3.1-Flash take the same switches in `vllm/vllm-openai-rocm:kimi-k31-020490a` and `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`. The [route documentation](https://docs.vllm.ai/en/latest/features/amd_kernels/) lists the route names.

## Putting the fast path upstream

The projection in Figure 2 captures the idea: the tuned FlyDSL path at 16 rows, the existing AITER path at 768, and vLLM choosing as batches change. amd-kernels gives model-specific kernels a place to land while their equivalents move into AITER, where vLLM will call them directly and retire the staged copy. Next come the Kimi-K3.1-Pro and MiniMax-M3.1-Flash routes on main, the route tests in CI ([#72408](https://github.com/vllm-project/vllm/pull/72408)), and kernel-by-kernel upstreaming. If you build on a kernel from amd-kernels, tell us in the [downstream-use issue](https://github.com/Inferact/amd-kernels/issues/33).

For each new kernel the bar is the same: show where it wins, verify correctness against the fallback, and measure throughput at the same interactivity. The goal is a fast path you can ship and a speedup your users can see.

## Acknowledgements

amd-kernels and its vLLM integration are the work of Taoyu Zhu (Inferact), Fangzhou Ai (AMD), Shanshan Shen (AMD), Felix Li (AMD), Chao Xu (AMD), Yichao Zhu (AMD) and Seungrok Jung (AMD). We thank the AITER and FlyDSL teams, whose kernels and compiler every kernel here builds on, the [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed) authors for the kernel contract the library follows, and SemiAnalysis for AgentX. [TODO: reviewers and others to thank.]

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
