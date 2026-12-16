---
layout: post
title: "AMD-Kernels in vLLM: Choosing the Faster Kernel at Every Batch Size on AMD Instinct MI355X"
author: "AMD and Inferact"
summary: "vLLM now calls amd-kernels, FlyDSL kernels staged on top of AITER, through per-model routes that pick the faster kernel per batch size. How it works, and what it does for MiniMax-M3.1-Flash on AgentX on MI355X."
image: /assets/figures/2026-12-16-amd-kernels-vllm-mi355x/kernel-shape.png
tags:
  - performance
  - kernels
  - amd
  - rocm
  - agentic
---

When you serve DeepSeek-V4.1-Flash, the same GPU may see 16 token rows in one decode step and hundreds in the next. The weights have not changed, but the fastest way to run an operation can: on AMD Instinct™ MI355X, a tuned FlyDSL projection is quicker at 16 rows, and the existing AITER path is quicker at 768. You want the server to make that choice as the workload changes.

[vLLM #69415](https://github.com/vllm-project/vllm/pull/69415) brings this to upstream vLLM through [amd-kernels](https://github.com/Inferact/amd-kernels), an Inferact and AMD effort built on [AITER](https://github.com/ROCm/aiter): vLLM picks a tuned kernel for one operation and keeps the existing one for the next. The first user is DeepSeek-V4.1-Flash on eight MI355X GPUs (DEP8). MiniMax-M3.1-Flash uses the same mechanism in its model image, and on AgentX that image raised P90 interactivity by **82–92%** at concurrency 16 to 64, with **3.5–25%** more throughput per GPU.

## Why specialize per shape

When a new model ships, AITER usually has general kernels for it: one code path serves every shape. On MI355X, a kernel written for one model's shapes is often much faster, because of how the CDNA4 architecture computes and waits:

- **Small matrix instructions.** A CDNA4 MFMA computes a 16×16 or 32×32 tile; an NVIDIA SM100 `tcgen05.mma` computes up to 256×256. With no TMA, warp specialization or tensor memory, each wave issues its own loads and keeps operands and accumulators in its own registers, so every kernel is built from many fine-grained instructions.
- **In-order wait counters.** With no hardware scoreboard, a wave waits on `vmcnt` (global loads and stores) and `lgkmcnt` (LDS reads and scalar loads). Both count in issue order, so waiting for one load means waiting for everything issued before it.

Tuning on CDNA4 is therefore mostly instruction scheduling: placing loads, LDS reads and MFMAs so that data movement hides under the matrix unit. The best schedule changes with the matrix and tile size, and a change that helps one shape can hurt another. One kernel per shape lets each schedule be pushed to the limit without risk to the others: specialize, don't generalize.

An FP8 MFMA keeps the matrix unit busy for 32 cycles, and the ideal schedule issues one load after every MFMA to hide under it (Figure 1). In our GEMM main loop, replacing ping-pong panels, whose loads were bunched behind a `vmcnt` wait, with a ring buffer that prefetches three steps ahead cut the average from 62.3 to 37.6 cycles per MFMA (floor 32). In a BF16 GEMM epilogue, writing each 16-row block as soon as it is done hides 45 of 48 stores under the last MFMAs: 20,341 to 16,940 cycles, 17% fewer, with bit-identical results. Reorderings this specific to one tile are hard to express in a general kernel.

![Two schedules of the same GEMM instructions on MI355X. Main loop: loads bunched behind a vmcnt wait leave the matrix unit idle (62.3 cycles per MFMA); a ring buffer with one load after each MFMA keeps it busy (37.6 cycles per MFMA, floor 32). Epilogue: overlapping 45 of 48 stores with the last MFMAs cuts 20,341 cycles to 16,940](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/mfma-schedule.svg)

*Figure 1: The same instructions in a different order. Left: the GEMM main loop before and after the ring-buffer schedule. Right: overlapping the epilogue stores with the last MFMAs.*

## What amd-kernels is

amd-kernels is where these per-shape kernels are staged before they land in AITER: mostly AITER kernels adapted for a new model, each naming the AITER file or PR it came from. Once an equivalent is merged upstream, vLLM calls AITER directly and the copy is deleted. Its [rules](https://github.com/Inferact/amd-kernels/blob/ce97074/README.md) keep it small: gfx950 (MI355X, MI350X) and [FlyDSL](https://github.com/ROCm/FlyDSL) only; one torch reference per op as the correctness contract; one kernel per served shape allowed; every variant compiled before serving; and no atomic adds into outputs, so results reproduce bit for bit.

vLLM never imports a kernel directly. Since [amd-kernels#18](https://github.com/Inferact/amd-kernels/pull/18), it goes through an *op entry* ([guide](https://github.com/Inferact/amd-kernels/blob/ce97074/docs/op_entries.md)) that maps the call's shape key to a FlyDSL *shape package*. `<op>_blocker(...)` reads host metadata only, so it is safe during graph capture, and returns `None` only when a kernel serves the call **and** measured faster than vLLM's stock path at that row count; those row ranges live in the library, not in vLLM. `prepare_<op>(...)` converts a weight to the kernel's layout, builds workspaces and compiles every variant at load time.

![Three layers: vLLM model code with per-model routes and call sites; amd-kernels op entries with prepare, blocker and Routes table; FlyDSL shape packages; plus the stock fallback path and the kernel lifecycle from AITER to amd-kernels and back to AITER](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/amd-kernels-layers.svg)

*Figure 2: How vLLM reaches an amd-kernels kernel. Any call the entry declines runs vLLM's stock AITER, Triton or torch path. Right: a kernel's way back to AITER.*

## How vLLM picks a route

Which kernel is faster depends on the batch. In DeepSeek-V4.1's sparse multi-head latent attention (MLA), the FlyDSL kernel, which also folds in the inverse rotary embedding and the MXFP8 output quantization, takes **14.6 µs** at 64 rows against **20.7 µs** for AITER Triton plus the separate conversion. The fused query and KV input projection (`wq_a` + `wkv`) wins at 16 rows (**5.78 µs** vs **7.01 µs**) but loses at 768 (**22.53 µs** vs **20.71 µs**), so its blocker hands those rows back to AITER.

![Two DeepSeek-V4.1-Flash operator latency sweeps on one MI355X: FlyDSL lowers sparse MLA latency at every measured row count, while the existing projection path wins at 768 rows](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/kernel-shape.svg)

*Figure 3: Per-operation graph-replay microbenchmarks on one MI355X, not serving throughput. Left: against AITER Triton sparse MLA plus cast and quantization. Right: against the vLLM Triton quantizer plus AITER 0.1.29's block-scaled GEMM. Data from the [sparse MLA](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/README.md#performance) and [Q/KV projection](https://github.com/Inferact/amd-kernels/blob/ce97074/amd_kernels/gemm/mxfp8_n1792_k5120/README.md#performance) READMEs.*

The same holds inside amd-kernels, where the host picks a main loop by the row count M. The MXFP8 GEMM with N = 2048+128 and K = 7168 reads operands straight into registers for small decode batches, where staging them in LDS would be pure overhead, and splits larger ones across four waves that share operands in LDS: seven main-loop and epilogue combinations from M = 1 to 32,768. Each boundary is measured. A dedicated main loop cut M = 129 from 27.9 µs to 16.2 µs, while deeper prefetching, which speeds up decode, slows prefill by 1–19%. The blocker's row range is the outermost boundary: beyond it, the stock path wins.

In vLLM, the choice is made per **route**: a named choice at a model call site, replacing one operation or a chain. #69415 adds `KernelConfig.amd_kernels` (`--kernel-config '{"amd_kernels": {...}}'`, on by default) and `AmdKernelsRoutes`, where a model declares its routes and their prerequisites. Routes are active only on ROCm gfx950 with `amd_kernels` importable, so other platforms are untouched. At each call site the branch is explicit; nothing is patched:

```python
def _wq_b_proj(self, qr, qr_scale=None):
    if self.akr is not None:
        # amd_kernels route `wq_b` (gemm.mxfp8_linear)
        q = akr_attn.wq_b(self, qr)
        if q is not None:
            return q
    return super()._wq_b_proj(qr, qr_scale)
```

Row limits apply to the padded token rows of a call, so a captured CUDA graph takes the same branch on every replay. Some routes depend on others: `wq_b` consumes the MXFP8 output of `norm_dual`, so it is off when `norm_dual` is. Some must agree across GPUs: `fused_ep8` runs token dispatch, both routed-expert GEMMs and the combine in one launch, so if any rank in the data-parallel group exceeds 1,024 rows, the whole group takes the regular MegaMoE path. A route whose `prepare_<op>` fails is turned off with one warning, and a warm-up compiles every variant before graph capture. The [route documentation](https://docs.vllm.ai/en/latest/features/amd_kernels/) lists every route with its row range and prerequisites.

![Load-time checks (route on, prerequisites on, prepare returns a handle, warm-up) and per-step checks (static row count, DP-group maximum for collective routes, blocker returns None) leading to the amd-kernels op or the stock kernel](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/amd-kernels-route.svg)

*Figure 4: One route from load time to every step.*

## MiniMax-M3.1-Flash on MI355X

MiniMax-M3.1-Flash serves the MXFP4 checkpoint at TP4 on four GPUs. [#67850](https://github.com/vllm-project/vllm/pull/67850), in review, adds ten routes (Figure 5), from the whole MoE block in one kernel to the DSpark drafter. They ship in `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`.

![The ten MiniMax-M3.1-Flash routes in three groups: attention (gemm, qkv, attention, indexer), MoE and norms (moe, norm, sp_prefill), and draft and sampling (draft, sampling, top_p), with their prerequisites](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/minimax-routes.svg)

*Figure 5: The ten MiniMax-M3.1-Flash routes, what each replaces and which routes it needs.*

Measured per operation on MI355X against the stock path (microbenchmarks, not serving throughput):

| Route | What runs in one kernel | Speedup over the stock path |
|---|---|---|
| `moe` | routed experts + shared expert | decode 1.28–1.45×, prefill 1.39–2.04× |
| `qkv` | QKV GEMM + norms + RoPE + KV insert | 1.11× / 1.25× / 1.21× at 8 / 256 / 1,024 rows |
| `attention` | sparse attention decode, 1 to 128 requests | 1.37–1.82× |
| `indexer` | decode scoring + top-16 | 1.27–1.41× at 32K context, 1.32–1.37× at 192K |
| `norm` | TP4 all-reduce + residual add + RMSNorm | 1.33× at 8 rows; 1.91× after the MoE block at 8 rows |
| `sp_prefill` | MoE-tail sum + reduce-scatter + norm in prefill | 1.39× at 4,096 tokens, 1.42× at 32,768 |

Turning the routes on leaves model accuracy unchanged: in the InferenceX CI runs below, GSM8K stays within run-to-run variation of the stock kernels.

## What the serving measurements show

How much of a kernel gain reaches the user depends on which routes the workload exercises and how much time goes elsewhere. [InferenceX #4866](https://github.com/SemiAnalysisAI/InferenceX/pull/4866) ran MiniMax-M3.1-Flash at TP4 on four MI355X GPUs with a vLLM nightly that had no amd-kernels; [#5035](https://github.com/SemiAnalysisAI/InferenceX/pull/5035) moved it to `minimax-m31-flash-75bc8cf1`: the same vLLM commit (`4fab5a074`) plus the MiniMax-M3.1 ROCm serving stack and amd-kernels, with all ten routes on.

![MiniMax-M3.1-Flash AgentX curves before and after the amd-kernels image: the after curve lies up and to the right at every concurrency from 1 to 64](/assets/figures/2026-12-16-amd-kernels-vllm-mi355x/minimax-agentx.svg)

*Figure 6: Total tokens per second per GPU against P90 interactivity, InferenceX CI runs [42224368840](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42224368840) (before) and [43171131215](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43171131215) (after), one 3,600-second run per point.*

The new curve sits up and to the right at every concurrency, and the gain grows with load: at concurrency 16, 32 and 64, P90 interactivity rises from 204.5 to 371.7, 133.9 to 248.8 and 59.7 to 114.7 tokens/s/user, and total throughput per GPU by 3.5%, 9% and 25% (to 112,879 tokens/s/GPU at concurrency 64). The comparison is not routes-only: #5035 also moved every point to the NVFP4 KV cache with DBO, dropped the c1–c8 mono-decode lane, put c32 on the CPU KV tier and turned on batch-sharded sampling, the settings the new serving stack was tuned with.

## Try it

Use a ROCm vLLM build that contains [the #69415 merge](https://github.com/vllm-project/vllm/commit/890899c762a48256ce48e1775f1ed8ac9cb7d435) and its pinned kernel package (`AMD_KERNELS_TAG` in `docker/Dockerfile.rocm`, `v20261207.03+84f1871` on main today; amd-kernels needs AITER 0.1.29.post1 or newer with FlyDSL 0.5.0). With `VLLM_ROCM_USE_AITER=1` and `amd_kernels` importable, the routes are on by default, the startup log lists the active ones, and `--kernel-config` turns them on or off, all at once or one by one:

```bash
# All routes (the default once amd-kernels is installed)
--kernel-config '{"amd_kernels": {"enabled": true}}'

# Stock kernels only, e.g. for a control run
--kernel-config '{"amd_kernels": {"enabled": false}}'

# All routes except some; a route whose prerequisite is disabled is off too
--kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep8", "lm_head"]}}'
```

MiniMax-M3.1-Flash takes the same switches in `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1`.

## Putting the fast path upstream

amd-kernels gives model-specific kernels a place to land, with vLLM picking them only where they win, while their equivalents move into AITER and the staged copies retire. Next come the MiniMax-M3.1-Flash routes on main, the route tests in CI ([#72408](https://github.com/vllm-project/vllm/pull/72408)), and kernel-by-kernel upstreaming. If you build on a kernel from amd-kernels, tell us in the [downstream-use issue](https://github.com/Inferact/amd-kernels/issues/33).

For each new kernel the bar is the same: show where it wins, verify correctness against the fallback, and measure throughput at the same interactivity. The goal is a fast path you can ship and a speedup your users can see.

## Acknowledgements

amd-kernels and its vLLM integration are the work of Taoyu Zhu (Inferact), Fangzhou Ai (AMD), Shanshan Shen (AMD), Felix Li (AMD), Chao Xu (AMD), Yichao Zhu (AMD), Seungrok Jung (AMD), Richard Li (AMD), Andy Luo (AMD), Zufa Yu (AMD), Lingpeng Jin (AMD) and Hattie Wu (AMD). We thank the AITER and FlyDSL teams, whose kernels and compiler every kernel here builds on, the [TokenSpeed kernels](https://github.com/lightseekorg/tokenspeed) authors for the kernel contract the library follows, and SemiAnalysis for AgentX.

## Disclaimer

Performance numbers in this blog are taken from SemiAnalysis InferenceX AgentX CI runs 42224368840 and 43171131215 and from the amd-kernels READMEs; accuracy numbers are taken from the linked vLLM pull requests. They were measured on AMD Instinct™ MI355X (gfx950, 288 GB HBM3E) systems with the images, recipes, serving flags and benchmark settings described in the linked InferenceX and vLLM pull requests and READMEs.

Server manufacturers may vary configurations, yielding different results. Performance may vary based on configuration, software, vLLM version, and the use of the latest drivers and optimizations.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

Results shown are from specific test configurations and may vary based on workload, model, and system configuration.

AMD, the AMD Arrow logo, AMD Instinct, AMD EPYC, AMD ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. PyTorch, the PyTorch logo, vLLM, and any related marks are trademarks of The Linux Foundation. All other trademarks and product names referenced in this publication, including DeepSeek, MiniMax, InferenceX and Hugging Face, are the property of their respective owners.

© 2026 Advanced Micro Devices, Inc. All rights reserved.
