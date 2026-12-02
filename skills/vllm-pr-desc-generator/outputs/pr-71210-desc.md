**Title:** `[Stacked on #69097][ROCm][Bugfix][DSv4.1] amd_kernels prefill warm-up: walk the GEMM sizes largest first` (vllm-project/vllm#71210, draft)

<!-- markdownlint-disable -->

## Overview

The amd_kernels prefill warm-up (`akr_warmup.py`) calls every linear layer and the grouped `wo_a` at each of 272 AITER tuned-GEMM M buckets, from the smallest up. Every call allocates its output, and each output is larger than any block the caching allocator already holds, so it maps a new segment and keeps the old ones. On a DEP8 rank the 272 `wq_b` outputs (N = 32768, 328 MiB to 2 GiB) grow the torch cache to 180-191 GiB while 62 GiB is allocated, which brings every rank to 0-0.7 GiB of free memory. Torch's own allocations survive by freeing the cache and retrying, but allocations outside the caching allocator (hipBLASLt workspaces, kernel launches) do not, so startup fails at random: an OOM on one rank, or a warm-up that hangs on `HIPBLAS_STATUS_INTERNAL_ERROR`.

This PR walks the sizes largest first, so every later output reuses the first block. A size that fails no longer stops the smaller ones. The amd-kernels entry warm-up has the same order and gets the same change in Inferact/amd-kernels#28.

**Depends on #69097** (the amd_kernels routes and this warm-up) and must merge after it. This PR's own diff is its top commit.

## Claims

- Torch cache during the linear warm-up: 180-191 GiB -> 62-64 GiB per rank.
- Lowest free memory on any rank during the warm-up: 0.00-0.72 GiB -> 123.9-125.2 GiB.
- The warm-up covers the same sizes; only the order changes.

## Validation

**Unit test** (MI355X): `pytest tests/models/deepseek_v41/amd/test_amd_kernels_routes.py -k "warmup or transient"` → `4 passed`.
- New: `test_linear_warmup_reuses_its_largest_output`. A fake linear allocates `(m, 8192)` outputs at 64 sizes; the torch cache must grow by less than 2x the largest output. It fails with the old order (32x).
- `test_aux_hidden_state_deferral` fails on #69097 itself (`SimpleNamespace` has no `mono`) and is unchanged here.

**E2E**: 8×MI355X, DeepSeek-V4.1-Flash DEP8, SemiAnalysisAI/InferenceX#5195 recipe (all amd_kernels routes, `expert_plan_S49.npz`), startup to ready. Per-rank memory sampled every 20 ms during the warm-up:

| | torch cache after the linear warm-up | lowest free memory, 8 ranks | ready |
|---|---|---|---|
| #69097 | 180-191 GiB | 0.00-0.72 GiB | yes, this time |
| this PR | 62-64 GiB | 123.9-125.2 GiB | yes |

## Details

PyTorch's caching allocator serves a request from the smallest cached block that fits and splits it. An increasing sequence of sizes never fits a cached block, so each request calls `hipMalloc` and the freed blocks stay cached until `empty_cache`. Here the warm-up's own `empty_cache` runs only after the model steps. Walking largest first, the first output maps one block and every later output fits in it.

---

<details>
<summary> Pull Request Checklist </summary>

- [ ] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

🤖 Generated with [Claude Code](https://claude.com/claude-code)
