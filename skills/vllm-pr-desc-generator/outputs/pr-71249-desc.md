**Title:** `[Stacked on #69415][ROCm][Core] Keep the amd_kernels serving transient free without the extensible KV cache` (vllm-project/vllm#71249, draft)

<!-- markdownlint-disable -->

## Overview

Models with `amd_kernels` routes on need more torch memory growth while serving than the KV cache sizing measures: their kernels' workspaces and outputs are larger than the stock path's. With the extensible KV cache a model can raise `torch_reserve_growth_bytes` at warmup and the sizing keeps that much free. Without it, the KV cache is sized from the profile run before warmup, so that headroom is lost. The extensible KV cache is off whenever a KV connector registers the cache (on ROCm: NIXL, Mooncake, MoRIIO, UMBP), and on DeepSeek-V4.1 DEP8 with UMBP offloading the KV cache took the headroom and a rank failed to allocate an attention output while serving (`hipErrorLaunchOutOfResources`).

This PR adds a platform floor for the transient headroom that both sizings keep:
- `Platform.kv_cache_transient_reserve_bytes(vllm_config)`, 0 by default, so other platforms are unchanged.
- On ROCm, `amd_kernels_routes.serving_transient_bytes`: the largest `serving_transient_gib` a model with routes on declares (`AmdKernelsRoutes(..., serving_transient_gib=)`), or `kernel_config.amd_kernels.serving_transient_gib` when set. It is 0 unless `amd_kernels` imports on gfx950 and some model has a route on.
- Profile-based sizing takes the shortfall of the profiled transient peak below the floor from the KV cache; the extensible sizing raises `torch_reserve_growth_bytes` to the floor after its sizing warmup.

**Depends on #69415** (`AmdKernelsConfig`, `amd_kernels_routes`) and must merge after it. This PR's own diff is its top commit.

## Claims

- No change on any platform but ROCm, and on ROCm none without `amd_kernels` on gfx950 or with no route on.
- With routes on, the KV cache sizing keeps the declared floor free with or without the extensible KV cache.
- `serving_transient_gib` is a memory setting and stays out of the compile hash.

## Validation

**Unit tests** (MI355X): `pytest tests/model_executor/test_amd_kernels_routes.py` → `9 passed`.
- New: `test_serving_transient_floor` (0 without the package, only models with routes on count, the largest declared value, the config override, not in the compile hash) and `test_platform_transient_floor` (0 on the base platform, ROCm delegates to `serving_transient_bytes`).

**E2E**: 8×MI355X, DeepSeek-V4.1-Flash DEP8 (SemiAnalysisAI/InferenceX#5195 recipe, all amd_kernels routes, online EPLB with no redundant experts) with UMBP standalone KV offloading (512 GiB DRAM, which turns the extensible KV cache off), `--gpu-memory-utilization 0.72`, AgentX c512. Measured on the DeepSeek-V4.1 amd_kernels branch with the same platform hook returning its 20 GiB `serving_transient_gib`:

| | KV cache memory | AgentX |
|---|---|---|
| without the floor | 98.77 GiB | a rank failed to allocate an attention output in serving (`hipErrorLaunchOutOfResources`, `HSA_STATUS_ERROR_OUT_OF_RESOURCES`), engine down |
| with the floor | 89.53 GiB (log: keeps 20.0 GiB, the profile run peaked at 10.76 GiB) | 1230 s, 22,029 requests, 1 error, no allocation failure |

## Details

The floor is a lower bound on the headroom, not an addition: the extensible sizing already keeps `max(transient_peak, torch_reserve_growth_bytes)` free, and the profile-based sizing now keeps `max(profiled transient peak, floor)`. A model that measured more headroom than its floor keeps its measurement.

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
