**Title:** `[ROCm][Perf] Place EPLB routes in the amd_kernels router for DeepSeek-V4.1`

PR: https://github.com/vllm-project/vllm/pull/75197, branch `rocm-dsv41-eplb-router-place` (on top of #75188). Depends on Inferact/amd-kernels#52 (router `eplb=` argument) and a pin bump to its release tag.

### Motivation

With EPLB on, every DeepSeek-V4.1 MegaMoE layer maps its routed experts to physical replicas and records their load in a separate `_eplb_place_experts_kernel` launch after the router (~3.4 us per layer in decode after #75188, ~0.15 ms per DEP8 decode step over 43 MoE layers). When the `amd_kernels` `router` / `draft_router` route serves the layer, the router's top-k kernel already holds each pick in registers; doing the mapping and the load count there costs ~1 us per layer and removes the extra launch.

### Modifications

- `vllm/models/deepseek_v41/amd/akr_moe.py`: `router_topk` passes the layer's EPLB tables to the router (`eplb=`) when the installed `amd_kernels` router advertises it (`RouterTopk.eplb`), and returns whether the ids are already physical slots.
- `vllm/models/deepseek_v4/amd/mega_moe.py`: `router_eplb_args()` returns the tables (logical-to-physical map, replica counts, load view, record flag, unpadded token count of the current ubatch), or None where `place_experts` must still run (no EPLB, fused shared-expert slot, logical-id counting); `forward(..., placed=)` skips `place_experts` for placed ids.
- `vllm/models/deepseek_v4/amd/model.py`: `_forward_mega_moe_routed` forwards `placed` to the experts.
- `docker/Dockerfile.rocm`: <TODO: bump `AMD_KERNELS_TAG` to the release with the router `eplb=` argument>
- Tests: `test_router_places_eplb_routes` checks the router's physical ids and load counts against `_eplb_place_experts_kernel` on the router's logical ids, bit for bit; the existing router / MegaMoE routing tests follow the new return value and `placed` argument.

### Result

- The EPLB placement costs ~1 us per layer inside the router instead of ~3.4 us for the separate launch (graph replay of 40 router layers on MI355X, 132 / 198 rows per rank, load recording on):

| Rows per rank | Router alone | + placement launch (#75188) | + previous placement launch | Placement in the router |
|---|---|---|---|---|
| 132 | 12.04 | +3.39 | +11.41 | +0.92 |
| 198 | 11.14 | +3.58 | +11.83 | +1.30 |
| 1024 | 21.34 | +5.83 | +12.83 | +4.81 |

- AgentX c512 (DEP8, dynamic EPLB), together with #75188: +1.3% total throughput and +2.2% p90 interactivity over the base (one run each).
- GSM8K unchanged within noise (DeepSeek-V4.1-Flash DEP8, dynamic EPLB rebuilt during the run; the engine log shows `amd_kernels router: EPLB placement in the router`, router on 40 target and 3 draft layers).

Tests on `646f3d0300` with the amd-kernels branch on `PYTHONPATH` (MI355X, Python 3.14.10):

```
$ pytest -q tests/models/deepseek_v41/amd/test_amd_kernels_routes.py tests/models/test_deepseek_v4_aiter_mega_moe.py
61 passed, 9 warnings in 89.01s (0:01:29)
```

GSM8K 8-shot (1319 questions), same server and `lm_eval` command as #75188 (dynamic EPLB `lpt_2d`, `window_size` 100, `step_interval` 200), base `90cf2537c6`:

```
# 90cf2537c6
|gsm8k|      3|flexible-extract|     8|exact_match|↑  |0.9219|±  |0.0074|
|     |       |strict-match    |     8|exact_match|↑  |0.9234|±  |0.0073|
# + #75188 + this PR
|gsm8k|      3|flexible-extract|     8|exact_match|↑  |0.9242|±  |0.0073|
|     |       |strict-match    |     8|exact_match|↑  |0.9242|±  |0.0073|
```

AgentX c512 end-to-end, DeepSeek-V4.1-Flash DEP8 on 8x MI355X (InferenceX #5677 DEP8 recipe: prefill hold, DSpark with synthetic acceptance length 3.51, dynamic `lpt_2d` EPLB R=8 / draft R=8, `window_size` / `step_interval` 1000), 3600 s after the full warm-up, one run each, same node and the same `amd_kernels` build in both arms:

| | Total tok/s/GPU | P90 interactivity (tok/s/user) | P50 interactivity | ITL p50 (ms) | TTFT p50 / p90 (s) |
|---|---|---|---|---|---|
| `90cf2537c6` | 372,231 | 147.31 | 168.32 | 5.94 | 1.26 / 3.36 |
| + #75188 + this PR + Inferact/amd-kernels#52 | 376,969 (+1.3%) | 150.52 (+2.2%) | 175.08 (+4.0%) | 5.71 | 1.24 / 3.43 |

---

### Details

Other backends are unaffected: the change is confined to the AMD DeepSeek-V4 / V4.1 model packages and only takes effect when the `amd_kernels` router route serves a MegaMoE layer with EPLB on. With an `amd_kernels` release that lacks the router argument, `router_topk` keeps passing logical ids and `place_experts` runs as before. No host synchronization is added; the tables are the same device tensors `place_experts` reads.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
