**Title:** `[Stacked on #69097][ROCm][EPLB][DSv4.1] Online EPLB on the amd_kernels fused EP8 route, with chunked migration and prefill-only balancing` (vllm-project/vllm#71043, draft)

<!-- markdownlint-disable -->

## Overview

Run dynamic EPLB (`--enable-eplb`) on the DeepSeek-V4.1-Flash amd_kernels fused EP8 route, and add two opt-in synchronous EPLB options:
- `eplb_config.layers_per_chunk`: migrate a rearrangement a few MoE layers per step instead of all layers in one step.
- `eplb_config.prefill_only`: balance prefill load: record, count steps and place layers by prefill.

With them, the DEP8 deployment can balance experts online with no placement file and no redundant experts (`num_redundant_experts=0`).

**Depends on #69097** (amd_kernels routes and static expert placement) and must merge after it. The two commits below this PR's own are #70258 and #70343, already merged on main; they are carried only because #69097's base predates them. This PR's own diff is its top three commits.

## Claims

- `--enable-eplb` works on the amd_kernels fused EP8 route; with `amd_kernels.expert_perm` set, the static plan is EPLB's starting placement.
- `layers_per_chunk=4` spreads a rearrangement of the 40 MoE layers over 10 steps; after the first chunk, each chunk stalls the step for 0.03 s.
- `prefill_only` adds no collective: the DP batch sync agrees whether any rank has prefill in the same all-reduce.
- No accuracy change: GSM8K 0.9325 / 0.9340 (strict / flexible) with live rearrangements, vs 0.9257 with EPLB off.
- Performance: TBD.
- Opt-in only: without the new options, EPLB and the amd_kernels route behave as before.

## Validation

**Unit tests** (commit `7653216250`, MI355X): `pytest tests/distributed/test_eplb_utils.py tests/distributed/test_eplb_algo.py tests/v1/worker/test_gpu_dp_utils.py tests/models/test_deepseek_v4_aiter_mega_moe.py tests/models/deepseek_v41/amd/test_akr_eplb.py` → `100 passed, 1 skipped in 80.36s`.
- New: chunked migration (one chunk per step, interval restarts after the last commit), `prefill_only` recording and step counting, placement limited to `eplb_layer_end`, both options rejected with async EPLB, `DPSyncState.any_prefill`, DeepSeek-V4.1 `eplb_layer_end`, model-provided initial placement.

**Accuracy**: 8×MI355X, DeepSeek-V4.1-Flash DEP8, SemiAnalysisAI/InferenceX#5195 recipe (all amd_kernels routes, prefill delayer #65655) with `--enable-eplb --eplb-config '{"num_redundant_experts":0,"use_async":false,"communicator":"torch_nccl","layers_per_chunk":4,"prefill_only":true,"window_size":50,"step_interval":100}'` and no `expert_perm`. The short window makes rearrangements land during the eval. GSM8K 8-shot, 1319 questions:

| EPLB | strict-match | flexible-extract | rearrangements |
|---|---|---|---|
| off | 0.9257 ± 0.0072 | 0.9257 ± 0.0072 | — |
| this PR | 0.9325 ± 0.0069 | 0.9340 ± 0.0068 | 2, each in 5 chunks of 4 layers (layers 0-19) |

**Performance**: TBD (AgentX, 3600 s).

## Details

**amd_kernels fused EP8 route.** With EPLB on, the MegaMoE experts map the routers' logical expert ids to EPLB's physical slots, and record load, before the fused EP8 kernel, in place of the static plan's remap. The fused kernel reads the MegaMoE weight tensors, so EPLB's in-place migration covers both routes. When `expert_perm` is also set, the weights load in the plan and the model reports it through an optional `initial_physical_to_logical_map()`, which `EplbState` uses per layer instead of the default placement.

**`layers_per_chunk`.** A synchronous rearrangement migrates and commits all layers inside one step, and every EP rank waits for it. With `layers_per_chunk`, the rearrangement step migrates and commits the first chunk, and each following step migrates one more. Every rank steps, dummy steps included, so the chunks stay in lockstep. No new rearrangement starts while chunks are pending, and the next interval starts after the last commit, as with async EPLB. Profile runs and elastic EP keep the single-step migration.

**`prefill_only`.**
- The load window records only steps whose batch schedules prefill tokens on this rank. A step can mix prefill and decode, but its prefill tokens far outnumber its decode tokens.
- The rearrangement interval and chunked migration advance only on steps where some EP rank schedules prefill. The DP batch sync gains a `has_prefill` row and returns `DPSyncState.any_prefill`, identical on every rank. Without DP, the local flag is the group's.
- Only the MoE layers before the model's `eplb_layer_end` are placed; later layers keep their placement. DeepSeek-V4.1 reports it under decoder SWA bounded replay: the last KV-source layer and the layers after it run only each prefill's last `window` rows, so their prefill load does not represent the layer's load.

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
