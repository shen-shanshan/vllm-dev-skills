**Title:** `[ROCm][EPLB] Apply the 5% rearrangement gate to async EPLB too`

<!-- markdownlint-disable -->

### Motivation

On ROCm, synchronous EPLB keeps the current expert placement when the new one lowers the per-layer rank load imbalance by less than 5% (#47206, per-layer since #70343). The check sits only in the synchronous branch of `EplbState.rearrange`; the async worker (`async_worker._transfer_cycle`) applies every plan. Async is the default, and the `default` policy plans a fresh placement from each window, so on main async EPLB migrates all MoE layers on practically every `step_interval`, including when the gain is a fraction of a percent.

### Modifications

- `eplb_utils.py`: the gate becomes `rearrangement_gain_too_small(loads, old_map, new_map, ep_size, log)`, with `_rank_load_imbalance` moved from `eplb_state.py` as `rank_load_imbalance` (`async_worker.py` cannot import `eplb_state.py`, which imports it). It returns `False` unless `current_platform.is_rocm()`, and when the maps differ in shape or the old map has empty slots.
- `eplb_state.py`: the synchronous path calls the helper under its existing conditions (not profiling, no elastic `rank_mapping`, the policy does not gate itself); no behaviour change.
- `async_worker.py`: after planning, a plan the gate rejects is replaced by the current map, as a self-gating policy (`gates_itself`, e.g. `lpt_2d`) already does; it logs the same `[EPLB] Skip rearrange` line on EP rank 0.
- Tests: a new async test; two existing single-rank async tests plan a move that cannot gain balance on one rank, so their policies set `gates_itself = True` to keep testing fault tolerance on ROCm.

### Result

- ROCm async EPLB keeps the current placement when a new one gains less than 5%, exactly as synchronous EPLB does. Other platforms, synchronous EPLB and self-gating policies are unchanged.
- DeepSeek-V4.1-Flash DEP8, agentic coding workload (AgentX c512), vLLM's default EPLB settings with 8 redundant experts: 5 of 48 async rearrangements migrate, the other 43 keep the placement. Replaying a recorded routing trace of the same workload, the gate cuts the migrated expert replicas by 87% (16 → 2 rearrangements) at about the same balance.

**Unit tests** at `7c5d414b2e` (main `d1fcf9bb7c`), 8 × MI355X, Python 3.14.10:

```text
$ pytest -q tests/distributed/test_eplb_extension_hooks.py tests/distributed/test_eplb_utils.py tests/distributed/test_eplb_algo.py tests/distributed/test_eplb_migration_scheduler.py
140 passed, 1 skipped, 4 warnings in 171.53s (0:02:51)
```

New `test_rocm_async_rearrange_keeps_placement_without_material_gain` runs one async rearrangement cycle on one rank (where no move gains balance) with a policy that moves every expert; on ROCm the published placement must be the old one unless the policy gates itself. Main with only the new test, then this PR:

```text
$ pytest -q tests/distributed/test_eplb_extension_hooks.py -k rocm_async_rearrange
E           AssertionError: Tensor-likes are not equal!
E           Mismatched elements: 4 / 4 (100.0%)
1 failed, 1 passed, 33 deselected, 3 warnings in 1.76s
$ pytest -q tests/distributed/test_eplb_extension_hooks.py -k rocm_async_rearrange
2 passed, 33 deselected, 3 warnings in 1.74s
```

**AgentX c512, 3600 s**: DeepSeek-V4.1-Flash DEP8, 8 × MI355X, ROCm 10.1, torch 2.14, AITER 0.1.31.post1, Python 3.14.10; InferenceX #5323 c512 recipe (prefill hold, DSpark with synthetic acceptance length 3.51, agentx-harness 1.0.14, full warm-up); `--enable-eplb --eplb-config '{"num_redundant_experts":8}'`, otherwise vLLM defaults (`policy="default"`, async with NIXL, `window_size=1000`, `step_interval=3000`). Code: main `7917ef88ad` + #74254 + #74259 + a prototype of this change (same gate and conditions, before the move into `eplb_utils.py`); one run.

| Async rearrangement cycles | Migrated | Kept (gain < 5%) | Throughput (tok/s/GPU) | p90 interactivity |
|---|---|---|---|---|
| 48 | 5 | 43 | 354,550 | 127.07 |

- Migrations: 4 in the first 7 minutes of measurement (imbalance of the current placement on the window 1.676, 1.192, 1.083, 1.065 → 1.000 after), one after the measurement ended. The 43 kept placements were 1.011–1.045 imbalanced.
- No run without the gate was made; on main each of these 48 cycles would apply the new plan.

**Routing-trace replay**: per-step expert routing of all 40 MoE layers recorded from a 1200 s AgentX c512 run of the same model and recipe on main, replayed through vLLM's `default` policy (`num_redundant_experts=8`, `window_size=1000`, `step_interval=3000`). Balance is the summed busiest-rank routes per step and layer, relative to a static placement fitted on agentic traffic.

| | Rearrangements | Migrated | Expert replicas moved | Busiest-rank routes, decode / prefill steps |
|---|---|---|---|---|
| No gate (async on main) | 16 | 16 | 214,992 | +15.8% / +7.7% |
| 5% gate (this PR) | 16 | 2 | 27,228 | +18.1% / +6.5% |

---

### Details

- A kept placement still runs the async cycle over all layers without moving weights, as a self-gating policy does today; skipping unchanged layers is #73531.
- #69954 makes the synchronous threshold configurable; with the shared helper the option would cover both paths.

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

🤖 Generated with [Claude Code](https://claude.com/claude-code)
