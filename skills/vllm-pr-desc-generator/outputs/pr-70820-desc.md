**Title:** `[Stacked on #69097][ROCm][Perf][DSv4.1] Add expert placement plans fitted at AgentX concurrency 256 and 512` (vllm-project/vllm#70820, draft)

<!-- markdownlint-disable -->

## Overview

Ship `expert_plan_S49_c512.npz` and `expert_plan_S49_c256.npz`, static expert placements (`amd_kernels.expert_perm`) fitted at InferenceX AgentX concurrency 512 and 256, next to the c1024-fitted `expert_plan_S49.npz`. Also fix `VLLM_AKR_EXPERT_COUNTS`, which produced no counts on the served checkpoint, so each concurrency can get its own plan.

**Depends on #69097** (static expert placement, the planner and `expert_plan_S49.npz`) and must merge after it. This PR's own diff is its top three commits.

## Claims

- AgentX, 3600 s, each plan at its own concurrency against `expert_plan_S49.npz`:
  - c512: **p90 interactivity +4.5%**, TPOT mean −3.0%, throughput +0.6%.
  - c256: p90 interactivity +1.6%, TPOT mean −2.0%, throughput +0.4%.
- Opt-in only: the default placement and `expert_plan_S49.npz` are unchanged.
- `VLLM_AKR_EXPERT_COUNTS` now counts when serving DeepSeek-V4.1-Flash.

## Validation

**Unit tests** (commit `294522ff14`, MI355X): `pytest tests/models/deepseek_v41/amd/test_akr_eplb.py` → `24 passed in 14.85s`.
- New: `test_planner_reproduces_shipped_plan[c512|c256]` (0.29 s each; the planner on the committed counts writes the shipped plan bit for bit), `test_shipped_plan_balances_measured_load[c512|c256]` (0.17–0.18 s each) and `test_expert_counts_reset`.
- Extended: `test_expert_counts_opt_in` now covers the VL wrapper.

**E2E**: 8×MI355X, DeepSeek-V4.1-Flash DEP8, SemiAnalysisAI/InferenceX#5195 recipe (all amd_kernels routes, prefill delayer #65655), AgentX, 3600 s, one run each. Within each concurrency only `expert_perm` differs.

| conc | `expert_perm` | total tok/s/GPU | interactivity p90 / p50 (tok/s/user) | TPOT mean / p50 (ms) | TTFT mean / p95 (s) |
|---|---|---|---|---|---|
| 512 | `expert_plan_S49.npz` | 349,042 | 84.56 / 142.63 | 8.46 / 7.01 | 2.70 / 6.16 |
| 512 | `expert_plan_S49_c512.npz` | **351,260 (+0.6%)** | **88.37 (+4.5%)** / 145.56 (+2.1%) | **8.21 (−3.0%)** / 6.87 | 2.75 / 6.13 |
| 256 | `expert_plan_S49.npz` | 205,145 | 167.85 / 206.82 | 5.07 / 4.84 | 2.26 / 5.45 |
| 256 | `expert_plan_S49_c256.npz` | **206,038 (+0.4%)** | **170.46 (+1.6%)** / 207.53 (+0.3%) | **4.97 (−2.0%)** / 4.82 | 2.22 / 5.40 |

## Details

**Why a plan per concurrency.** A plan replicates the hottest experts and spreads them so that every EP rank gets the same routed load. The load it balances is the one it was fitted on, and expert popularity changes with concurrency because the decode/prefill mix and the set of sessions in flight change. Measured at c512 and at c256, the c1024-fitted `expert_plan_S49.npz` leaves a decode rank-load max/mean of 1.15 averaged over layers (1.33 on the worst layer, 1.35–1.37 on the DSpark draft layers). The plan fitted at each concurrency brings both to 1.00. Its prefill imbalance is already 1.02, so only decode benefits: each MoE layer runs at the pace of its busiest rank, and the gain shows up in TPOT and p90 interactivity, not in TTFT. The gain is smaller at c256 because each rank's decode batch is smaller, so MoE time depends more on how many experts are active than on how the tokens are split.

**Cost per concurrency.** One serving run with `VLLM_AKR_EXPERT_COUNTS`, then the CPU-only planner (`akr_eplb_plan --slots 49`, the same recipe as `expert_plan_S49.npz`). The resulting file is 66 KB, and with the same S it uses the same memory. The counts came from separate AgentX runs, not from the benchmarked ones, and they are committed so the plans are reproducible.

**Counting fixes.**
- The checkpoint resolves to the VL wrapper `DeepseekV41ForCausalLM`, whose `get_model_state_cls()` ignored the env var, so the counters never started. It now delegates to the text model.
- Warm-up steps that run before CUDA graph capture start the dump thread. Its side-stream copy during capture invalidates the graph and the engine fails to start. `capture_model` now stops the thread first (`akr_expert_counts.reset()`), and counting restarts from zero at the first serving step.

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
