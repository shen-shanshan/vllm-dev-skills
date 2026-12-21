**Title:** `[MoE] Optional EPLB placement in the sqrt-softplus top-k routers`

PR: Inferact/amd-kernels#52. Repo: Inferact/amd-kernels, branch `eplb-router-place` (worktree `/home/shashen/vllm/amd-kernels-eplb-router`), head `687afaa` on `f52494c` (v20261216.01): `dc3d30f` + `d9bb8c7` (benenzhu's fixes, shen-shanshan/amd-kernels#1) + `687afaa` (review fixes).

## Motivation

With EPLB on, vLLM's DeepSeek-V4.1 MegaMoE layers run a separate placement kernel after this router: it maps each logical pick to a physical replica and counts the per-slot load. In DEP8 decode that launch costs ~3.4 us per layer (40 target + 3 DSpark draft layers per step), while the router's top-k launch already holds every pick in a lane.

## Change

- `router_sqrtsoftplus_top6_h5120_e384` and `router_sqrtsoftplus_top3_h5120_e128`: `router_topk(..., eplb=(logical_to_physical, replica_count, expert_load, record, num_unpadded_tokens))`. After the top-k, lane k maps its pick with the token-index hash of vLLM's `eplb_map_and_record` (`map[id, hash(t) % replicas[id]]`; the replica counts of each lane's experts load with the bias, so only the map load follows the top-k), writes the physical slot, and while recording is on adds 1 to the int32 load with a relaxed agent-scope atomic (rows below the unpadded count only, when given). Two more top-k variants per row bucket (`_eplb`, `_eplb_unpad`), compiled by `warmup_router_topk`. Without `eplb` the kernels are unchanged. Ids with no replica map to -1; `record` is read as one byte. The torch contract is `eplb_place_reference` in each package's `reference.py`.
- `router_topk_common`: `RouterTopk.eplb = True` so a caller can tell the release takes the argument.

## Performance

One MI355X, graph replay of 40 router layers (shuffled gate, recording on), us per layer:

| Rows | Router | + vLLM placement launch | Placement in the router |
|---:|---:|---:|---:|
| 132 | 12.08 | +3.39 | **+0.75** |
| 198 | 11.18 | +3.60 | **+1.06** |
| 1024 | 21.25 | +5.86 | +4.73 |

Recording off: +0.32 / +0.44 / +0.47 us at 132 / 198 / 1024 rows; the rest of the recording-on cost is the load atomics.

## End to end

AgentX c512 end-to-end, DeepSeek-V4.1-Flash DEP8 on 8x MI355X (InferenceX #5677 DEP8 recipe: prefill hold, DSpark with synthetic acceptance length 3.51, dynamic `lpt_2d` EPLB R=8 / draft R=8, `window_size` / `step_interval` 1000), 3600 s after the full warm-up, one run each, same node and the same `amd_kernels` build in both arms (this PR at `dc3d30f`):

| | Total tok/s/GPU | P90 interactivity (tok/s/user) | P50 interactivity | ITL p50 (ms) | TTFT p50 / p90 (s) |
|---|---|---|---|---|---|
| `90cf2537c6` | 372,231 | 147.31 | 168.32 | 5.94 | 1.26 / 3.36 |
| + vllm-project/vllm#75188 + #75197 + this PR | 376,969 (+1.3%) | 150.52 (+2.2%) | 175.08 (+4.0%) | 5.71 | 1.24 / 3.43 |

## Correctness

The physical ids and the load counts equal vLLM's placement on the logical ids bit for bit (1-2049 rows, padding rows, recording on / off, with and without an unpadded count, an expert with 4 replicas, ids with no replica), also under graph replay with the tables rewritten in place between replays. In vLLM, DeepSeek-V4.1-Flash DEP8 GSM8K with dynamic EPLB rebuilt during the run: 0.9242 / 0.9242 (base 0.9219 / 0.9234).

```bash
source env.sh
python3 -m pytest -q tests/moe/router_sqrtsoftplus_top6_h5120_e384 tests/moe/router_sqrtsoftplus_top3_h5120_e128   # 164 passed
HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_op_entries.py tests/test_op_entries_prepare.py              # 104 passed
```

vLLM side: vllm-project/vllm#75197 (passes the tables, skips its placement launch), on top of vllm-project/vllm#75188.
