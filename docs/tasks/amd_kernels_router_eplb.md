**Title:** `[MoE] Optional EPLB placement in the sqrt-softplus top-k routers`

PR: Inferact/amd-kernels#52. Repo: Inferact/amd-kernels, branch `eplb-router-place` (worktree `/home/shashen/vllm/amd-kernels-eplb-router`), commit `dc3d30f` on `f52494c` (v20261216.01).

## Motivation

With EPLB on, vLLM's DeepSeek-V4.1 MegaMoE layers run a separate placement kernel after this router: it maps each logical pick to a physical replica and counts the per-slot load. In DEP8 decode that launch costs ~3.4 us per layer (40 target + 3 DSpark draft layers per step), while the router's top-k launch already holds every pick in a lane.

## Change

- `router_sqrtsoftplus_top6_h5120_e384` and `router_sqrtsoftplus_top3_h5120_e128`: `router_topk(..., eplb=(logical_to_physical, replica_count, expert_load, record, num_unpadded_tokens))`. After the top-k, lane k maps its pick with the token-index hash of vLLM's `eplb_map_and_record` (`map[id, hash(t) % replicas[id]]`), writes the physical slot, and while recording is on adds 1 to the int32 load with a relaxed agent-scope atomic (rows below the unpadded count only, when given). Two more top-k variants per row bucket (`_eplb`, `_eplb_unpad`), compiled by `warmup_router_topk`. Without `eplb` the kernels are unchanged.
- `router_topk_common`: `RouterTopk.eplb = True` so a caller can tell the release takes the argument.

## Performance

One MI355X, graph replay of 40 router layers (shuffled gate, recording on), us per layer:

| Rows | Router | + vLLM placement launch | Placement in the router |
|---:|---:|---:|---:|
| 132 | 12.04 | +3.39 | **+0.92** |
| 198 | 11.14 | +3.58 | **+1.30** |
| 1024 | 21.34 | +5.83 | +4.81 |

Recording off: +0.52 / +0.70 / +0.60 us at 132 / 198 / 1024 rows.

## Correctness

The physical ids and the load counts equal vLLM's placement on the logical ids bit for bit (1-2049 rows, padding rows, recording on / off, with and without an unpadded count), also under graph replay. In vLLM, DeepSeek-V4.1-Flash DEP8 GSM8K with dynamic EPLB rebuilt during the run: 0.9242 / 0.9242 (base 0.9219 / 0.9234).

```bash
source env.sh
python3 -m pytest -q tests/moe/router_sqrtsoftplus_top6_h5120_e384 tests/moe/router_sqrtsoftplus_top3_h5120_e128   # 158 passed
HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_op_entries.py tests/test_op_entries_prepare.py              # 104 passed
```

vLLM side: vllm-project/vllm#75197 (passes the tables, skips its placement launch), on top of vllm-project/vllm#75188.
