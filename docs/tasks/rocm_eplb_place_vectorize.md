**Title:** `[ROCm][Perf] Vectorize the MegaMoE EPLB expert placement kernel over top-k`

## Overview

`_eplb_place_experts_kernel` (DeepSeek-V4 / V4.1 AMD MegaMoE path) maps each routed expert to its EPLB physical replica and records the expert load. This PR processes all top-k routes of a row as one `[BLOCK_M, TOPK]` tile instead of looping over k, cutting the kernel from ~10.5 us to ~3.2 us per MoE layer in decode on MI355X.

## Claims

- Decode cost of the EPLB placement step drops from ~10.5 us to ~3.2 us per MoE layer (DeepSeek-V4.1-Flash DEP8, 132-198 rows per rank, load recording on), about 0.3 ms per decode step over the 40 target + 3 DSpark draft MoE layers.
- Output ids, weights and recorded expert load are unchanged (bit-exact against the previous kernel); static (`rebalance: false`) and dynamic EPLB both use this kernel.
- No change outside `vllm/models/deepseek_v4/amd/mega_moe.py`.

## Validation

Unit tests (MI355X), including `test_eplb_place_experts_matches_reference` over `fuse_shared_expert` x `record`:

```bash
pytest -q tests/models/test_deepseek_v4_aiter_mega_moe.py   # 34 passed
```

Microbenchmark (MI355X, CUDA graph replay of 40 layers, each a top-6 router stand-in followed by the placement kernel; cost over the router-only graph, 392 physical slots / 49 per rank as EP8 with 8 redundant experts; ids checked bit-exact against the previous kernel):

| Rows per rank | Config | Before (us/layer) | After (us/layer) |
|---|---|---|---|
| 132 | record on | 10.54 | 3.19 |
| 198 | record on | 10.59 | 3.28 |
| 1024 | record on | 11.73 | 4.89 |
| 132 | record off | 9.81 | 2.99 |
| 198 | record off | 9.72 | 3.02 |
| 132 | fused shared expert, record on | 11.79 | 3.76 |
| 198 | fused shared expert, record on | 11.84 | 3.93 |

End-to-end (DeepSeek-V4.1-Flash DEP8 on 8x MI355X, dynamic EPLB):

- GSM8K: <TODO: before / after>
- AgentX c512 throughput and p90 interactivity: <TODO: before / after>

## Details

In decode a rank has only ~100-200 rows, i.e. 2-4 programs of `BLOCK_M = 64`. The previous kernel walked the top-k routes in a `tl.static_range(TOPK)` loop, so each program ran TOPK back-to-back chains of dependent global loads (expert id -> replica count -> logical-to-physical map) plus the load `atomic_add`, and the launch was latency bound. Loading the `[BLOCK_M, TOPK_P2]` id tile at once lets all those loads and atomics be in flight together; `eplb_map_and_record` already broadcasts the token index against a 2-D id tile, so it is reused unchanged and the replica choice (hash of the token index) is identical. `BLOCK_M` stays 64 (32 and 16 were measured and are not faster).

Other backends are unaffected: the kernel is only launched from `MegaMoEExperts.place_experts` in the AMD DeepSeek-V4 model package, and the shared `eplb_map_and_record` helper is not modified.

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
