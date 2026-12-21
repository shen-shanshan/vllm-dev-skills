**Title:** `[ROCm][Perf] Vectorize the MegaMoE EPLB expert placement kernel over top-k`

PR: https://github.com/vllm-project/vllm/pull/75188

### Motivation

With EPLB on (static `rebalance: false` or dynamic, e.g. the `lpt_2d` policy), every DeepSeek-V4 / V4.1 MegaMoE layer on ROCm runs `_eplb_place_experts_kernel` to map each routed expert to its physical replica and record the expert load. In DEP8 decode a rank has ~100-200 rows, i.e. 2-4 programs of `BLOCK_M = 64`, and the kernel walks the top-k routes in a `tl.static_range(TOPK)` loop: each program runs TOPK back-to-back chains of dependent global loads (expert id -> replica count -> logical-to-physical map) plus the load `atomic_add`, so the launch is latency bound. On MI355X it costs ~10.5 us per MoE layer in a CUDA graph, ~0.45 ms per decode step over the 40 target + 3 DSpark draft MoE layers of DeepSeek-V4.1-Flash (found in a DEP8 decode trace, where it was ~3% of the step).

### Modifications

- `vllm/models/deepseek_v4/amd/mega_moe.py`: `_eplb_place_experts_kernel` loads the `[BLOCK_M, TOPK_P2]` id tile at once, so all routes of a row are mapped and counted together. `eplb_map_and_record` already broadcasts the token index against a 2-D id tile and is reused unchanged, so the replica choice (hash of the token index), the output layout (including the fused shared-expert slot) and the recorded load are identical. `BLOCK_M` stays 64 (32 and 16 measured, not faster).

### Result

- The placement step drops from ~10.5 us to ~3.2 us per MoE layer in decode (132-198 rows per rank, load recording on), ~0.3 ms per DeepSeek-V4.1-Flash DEP8 decode step; ids, weights and load are bit-exact against the previous kernel.
- GSM8K unchanged within noise on DeepSeek-V4.1-Flash DEP8 with dynamic EPLB, with the placement rebuilt during the run.

Unit tests on `cf1831e9b8` (MI355X, Python 3.14.10), including `test_eplb_place_experts_matches_reference` over `top_k` (2, 3, 6; top-3 and top-6 pad the `[BLOCK_M, TOPK_P2]` tile) x `fuse_shared_expert` x `record`:

```
$ pytest -q tests/models/test_deepseek_v4_aiter_mega_moe.py
42 passed, 6 warnings in 27.61s
```

Microbenchmark (MI355X, CUDA graph replay of 40 layers, each a top-6 router stand-in followed by the placement kernel; cost over the router-only graph; 392 physical slots / 49 per rank as EP8 with 8 redundant experts; ids checked bit-exact against the previous kernel), us per layer:

| Rows per rank | Config | Before | After |
|---|---|---|---|
| 132 | record on | 10.54 | 3.19 |
| 198 | record on | 10.59 | 3.28 |
| 1024 | record on | 11.73 | 4.89 |
| 132 | record off | 9.81 | 2.99 |
| 198 | record off | 9.72 | 3.02 |
| 132 | fused shared expert, record on | 11.79 | 3.76 |
| 198 | fused shared expert, record on | 11.84 | 3.93 |

GSM8K 8-shot (1319 questions), DeepSeek-V4.1-Flash DEP8 on 8x MI355X, DSpark 5 tokens with block rejection, `amd_kernels` routes on, dynamic EPLB with a short interval so the placement is rebuilt during the run (each run rearranges the 40 target and the 3 draft layers asynchronously at least twice). Both runs on the same base `90cf2537c6` (the newest main the test container's prebuilt extensions load) without and with this commit:

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
  --all2all-backend mori --moe-backend aiter_mega_moe --kernel-config '{"amd_kernels":{"enabled":true}}' \
  --enable-eplb --eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"draft_num_redundant_experts":8,"window_size":100,"step_interval":200,"use_async":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --engram-config '{"cpu_offload":false,"embedding_across_dp":true}' \
  --kv-cache-dtype fp8_e4m3 --block-size 128 --max-num-seqs 128 --max-num-batched-tokens 32768 --max-cudagraph-capture-size 1024 \
  --enable-prefill-hold --prefill-hold-ttft-weight 0.16 --prefill-hold-max-wait 1.0 --long-prefill-token-threshold 8192 \
  --language-model-only --tokenizer-mode deepseek_v41 --max-model-len 1048576 --gpu-memory-utilization 0.9
lm_eval --model local-completions --model_args "model=deepseek-ai/DeepSeek-V4.1-Flash,base_url=http://localhost:8333/v1/completions,tokenizer_backend=None,num_concurrent=64,max_retries=3,tokenized_requests=False" \
  --tasks gsm8k --num_fewshot 8 --limit 1319 --batch_size 1
```

```
# before (90cf2537c6)
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|gsm8k|      3|flexible-extract|     8|exact_match|↑  |0.9219|±  |0.0074|
|     |       |strict-match    |     8|exact_match|↑  |0.9234|±  |0.0073|
# after (90cf2537c6 + this commit)
|gsm8k|      3|flexible-extract|     8|exact_match|↑  |0.9257|±  |0.0072|
|     |       |strict-match    |     8|exact_match|↑  |0.9249|±  |0.0073|
```

AgentX c512 end-to-end, DeepSeek-V4.1-Flash DEP8 on 8x MI355X (InferenceX #5677 DEP8 recipe: prefill hold, DSpark with synthetic acceptance length 3.51, dynamic `lpt_2d` EPLB R=8 / draft R=8, `window_size` / `step_interval` 1000), 3600 s after the full warm-up, one run each, same node and the same `amd_kernels` build in both arms:

| | Total tok/s/GPU | P90 interactivity (tok/s/user) | P50 interactivity | ITL p50 (ms) | TTFT p50 / p90 (s) |
|---|---|---|---|---|---|
| `90cf2537c6` | 372,231 | 147.31 | 168.32 | 5.94 | 1.26 / 3.36 |
| + this PR + #75197 + Inferact/amd-kernels#52 | 376,969 (+1.3%) | 150.52 (+2.2%) | 175.08 (+4.0%) | 5.71 | 1.24 / 3.43 |

The row above includes the follow-up that moves the placement into the router. This PR alone was measured end to end by @whx-sjtu ([comment](https://github.com/vllm-project/vllm/pull/75188#issuecomment-7886146835)): DeepSeek-V4.1-Flash PD on MI355X (2x DEP2 prefill + DEP8 decode with `aiter_mega_moe` and `lpt_2d` EPLB, R = 8), AgentX c512, 3600 s per arm, same two nodes back to back, ROCm nightly 124544149 without and with this PR (12712f5a):

| | P90 interactivity (tok/s/user) | Throughput (tok/s/GPU) | ITL mean / p90 (ms) |
|---|---|---|---|
| nightly 124544149 | 231.3 | 280.8K | 4.09 / 4.32 |
| + this PR | 238.2 (+3.0%) | 282.4K (+0.6%) | 3.96 / 4.19 |

A decode trace of that base put `_eplb_place_experts` at 14-15 us per layer.

---

### Details

Other backends are unaffected: the kernel is only launched from `DeepseekV4AiterMegaMoEExperts.place_experts` in the AMD DeepSeek-V4 model package, and the shared `eplb_map_and_record` helper is not modified. No host synchronization is added.

A follow-up moves the placement into the `amd_kernels` router's top-k kernel when that route serves the layer (~1 us per layer instead of a separate launch); this kernel stays the path for every other case (stock router, prefill row counts, fused shared-expert slot). #73536 does a related fast path for the generic router / `prepare_megamoe` EPLB mapping (no redundant experts); it does not touch this kernel.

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
