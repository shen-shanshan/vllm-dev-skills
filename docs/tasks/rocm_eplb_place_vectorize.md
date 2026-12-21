**Title:** `[ROCm][Perf] Vectorize the MegaMoE EPLB expert placement kernel over top-k`

PR: https://github.com/vllm-project/vllm/pull/75188

### Motivation

With EPLB on, every DeepSeek-V4 / V4.1 MegaMoE layer on ROCm runs `_eplb_place_experts_kernel` to map routed experts to physical replicas and record the expert load. In DEP8 decode a rank has only 2-4 row blocks, and the kernel walks the top-k routes in a `tl.static_range(TOPK)` loop, serializing TOPK chains of dependent loads (id -> replica count -> map). On MI355X this costs ~10.5 us per MoE layer, ~0.45 ms per DeepSeek-V4.1-Flash decode step (40 target + 3 DSpark draft layers, ~3% of the step in a DEP8 decode trace).

### Modifications

`_eplb_place_experts_kernel` (`vllm/models/deepseek_v4/amd/mega_moe.py`) maps a `[BLOCK_M, TOPK_P2]` id tile at once instead of looping over k. `eplb_map_and_record` is reused unchanged, so replica choice, output layout (including the fused shared-expert slot) and recorded load are bit-exact. `BLOCK_M` stays 64 (32 and 16 were not faster).

### Result

- Placement drops from ~10.5 us to ~3.2 us per MoE layer in decode, ~0.3 ms per DeepSeek-V4.1-Flash DEP8 decode step.
- End to end (measured by @whx-sjtu, AgentX c512): P90 interactivity +3.0%, throughput +0.6%.
- GSM8K unchanged within noise.

Unit tests on `cf1831e9b8` (MI355X), including `test_eplb_place_experts_matches_reference` over `top_k` (2, 3, 6; top-3 and top-6 pad the `[BLOCK_M, TOPK_P2]` tile) x `fuse_shared_expert` x `record`:

```
$ pytest -q tests/models/test_deepseek_v4_aiter_mega_moe.py
42 passed, 6 warnings in 27.61s
```

Microbenchmark, MI355X, CUDA graph of 40 layers (top-6 router stand-in + placement, cost over the router-only graph; 49 slots per rank as EP8 with 8 redundant experts), us per layer:

| Rows per rank | Config | Before | After |
|---|---|---|---|
| 132 | record on | 10.54 | 3.19 |
| 132 | record off | 9.81 | 2.99 |
| 132 | fused shared expert, record on | 11.79 | 3.76 |
| 1024 | record on | 11.73 | 4.89 |

End to end, this PR alone, measured by @whx-sjtu ([comment](https://github.com/vllm-project/vllm/pull/75188#issuecomment-7886146835)): DeepSeek-V4.1-Flash PD on MI355X (2x DEP2 prefill + DEP8 decode, `aiter_mega_moe`, `lpt_2d` EPLB R = 8), AgentX c512, 3600 s per arm, same two nodes, ROCm nightly 124544149 without and with this PR (12712f5a). Their base decode trace put `_eplb_place_experts` at 14-15 us per layer.

| | P90 interactivity (tok/s/user) | Throughput (tok/s/GPU) | ITL mean / p90 (ms) |
|---|---|---|---|
| nightly 124544149 | 231.3 | 280.8K | 4.09 / 4.32 |
| + this PR | 238.2 (+3.0%) | 282.4K (+0.6%) | 3.96 / 4.19 |

Stacked with #75197 + Inferact/amd-kernels#52 (DEP8, InferenceX #5677 recipe, AgentX c512 3600 s, one run each on base `90cf2537c6`): 372,231 -> 376,969 tok/s/GPU (+1.3%), P90 interactivity 147.31 -> 150.52 (+2.2%); most of that gain comes from #75197.

GSM8K 8-shot, DeepSeek-V4.1-Flash DEP8 on 8x MI355X with DSpark and dynamic `lpt_2d` EPLB on a short interval (the placement is rebuilt at least twice per run), base `90cf2537c6` without and with this commit:

| | flexible-extract | strict-match |
|---|---|---|
| Before | 0.9219 | 0.9234 |
| After | 0.9257 | 0.9249 |

<details>
<summary>GSM8K commands and output</summary>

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

</details>

---

### Details

Other backends are unaffected: the kernel is only launched from `DeepseekV4AiterMegaMoEExperts.place_experts` in the AMD DeepSeek-V4 model package, the shared `eplb_map_and_record` helper is unchanged, and no host synchronization is added.

Follow-up #75197 moves the placement into the `amd_kernels` router's top-k kernel when that route serves the layer; this kernel stays the path otherwise (stock router, prefill row counts, fused shared-expert slot). #73536 is a related fast path for the generic router (no redundant experts) and does not touch this kernel.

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
