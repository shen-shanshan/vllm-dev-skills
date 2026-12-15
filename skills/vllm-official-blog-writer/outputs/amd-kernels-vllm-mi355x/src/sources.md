# Sources (checked 2026-12-07)

- vLLM main `cf1f2823a1`: #69415 merged as `890899c762` (2026-12-07), #70981 `9db909cc83` (2026-12-02); not in any tag yet (latest v0.35.0rc2).
  - `docs/features/amd_kernels.md` (route table, rows, config keys), `vllm/model_executor/amd_kernels_routes.py`,
    `vllm/config/kernel.py` (`AmdKernelsConfig`), `vllm/models/deepseek_v41/amd/akr_*.py`, `docker/Dockerfile.rocm` (`AMD_KERNELS_TAG=v20261203.00+f439e0c`).
  - #69415 description: GSM8K / GPQA-Diamond / acceptance numbers, validated serve command.
- Kimi-K3.1-Pro: #69172 head `020490af6d` (open, base `k31-amd-tracking`): 10 routes, KDA prefill gate (10240 tokens, 0.72-0.98x / 1.2-1.9x), MoE MAX_M 192 (`akr_moe.py`), attention 256 rows, GSM8K 99.2% / AL 4.005 vs 99.2% / 4.04.
- MiniMax-M3.1-Flash: #67850 head `9a0f730bd8` (open, DNM): 10 routes (`AmdKernelsRoute` in `vllm/config/kernel.py`), module docstrings of `vllm/models/minimax_m3/amd/*akr*.py`; image `minimax-m31-flash-75bc8cf1` = PR tree before the main merge. No accuracy data in the PR.
- amd-kernels main `c6f54379fc`: README (rules), `docs/op_entries.md` (contract), 11 categories / 38 `_common` families, first commit 2026-11-11; #18 merged 2026-12-01.
- InferenceX main `8a4bef4001`: `configs/amd-master.yaml` keys `dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8` (image deepseek-v41-flash-8a13616, c256/512/1024), `kimik3.1-fp4-mi355x-vllm-agentic-dspark` (kimi-k31-020490a, c1-48), `minimaxm31flash-fp4-mi355x-vllm-agentic-dspark` (minimax-m31-flash-75bc8cf1, TP4 c1-64); recipes: DSv4.1 routes on only at `override_dep8_*` (with `expert_perm`), Kimi `VLLM_KIMI_AKR=0` at c1 and K1/K2 at c4.
- Contributors: amd-kernels `git shortlog` + PR authors (#69415 Shanshan Shen, #69172 Fangzhou Ai, #67850 Taoyu Zhu, #69749 Seungrok Jung); affiliations from GitHub profiles / commit emails.

To fill the AgentX numbers: run each recipe point with routes on and off (aligned with CI via infx-config-alignment), fill `agentx_onoff.csv`, run `python3 src/plot_agentx.py`, replace the Figure 4 TODO with the PNG, then fill the tables and the opening paragraph.

# Update for the 2026-12-10 post (merged with the lead's draft, amd-kernels-vllm-blog.docx)

- Figure 1 data: amd-kernels `ce97074` READMEs, `attention/sparse_mla_decode_fp8kv_h64_d512_rot64` (T 16-768, AITER Triton sparse_mla_fwd + cast/quant vs FlyDSL; 64 rows 20.7 -> 14.6 us) and `gemm/mxfp8_n1792_k5120` (fused wq_a + wkv; 16 rows 5.78 vs 7.01 us, 768 rows 22.53 vs 20.71 us, falls back at M 384 and 768). Plotted by `plot_reference.py`.
- Figure 5 data: vllm#69097 description, AgentX 3600 s, 8x MI355X DEP8, synthetic AL 3.51, S49 plan + prefill delayer: c256 output 1,414.6 tok/s/GPU, P90 interactivity 194.8, P90 TTFT 3.66 s; c512 2,578.6 / 96.0 / 5.09; c1024 3,780.9 / 29.4 / 5.71.
- Status on 2026-12-10: #69172 merged 2026-12-08 into `k31-amd-tracking` (not main); #67850 open; #72383 (EPLB initial placement, S49 plan) merged to main 2026-12-09, AgentX c512 +2.7% total throughput / +9.9% P90 interactivity vs default placement (routes on, one run each); main `AMD_KERNELS_TAG=v20261207.03+84f1871`; #72408 and #71249 open. InferenceX images for the three models unchanged at fc2ab04f7.
- Route docs URL https://docs.vllm.ai/en/latest/features/amd_kernels/ returns 200.

# Update 2026-12-15: MiniMax-M3.1-Flash only (lead's request), data from InferenceX CI

- amd-kernels routes for MiniMax-M3.1-Flash start with InferenceX #5035 (merged 2026-11-12, Taoyu Zhu): image nightly-4fab5a07 -> minimax-m31-flash-75bc8cf1 (vLLM 0.33.0rc1.dev910+g4fab5a074 + MiniMax ROCm serving stack + amd_kernels + FlyDSL 0.5.0, all ten routes on by default). The previous image (#4866, nightly of 2026-11-05) has no amd-kernels (Docker pin #70981 landed 2026-12-02); the day-zero image predates the amd-kernels repo. #5474 (2026-12-11) later moved AGG to m31flash-dda6553 (provenance not traceable to a vLLM commit; not used).
- Runs: before = 42224368840 (#4866, c16 = second attempt, 28,686 tok/s/GPU, as the PR states), after = 43171131215 (#5035). Data in `minimax_agentx_ci.csv`, from each run's `results_bmk/agg_bmk.json`; X = 1 / P90 full_response_itl, Y = per_gpu.total_tput_tps.
- #5035 also changed the recipe (NVFP4 KV + DBO at every point, c1-c8 mono decode removed, c32 on SimpleCPUOffload, batch-sharded sampling from c2, env switches removed), stated in the post and Figure 5.
- GSM8K (InferenceX eval, 1,319 questions, strict): before c8 0.9606, c32 0.9629, c64 0.9598 ± 0.0054; after c64 0.9636 ± 0.0052 (`eval_results_all/agg_eval_all.json`).
- MiniMax route descriptions: vLLM #67850 head 9a0f730bd8, `vllm/config/kernel.py` (AmdKernelsRoute), `vllm/models/minimax_m3/amd/akr_config.py` (_NEEDS) and the module docstrings of akr_attn / akr_moe / akr_arnorm / sp_prefill_akr / dspark_akr / sample_akr / top_p_akr, `vllm/model_executor/kernels/linear/mxfp8/rocm_akr.py` (gemm: qkv_proj, o_proj and draft linears with tuned shapes).
