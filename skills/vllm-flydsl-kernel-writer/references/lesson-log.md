# Lesson log

One row per distill session (newest last). Next free IDs: **P-23, R-13, M-08**.

| Date | Kernel / work | Sources | Lessons added (+) / updated (~) |
|---|---|---|---|
| 2026-12-21 | amd-kernels sqrt-softplus router top-k with fused EPLB placement (DSv4.1-Flash top-6/E384, DSpark top-3/E128), MI355X | Inferact/amd-kernels#52 (review by whx-sjtu, commits d9bb8c7 → 687afaa), shen-shanshan/amd-kernels#1 (benenzhu), vllm-project/vllm#75188; tutorial `vllm-perf-optimize-report-writer/outputs/amd_kernels_router_eplb_tail_perf_optimization_20261221/README.md` | +P-01..P-08, +R-01..R-09, +M-01..M-07 |
| 2026-12-31 | amd-kernels `mxfp8_bmm_mxfp8_out_n1024_k4096` (DSv4.1 `wo_a` batched MXFP8 GEMM, main loop from AITER, fused MXFP8 output quantization), MI355X | amd-kernels branch `dsv41-flash-woa-quant-fuse` b339d61; tutorials `vllm-work-files/docs/woa_mxfp8_out_flydsl_kernel_tutorial/` (`woa_mxfp8_out_flydsl_kernel_tutorial.md`, `woa_mxfp8_out_optimization_tricks_illustrated.md`); task notes `vllm-work-files/tasks/dsv41_flash_wo_a_mxfp8_out/` | +P-09..P-22 (new `gemm-lessons.md`), +R-10..R-12, ~P-08, ~M-06 |
