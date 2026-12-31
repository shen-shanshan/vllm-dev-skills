# MFMA GEMM lessons

Rules for FlyDSL GEMM-style kernels on AMD Instinct (gfx950): the multi-stage main loop (global → LDS → registers →
scaled MFMA) and a fused epilogue. Same format and IDs as [perf-lessons.md](perf-lessons.md). `[measured]` = measured
on hardware; `[inferred]` = from ISA, code or reasoning only.

Most entries come from `mxfp8_bmm_mxfp8_out_n1024_k4096`, whose main loop is copied from AITER's FlyDSL batched GEMM
(`aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py`, amd-aiter 0.1.29). Only the fused epilogue (P-19..P-21) was
measured on its own; the main-loop entries are design rules of a tuned kernel, not separately measured gains.
Numbers use the M = 16384 config `t256x256x128_w1x4_nb2_sk1_bd1_xcd` (tile 256×256, tile_k 128, 4 waves, 2 stages).

Contents

- Main loop: pipeline and copies — P-09, P-10, P-12, P-13, P-14
- LDS layout — P-11
- Scheduling and addressing — P-15, P-16, P-17, P-18
- Fused epilogue — P-19, P-20, P-21
- Dispatch — P-22

Related robustness entries: R-10 (bitwise equality), R-11 (converged quads), R-12 (config checks) in
[robustness-lessons.md](robustness-lessons.md).

---

## Main loop: pipeline and copies

### P-09 Pipeline K through `num_buffers` LDS stages; read the current stage before issuing the next copy

- **When**: any tiled GEMM main loop.
- **Do**:
  - Prefill `nb − 1` stages, then each step: wait for stage `t` → read it into registers → issue the copy of tile
    `t + nb − 1` into the stage just freed → MFMA.
  - Mark each stage's async copies as one group with `rocdl.asyncmark()`; wait with
    `rocdl.wait_asyncmark(n)` (all but the newest `n` groups done) plus `gpu.barrier()` so other waves' parts are
    visible. Waiting for everything removes the overlap.
  - **Read LDS first, then issue the next copy.** If the copy is issued first, the compiler cannot prove the LDS read
    and the in-flight copy touch different bytes and inserts `s_waitcnt vmcnt(0)`, which serializes the pipeline.
  - Put `rocdl.sched_barrier(0)` right after the issue (P-18).
- **Limit**: each extra stage costs one stage of LDS (32 KB in the example); the tuned table uses nb2 for big tiles and
  up to nb5 for small M.
- **Check**: no `vmcnt(0)` between the LDS reads and the MFMAs of a step in the ISA.
- **Source**: `mxfp8_bmm_mxfp8_out` `step()` (from AITER), amd-kernels branch `dsv41-flash-woa-quant-fuse` b339d61,
  2026-11.

### P-10 Use async LDS DMA for global → LDS, and shape the LDS layout from the source side

- **When**: staging tiles in LDS on gfx950 (`buffer_load … lds`, FlyDSL `rocdl.cdna4.BufferLoadAsyncLDS128b` / `32b`).
- **Do**:
  - Use it instead of load-to-VGPR + `ds_write`: no VGPRs held, the wave does not wait for the data.
  - The destination of one instruction is fixed: wave-uniform base (in M0) + `lane × width`. Compute the base with
    `rocdl.readfirstlane` (P-17). Each lane only chooses its **source** address.
  - Any LDS layout (swizzle, rotation) is therefore written as the inverse map: the lane knows its physical LDS slot
    `p` and loads the source element that belongs there (`col = p ^ swz` for XOR, `d = (p − r) mod W` for rotation).
  - Copy atoms cannot set a cache policy; when you need one (P-14) call
    `rocdl.raw_ptr_buffer_load_async_lds(rsrc, lds_ptr, size, voffset, soffset, offset, aux=...)` directly.
  - Size copies so every thread does the same number (`stage % (threads * 16) == 0`) — no tail `if`; round small
    panels up to whole rounds and let extra threads write duplicate data into padding.
- **Source**: `mxfp8_bmm_mxfp8_out` `_dma`, `_dma_b`, `issue`, `issue_scales`, 2026-11.

### P-12 Preload small per-K metadata once instead of per stage

- **When**: a small tensor indexed by K (MX scales: 1 byte per 32 K) is needed every step and LDS has room for all K.
- **Do**: issue all of it at kernel start into an LDS panel, in the same async group as stage 0; index the panel by
  tile `t` in the loop.
- **Evidence** `[inferred]`: per-stage scales cost 2 extra 4-byte copies per thread per step (64 over 32 steps) plus
  their address and rotation math inside the busiest loop; preloading issues 33 per thread once and none in the loop.
  LDS: 68 KB → 97 KB. The tuned table still picks per-stage (`_sps`) for some small-tile, deep-pipeline configs, so
  keep both and let tuning decide.
- **Source**: `mxfp8_bmm_mxfp8_out` `scale_preload`, 2026-11.

### P-13 Do the LDS budget first; if A and B do not both fit, read preshuffled B straight into registers

- **When**: big tiles. Example: two stages of A (32 KB) + B (32 KB) + scale panels (33 KB) = 161 KB > 160 KB.
- **Do**:
  - Keep only A in LDS (it needs the swizzle); load B with `buffer_load` directly into MFMA operand registers. This
    works when B is preshuffled (`shuffle_weight(w, (16, 16))`): each lane's 16 contiguous bytes already are its MFMA
    fragment, so no LDS reshuffle is needed. Example: 97 KB.
  - Hide latency by prefetching `b_ahead` tiles; keep `b_ahead + 1` register sets.
  - Register arrays need compile-time indices. With `b_ahead == 1` copy "next" → "current" each step; with
    `b_ahead > 1` unroll the K loop by `b_ahead + 1` so the set index becomes a constant.
  - Put `sched_barrier(0)` after the prefetch so it is issued early (P-18).
- **Limit**: every extra set costs VGPRs; the tuned table uses bd1..bd3.
- **Source**: `mxfp8_bmm_mxfp8_out` `b_direct`, `load_b_global`, `prefetch_b`, 2026-11.

### P-14 Load read-once data non-temporally

- **When**: data each workgroup reads once and nobody reuses soon, e.g. weights at small M (one M tile, so each B
  byte is read by one workgroup).
- **Do**: cache policy `aux=2` on the buffer load (`BufferCopy128b(2)` for register loads, the raw async-LDS call for
  DMA, P-10) so it does not evict reused data (A rows, scales) from L2.
- **Limit**: decide by measurement; the tuned table enables `_nt` for some large-tile configs too and not for others.
- **Source**: `mxfp8_bmm_mxfp8_out` `b_nt`, 2026-11.

## LDS layout

### P-11 When lanes read the same column of different rows, break the bank alignment

- **When**: a row stride that is a multiple (or divisor) of the bank period, and a read where lanes take different
  rows of the same column (MFMA A operands: 16 lanes read 16 rows; scale panels; epilogue staging).
- **Do**, pick the cheapest form:
  - **XOR swizzle** (row length a power-of-two number of 16-byte blocks): block `c` of row `r` lives at
    `c ^ (r % blocks)`. XOR is its own inverse, so writer and reader share one function. Requires power-of-two
    `tile_k`.
    ```python
    swz = row % k_blk16
    lo_off = base + (lo ^ swz) * 4          # dword units
    ```
  - **Row rotation** (tiny byte panels where padding is wasteful): dword `d` of row `r` lives at `(d + r) % W`.
  - **Row padding** (staging buffers): pad each row by 16 bytes (`tile_n + 8` bf16), so row `r` shifts by `16 r`
    bytes. Simplest index math, costs a little LDS.
  - Under async DMA, write the inverse on the source side (P-10).
- **Trick**: split a row offset into runtime and compile-time parts; put the constant part (`mi * 16` rows) into the
  LDS instruction's immediate offset and use only `const % W` in the rotation, so several fragments share one base
  register (`load_scale(..., const_row)`).
- **Source**: `mxfp8_bmm_mxfp8_out` `issue`, `load_a`, `issue_scales`, `load_scale`, `c_row`, 2026-11.

## Scheduling and addressing

### P-15 Remap tiles so that tiles sharing data run on the same XCD

- **When**: MI355X has 8 XCDs with separate L2s; workgroup `i` of a 1-D grid goes to XCD `i % 8`, so consecutive tiles
  (which share an A row block or a B column block) land in different L2s.
- **Do**: launch a 1-D grid padded to a multiple of 8 and remap at kernel start; guard padded workgroups:
  ```python
  per_xcd = ceildiv(tiles, 8) if padded else tiles // 8
  tile = bid_x % 8 * per_xcd + bid_x // 8
  # then decompose tile -> (m_tile, n_tile, group) with N fastest; `if tile < tiles: body()` when padded
  ```
  Optionally group M-major inside an XCD (`_group_m_major`) when B reuse matters more.
- **Source**: `mxfp8_bmm_mxfp8_out` `xcd_order` (from AITER), 2026-11.

### P-16 Let buffer bounds handle the tail; keep offsets small

- **When**: M (or any dimension) is not a multiple of the tile.
- **Do**:
  - Set `num_records` of the buffer resource to the valid bytes (up to row M−1). Out-of-range loads return 0 and
    out-of-range stores are dropped, so the main loop has no row checks.
  - For outputs, create the resource at the tile's top-left corner with `num_records = valid_rows * ld`: offsets stay
    small 32-bit values even when the whole tensor exceeds 2^31 bytes; assert the 32-bit limit on the host for
    inputs addressed from the tensor base.
  - Reuse the main loop's LDS for the epilogue (it is dead after the last MFMA); plan `arena = max(main, epilogue)`.
- **Source**: `mxfp8_bmm_mxfp8_out` `_buffer`, `q_rsrc`, `check_config`, 2026-11.

### P-17 Make wave-uniform values scalar and hoist lane-invariant address math

- **Do**:
  - Wrap wave-uniform values (`tid // 64`, LDS DMA bases) in `rocdl.readfirstlane`: they move to SGPRs and the math
    that depends on them runs on the scalar unit. Mandatory for async-DMA LDS bases (M0).
  - When one copy round covers a whole number of swizzle periods, compute the lane's swizzled offset once outside the
    loop and add only a wave-uniform `i * rows * ld` per round (`a_lane`).
  - Write index math so that constants fold: `% m_warp` folds to 0 when `m_warp == 1`.
- **Source**: `mxfp8_bmm_mxfp8_out` `body()`, `a_lane`, 2026-11.

### P-18 Pin early-issued loads with `sched_barrier(0)`

- **When**: a prefetch or async copy must be issued before the MFMAs that hide its latency.
- **Do**: `rocdl.sched_barrier(0)` right after it; the scheduler then cannot move those instructions below the barrier.
  Check in the ISA that the loads sit before the MFMA block.
- **Source**: `mxfp8_bmm_mxfp8_out` `prefetch_b`, `step`, 2026-11.

## Fused epilogue

### P-19 Fuse output quantization into the GEMM epilogue

- **When**: the GEMM output is immediately quantized for the next layer (MXFP8 for `wo_b`).
- **Preconditions**:
  1. A quantization group never crosses a workgroup: require `tile_n % GROUP == 0` in the config check.
  2. Round the fp32 accumulators to the same intermediate dtype the unfused path wrote (bf16) *before* computing
     amax and codes; quantizing fp32 directly changes results.
  3. No split-K: partial sums cannot be quantized.
- **Do**:
  - MFMA leaves each lane with 4 rows of one column; quantization needs one row's contiguous group. Stage bf16 in LDS
    in MFMA layout (rows padded, P-11), barrier, then read rows: one thread per 8 columns (16 bytes), so 4 adjacent
    lanes own one 32-column group (P-20).
  - If the staged tile does not fit, do it in `c_rows` slices (largest divisor of `tile_m`, multiple of 16, that fits
    the reused LDS): 256 × 264 × 2 = 132 KB > 97 KB → two slices of 128 rows.
  - Write codes with one 8-byte store per thread (a wave writes contiguous rows) and the scale from lane 0 of each
    quad; bounds as in P-16.
- **Evidence** `[measured]`: AITER batched GEMM + separate Triton MXFP8 quant → one kernel, graph replay on MI355X:
  M = 1 / 1024 / 8192 / 16384: 8.35 → 6.56 µs (−21.4%), 40.39 → 35.45 (−12.2%), 297.75 → 246.77 (−17.1%),
  541.91 → 489.18 (−9.7%). Saves the bf16 round trip (268 MB write + 268 MB read at M = 16384) and a launch.
  End-to-end DSv4.1-Flash prefill 16k −0.75%.
- **Source**: amd-kernels branch `dsv41-flash-woa-quant-fuse` b339d61; task notes
  `vllm-work-files/tasks/dsv41_flash_wo_a_mxfp8_out/`, 2026-11.

### P-20 Reduce across a quad with two DPP steps

- **When**: a small group (here 32 columns = 4 lanes × 8 values) needs a max / sum shared by all its lanes.
- **Do**: reduce in-lane first, then `quad_perm [2,3,0,1]` (`dpp_ctrl 0x4E`) and `quad_perm [1,0,3,2]` (`0xB1`):
  ```python
  def _max_dpp(a, ctrl):
      b = fx.Int32(_rocdl_ops.update_dpp(T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(_bits(a)),
                                          ctrl, 0xF, 0xF, True)).bitcast(fx.Float32)
      return _maxnum(a, b)
  a = _max_dpp(_max_dpp(a, 0x4E), 0xB1)   # all 4 lanes hold the group max
  ```
  DPP moves 32-bit integers, so bitcast floats. No LDS, no barrier. Lay the work out so the group maps to a quad
  (`chunks` and `threads` multiples of 4) and keep quads converged (R-11). Wider groups need row-level DPP or
  `ds_swizzle`.
- **Source**: `mxfp8_bmm_mxfp8_out` `_max_dpp`, `_e8m0`, 2026-11.

### P-21 Replace float math in a heavy epilogue with exact bit tricks — and count epilogue instructions

- **When**: the epilogue is not hidden. With VGPRs full (512 VGPR+AGPR, 1 wave per SIMD) no other wave's main loop
  overlaps it, so every epilogue instruction adds to kernel time.
- **Do**:
  - E8M0 scale `clamp(ceil(log2(amax / 448)) + 127, 0, 254)` from bf16 bits: `E = bits >> 23`,
    `m = (bits >> 16) & 0x7F`, `s = E − 8 + (m > 96)`, clamp below at 0 (448 = 1.75 · 2^8, 1.75 = 1 + 96/128). Exact
    because bf16 has 7 mantissa bits, so amax/448 is never within 0.45% of a power of two; verified on all 32640
    non-negative finite bf16 values. Keep `max(amax, tiny)` to match the reference.
  - Build `2^(127 − s)` as `(254 − s) << 23` bitcast to fp32 (multiplying by it is exact).
  - bf16 → fp32: low half `w << 16`, high half `w & 0xFFFF0000`.
  - fp32 → e4m3 pairs with `llvm.amdgcn.cvt.scalef32.pk.fp8.f32` (two calls fill one dword).
  - Before adopting any bit trick, prove it equal to the float formula exhaustively over the input domain.
- **Evidence** `[measured]`: integer E8M0 instead of division + log2 + ceil + denormal branch: M = 16384, 502 → 488 µs.
- **Source**: `mxfp8_bmm_mxfp8_out` `_e8m0`, `_unpack8`, `_codes`, 2026-11.

## Dispatch

### P-22 Choose the tile per M from a tuned table

- **Do**:
  - Small M: small tiles so the workgroup count reaches the CU count (M = 16: 256×256 gives 1 × 4 × 8 = 32 workgroups
    on 256 CUs and 6% useful rows; t16x32 gives 256). Large M: big tiles for reuse (M = 16384: 2048 workgroups).
  - Start from a measured table (AITER's tuned CSV), merge adjacent equal rows into M ranges, round M up to the next
    range; generate config names in the same format so tuned names parse into configs.
  - Compile every config in warm-up (R-06), one `WARM_UP_SIZES` entry per range.
- **Source**: `mxfp8_bmm_mxfp8_out` `host.py` `_TABLE`, `select`, 2026-11.
