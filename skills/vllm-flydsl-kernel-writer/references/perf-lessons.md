# Performance lessons

Rules learned from real FlyDSL kernel work on AMD Instinct (gfx950). Each entry: the rule, when it applies, how to do
it, the evidence, and the source. `[measured]` = measured on hardware; `[inferred]` = from ISA or reasoning only.

Contents

- Regime: latency-bound small kernels — P-01, P-02, P-03, P-04
- Integer arithmetic — P-05
- Memory access — P-06
- Atomics — P-07
- Fusion — P-08
- MFMA GEMM main loop and fused epilogue — P-09..P-22 in [gemm-lessons.md](gemm-lessons.md)

---

## Regime: latency-bound small kernels

### P-01 Count dependent memory round trips on one wave, not instructions

- **When**: the grid fits in one wave of the GPU (e.g. one wave per row, 132/198 decode rows on 256 CUs). All waves
  start and end together, so kernel time ≈ launch + one wave's critical path.
- **Do**: write down the chain of loads whose *address* depends on an earlier load or computation result (each one is
  a full round trip: issue → `s_waitcnt vmcnt` → use). Shorten that chain first; instruction count comes second.
- **Evidence** `[measured]`: removing one dependent `replica_count[id]` load from the tail of the DSv4.1 router top-k
  saved a constant ~0.1 us per layer at 132, 198 and 1024 rows (0.43 → 0.32, 0.56 → 0.44, 0.57 → 0.47 us). A
  row-independent saving is the fingerprint of a per-wave critical-path cut. 0.1 us ≈ 260 cycles at ~2.4 GHz ≈ one
  cached memory round trip.
- **Source**: Inferact/amd-kernels#52 review (whx-sjtu), 2026-12-21.

### P-02 Preload lane-owned data whose address does not depend on the runtime decision

- **When**: a value is looked up *after* a selection (argmax / top-k / routing), but each lane already knows the fixed
  set of candidates it owns (lane `l` owns experts `EPL*l .. EPL*l+EPL-1`).
- **Do**: load the lane's candidate values at kernel entry next to the other entry loads (e.g. with `bias`). After each
  selection round, pick the winner's value with the same in-lane `bi` select + `readlane(..., win)` that already
  broadcasts the weight, and park it in lane `k` like the selected id.
- **Limit**: only when the per-lane footprint is small. Replica counts were 6 × 8 B = 48 B/lane; the full mapping row
  would be 6 × 9 × 8 = 432 B/lane and its column depends on a hash of the selected value, so it stays a tail load.
- **Cost**: ~7 extra instructions per round (selects + one `readlane`) and a few VGPRs; free when the kernel runs
  one wave per CU (no occupancy to lose). Check occupancy before applying it to multi-wave kernels.
- **Evidence** `[measured]` + `[inferred]`: together with P-03 and P-05: −26% / −21% EPLB mapping overhead at 132 /
  198 rows; ISA shows the tail after the last `readlane` shrank from 216 to 59 instructions and from 2 to 1 dependent
  load. P-02 is the main contributor by ISA (not measured alone).
- **Source**: Inferact/amd-kernels#52 `_eplb_preload`, 2026-12-21.

### P-03 Issue selection-independent scalars at kernel entry

- **When**: a flag or scalar (`record`, `unpadded`, a mode switch) is read late in the kernel but does not depend on
  the row or the selection.
- **Do**: load it at entry with the big entry loads; it rides along with a wait that already exists. The compiler does
  not always hoist it for you (here it was issued after the modulo).
- **Evidence** `[inferred]`: before the fix `record` was issued next to the map load, so it cost no extra round trip,
  but it was still on the tail; after the fix it issues at ~instruction 35 with the partials.
- **Source**: Inferact/amd-kernels#52, 2026-12-21.

### P-04 Removing one dependency can unlock compiler scheduling

- **When**: after shortening a dependency chain.
- **Do**: re-dump the ISA and look again; the compiler may now hoist the remaining load above earlier compute.
- **Evidence** `[inferred]`: once the replica count came from a register, LLVM moved the map load *above* the last
  round's weight math, so only ~10 instructions remain between the map returning and the atomic.
- **Source**: Inferact/amd-kernels#52, 2026-12-21.

## Integer arithmetic

### P-05 Prove the value range, then use the narrowest unsigned type

- **When**: any `/` or `%` in a kernel. GPUs have no integer divide; 32-bit `%` expands to ~15–20 instructions, 64-bit
  to ~110 plus a runtime `BypassSlowDivision` branch.
- **Do**:
  - A 32-bit multiply wraps, which *is* `mod 2^32` — drop the `& 0xFFFFFFFF`.
  - Write a constant ≥ 2^31 as `value - 2**32` to build it as int32 (same bits; multiply only sees bits).
  - Use **unsigned** remainder (`_arith.RemUIOp`), never signed: a hash with the top bit set is negative as int32
    (e.g. 3,668,340,011 → −626,627,285, `% 3` = −2, an out-of-range index).
  ```python
  KNUTH = 2654435769 - 2**32  # floor(2^32 / phi) as int32
  hashed = _arith.MulIOp(fx.as_ir_value(fx.Int32(t)), fx.as_ir_value(fx.Int32(KNUTH))).result
  slot = fx.Int32(_arith.RemUIOp(hashed, fx.as_ir_value(rc)).result)
  ```
- **Check the ISA before claiming a win**: LLVM already guarded the 64-bit `%` with a high-word test, so the ~110
  instructions were always skipped at runtime. The real saving was the branch, exec-mask juggling, 64-bit moves and
  i-cache (1060 → 963 static instructions), much less than "100 instructions".
- **Source**: Inferact/amd-kernels#52, 2026-12-21.

## Memory access

### P-06 Read only the words you need from wide tables with vector loads

- **When**: a lane reads a contiguous run of int64 entries whose values fit in 32 bits (vLLM EPLB tables are int64).
- **Do**: `buffer_load` the run as `vec_width=4` int32 vectors and take the low word of each int64 (little endian:
  element `2 * (i % 2)` of vector `i // 2`). Index buffers in 4-byte units. The compiler narrows a load whose last
  word is unused (`dwordx4` → `dwordx3`).
- **Source**: Inferact/amd-kernels#52 `_eplb_preload`, 2026-12-21.

## Atomics

### P-07 Atomics on one address serialize; split their cost out before optimizing around them

- **When**: a kernel counts into a small table (expert load, histograms).
- **Do**:
  - Measure the atomic share by toggling the counting switch (see M-04). In the router, atomics were more than half
    of the EPLB cost (132 / 198 / 1024 rows: ≈ 0.43 / 0.62 / 4.26 of 0.75 / 1.06 / 4.73 us) `[measured]`.
  - Estimate contention as picks per slot = rows × top-k / slots. Fewer slots means a longer queue even with fewer
    atomics: top-3 / 136 slots (~23 per slot) cost more than top-6 / 392 slots (~16) at 1024 rows `[inferred]`.
  - The kernel ends only when the last atomic lands, even though the wave does not wait for a return value.
  - Options (not yet measured): pre-aggregate in LDS per workgroup and issue one global atomic per slot (needs more
    than one row per workgroup); let the caller turn counting off on steps that do not need it; count after the fact
    from the ids in another kernel.
- **Source**: Inferact/amd-kernels#52, 2026-12-21.

## Fusion

### P-08 Fuse a small dependent follow-up op into its producer

- **When**: a tiny op consumes the producer's output right away (placement after router top-k).
- **Do**: do it in the producer's epilogue while the values are still in registers; this saves a launch and a global
  round trip.
- **Evidence** `[measured]`: EPLB placement fused into the router top-k: +0.84 / +1.17 us per layer at 132 / 198
  rows, vs +3.36 / +3.58 us for vLLM's separate (already vectorized) placement kernel.
- **Evidence** `[measured]`: MXFP8 output quantization fused into the `wo_a` batched GEMM epilogue: −9.7% to −21.4%
  kernel time (see P-19 for the GEMM-specific preconditions).
- **Source**: Inferact/amd-kernels#52, vllm-project/vllm#75188, 2026-12-21; amd-kernels `mxfp8_bmm_mxfp8_out`
  b339d61, 2026-11.
