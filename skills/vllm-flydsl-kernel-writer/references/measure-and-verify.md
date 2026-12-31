# Measuring and verifying a FlyDSL kernel change

How to get numbers and ISA evidence you can trust. Entries are numbered M-xx so lessons can cite them.

Contents

- M-01 Environment
- M-02 Timing with CUDA graph replay
- M-03 A/B against a baseline commit
- M-04 Split the cost before optimizing
- M-05 Dump the ISA
- M-06 Read the ISA
- M-07 Attribute a combined change

---

### M-01 Environment

- In an amd-kernels checkout: `source env.sh` (ROCm SDK, checkout on `PYTHONPATH`, FlyDSL ≥ 0.5.5, JIT caches in
  `<repo>/.cache`). Then `HIP_VISIBLE_DEVICES=<n> python3 -m pytest -q tests/<category>/<package>`.
- Before a timing run, check the GPU is idle (`amd-smi` / `rocm-smi --showpids`); another container may share it.

### M-02 Timing with CUDA graph replay

- Capture N back-to-back launches (e.g. the 40 MoE layers of a decode step, each with its own inputs and outputs) in
  one CUDA graph; warm up 3×, replay `iters` (200) times per sample, report the median of 5 samples in us per layer.
- Time the served row counts (e.g. 132 / 198 decode rows per GPU, plus a large one such as 1024).
- Report the kernel delta against the same graph without the feature (e.g. router with vs without `eplb`) when the
  feature is an add-on.
- Inputs larger than the LLC when the kernel is bandwidth-bound; small cached tables are realistic for
  latency-bound decode kernels that are replayed every layer.

### M-03 A/B against a baseline commit

- Build the baseline next to the candidate: `git archive <base-sha> | tar -x -C /tmp/ak_old`, then put
  `/tmp/ak_old` first on `PYTHONPATH`. Print `amd_kernels.__file__` in the benchmark to prove which one ran.
- For deltas around 0.1 us: alternate old / new runs, at least 2 rounds each, report the same-version spread (it was
  ≤ 0.05 us) and require the same direction at every row count before calling it a win.

### M-04 Split the cost before optimizing

- Find a runtime switch that removes one part of the work (e.g. `record` off skips the atomic counting) and subtract
  the two timings. Do this *first*: it sets the ceiling of an optimization. In the router, the mapping chain was only
  0.43 / 0.56 of 0.84 / 1.17 us; the rest was atomics, so the tail fix could only reach ~0.1 us per layer.

### M-05 Dump the ISA

```bash
FLYDSL_RUNTIME_CACHE_DIR=$(mktemp -d) FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=/tmp/asm_new python3 dump.py
```

- Use an empty runtime cache dir: a JIT cache hit skips compilation and dumps nothing.
- `dump.py` = one call of the entry with the served shape and the variant under study (shape tier, gate layout,
  feature mode); several variants may compile, pick the right kernel by name.
- Do the same for the baseline (M-03) into another directory.

### M-06 Read the ISA

Run [`scripts/isa_stats.py`](../scripts/isa_stats.py) on baseline and candidate:

```bash
python3 scripts/isa_stats.py old.s new.s --kernel <name-substring> [--tail-after '^v_readlane'] [--show-tail]
```

It prints static instructions, `s_waitcnt`s, memory ops, branches, exec-mask saves, VGPR / SGPR / LDS / scratch, and
for the tail after the last `--tail-after` match: instructions, waits, loads, atomics, branches. Choose
`--tail-after` as the end of the phase you are studying (the last `readlane` closes a wave-wide reduction).

What to look for:

- **Dependent waits on the critical path**: a load followed soon by `s_waitcnt vmcnt(0)` whose result feeds the next
  load's address. Each one is a full round trip (P-01).
- **Dead-at-runtime blocks**: a large block behind `s_and_saveexec` + `s_cbranch_execz` may never execute (LLVM
  `BypassSlowDivision` guards 64-bit division with a high-word check). Do not count it as saved work (P-05).
- **Scratch > 0** means spills: find where the `scratch_` loads / stores are (`grep -n scratch_`). Spills inside the
  main loop must be fixed before anything else; a few dwords saved in the prologue and restored in the epilogue are
  acceptable (`mxfp8_bmm_mxfp8_out` t256x256: VGPR 512 / AGPR 256, 3 dwords, none in the loop).
- **LDS**: `.group_segment_fixed_size` must equal the planned arena (99328 for that config); a mismatch means the
  layout math and the code disagree.
- **VGPR growth**: free at one wave per CU; at higher occupancy compare against the occupancy cliffs.
- The counts include `s_endpgm`; compare deltas, not absolutes.

### M-07 Attribute a combined change

- When several changes are measured together, say so. Attribute per change only from ISA or a separate run, and
  label the attribution `[inferred]` in notes and tutorials.
