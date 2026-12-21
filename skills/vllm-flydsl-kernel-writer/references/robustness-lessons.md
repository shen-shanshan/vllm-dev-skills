# Robustness lessons

Correctness traps and review findings from real FlyDSL kernel work. Each entry: the rule, how to apply it, the
evidence, and the source.

Contents

- Memory safety — R-01, R-02
- Invalid inputs — R-03, R-04
- CUDA graphs and mutable state — R-05, R-06
- Tests that can fail — R-07, R-08
- Repo conventions reviewers enforce — R-09

---

## Memory safety

### R-01 Load a scalar with its real width

- **Do**: a 1-byte `bool` scalar is read with `create_buffer_resource_from_addr(ptr, num_records_bytes=1)` and
  `buffer_load(..., vec_width=1, dtype=fx.Int8)`, then `!= 0`. A 4-byte `Int32` load of a 1-byte tensor reads 3
  bytes past it — out of bounds when the bool is the last element of an allocation.
- **Test**: put the scalar in the last byte of a tensor (`buf[-1:]`).
- **Source**: shen-shanshan/amd-kernels#1 (benenzhu), fix of the EPLB `record` read, 2026-12.

### R-02 Signed vs unsigned in index math

- **Do**: any value that can reach 2^31 (hashes, byte offsets of large tensors) uses unsigned ops (`RemUIOp`,
  `DivUIOp`, unsigned compares) or int64. A signed remainder of a "negative" hash produces a negative index.
- **Source**: Inferact/amd-kernels#52 (see P-05), 2026-12-21.

## Invalid inputs

### R-03 Fold every invalid state into one `valid` mask

- **Do**: compute `valid` once from all conditions (padding row, id out of range, `replica_count <= 0`, row ≥
  unpadded) and derive both outputs from it: invalid → id `-1`, no counting, a safe dummy index (`valid.select(x, 0)`)
  for any load that still runs. Do not let one output depend on table contents the mask should have overridden
  (e.g. `mapping[sid, 0]` when `rc == 0`).
- **Source**: shen-shanshan/amd-kernels#1 zero-replica fix, 2026-12.

### R-04 Validate the host contract cheaply

- **Do**: the host checks shapes (e.g. `mapping.shape[1] >= 1`), dtypes and that every tensor is on the same device
  before launch, using host metadata only (no `.item()`, no sync).
- **Source**: shen-shanshan/amd-kernels#1 `_check_eplb`, 2026-12.

## CUDA graphs and mutable state

### R-05 Tables rewritten in place between graph replays must be read at every launch

- **When**: the caller mutates a tensor with `copy_` between replays of a graph captured with its pointer (vLLM
  dynamic EPLB rewrites `logical_to_physical_map` / `logical_replica_count` in `_commit_eplb_maps*`).
- **Do**: read such tables from memory in every launch (preloading at kernel entry is fine; baking them into
  compile-time constants or host-side caches is not).
- **Test**: capture, replay, overwrite the tables in place with a different placement, replay again, and compare ids
  and counters with the reference.
- **Source**: Inferact/amd-kernels#52 review (whx-sjtu), 2026-12-21.

### R-06 Every variant the server can hit compiles during warm-up

- **Do**: add every new mode (e.g. the `eplb` modes) to the warm-up walk and to `test_warmup_no_compile_after`.
- **Source**: Inferact/amd-kernels#52 review, kernel rule 4, 2026-12-21.

## Tests that can fail

### R-07 Cover the values production reaches, not just the easy ones

- **Do**: list the value ranges the served config produces and make sure each code path sees one. Example: the test
  table builder gave each expert at most 2 replicas, so `hash % rc` with `rc > 2` never ran, while `lpt_2d` with R=8
  gives hot experts several. Add an expert with 3–4 replicas.
- **Source**: Inferact/amd-kernels#52 review, 2026-12-21.

### R-08 Prove a new test can catch the bug it targets (mutation check)

- **Do**: break the kernel on purpose in the way the test should detect (e.g. clamp the replica count to 2), run the
  tests, confirm they fail, then revert. Record the failing count in the PR or notes.
- **Evidence**: clamping `rc` to 2 made 21 new tests fail.
- **Source**: Inferact/amd-kernels#52, 2026-12-21.

## Repo conventions reviewers enforce

### R-09 amd-kernels review checklist (beyond the add-kernel skill)

- The torch reference lives in the package's `reference.py` with a docstring stating the contract (e.g.
  `eplb_place_reference`: hash rule, which inputs map to `-1`, when a pick is counted); tests import it and never
  define their own (kernel rule 3).
- Entry READMEs stay within 60 lines; design details go into the kernel module docstring. The warm-up entry line says
  which variants it compiles.
- **Source**: Inferact/amd-kernels#52 review, 2026-12-21.
