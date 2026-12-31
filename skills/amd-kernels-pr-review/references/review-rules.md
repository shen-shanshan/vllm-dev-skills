# amd-kernels review rules

Contents

1. Sources of truth (read them from the PR's base every time)
2. PR types and what each must be checked for
3. Repo rules checklist (K1-K7, op entries, writing rules, PR body)
4. Kernel quality: applying the FlyDSL playbook
5. Gates, severity and AI-code diagnostics

---

## 1. Sources of truth

The repo's rules change often. Never review from memory or from this file alone: read the current text at the PR's
base commit (`<base>` = `baseRefOid` from the fetched JSON, or `upstream/main`):

```bash
cd $AK   # the amd-kernels clone (SKILL.md step 2), with the Inferact remote as `upstream`
for f in README.md AGENTS.md .agents/skills/add-kernel/SKILL.md docs/op_entries.md; do
  git show <base>:$f; done
```

| File | Holds |
|---|---|
| `README.md` "Kernel rules" | K1 AMD only, K2 FlyDSL only, K3 the torch reference is the contract, K4 every variant compiles before serving, K5 one kernel per served shape, K6 names carry computation and shape, K7 deterministic (no atomic adds into outputs); the layout |
| `AGENTS.md` | writing rules: comments, no history, attribution header, no AITER comparison, docstrings, imports, entry README format |
| `.agents/skills/add-kernel/SKILL.md` | order of work, case A (new shape) vs case B (new family), gates, pre-PR checklist, "Do not" list |
| `docs/op_entries.md`, `amd_kernels/README.md` | op-entry contract: `<op>`, `<op>_blocker`, `<op>_shapes`, `prepare_<op>`, `Routes`, `Rows`, category re-exports |

If a rule below disagrees with these files, the files win; note the drift to the user so this file can be updated.

A PR is often of several types (e.g. A + D: a new shape package plus new `Rows` spans): apply the checks of each.

**Twin package.** Most new packages are copies of an existing one for another shape (the module docstring or the PR
body names it; otherwise the closest name in the same category). Diff the new package against its twin
(`git diff <base>:<twin path> pr-<N>:<new path>` per file) and read the twin's tests, README and constants: missing
tests, a missing measurement line, or a fix the twin has and the copy lacks are the most productive findings.

Reviewer comments on merged PRs show how the rules are enforced in practice:
`gh api repos/Inferact/amd-kernels/pulls/<n>/comments` on a few recent merged PRs of the same category.

## 2. PR types

| Type | Recognize by | Must check |
|---|---|---|
| A. New shape package for an existing op | new `amd_kernels/<cat>/<op>_<shape>/`, one `Routes` line in `<op>_common` | K3-K6, layout, tests + benchmark, `Routes` key, blocker accepts the key, README index line; kernel quality (section 4) |
| B. New op / family | new `<op>_common/` + shape package(s), category `__init__` re-export | everything in A + entry contract (blocker signature, host metadata only, `first(...)`, `<op>_shapes`, `prepare_<op>` when it binds a weight), `tests/test_op_entries*.py` cases |
| C. Faster kernel / new tier in an existing package | kernel.py / host.py diff, new tuned rows, new mode flag | before/after graph-replay table with the baseline named; bitwise or tolerance claim still true; every new mode / tier warmed up (K4) and tested; no regression at other row counts; README table replaced, not appended |
| D. Rows / routing / entry only | `Rows(...)`, `Routes`, blocker changes | numbers behind the new row spans (asked from the author if missing); blocker still host-metadata only; callers in vLLM still resolve |
| E. Multi-GPU (`ranks<n>`, fused EP, collectives) | IPC, flags, tickets, peer pointers | K7 (atomics only count tickets / flags), ordering and fences, hang-safety, graph-replay safety of mutable flags, tests on the real rank count |
| G. Cooperative single-GPU launch | workgroups that wait on others in the same launch (tickets, spin on flags, a persistent grid, "last workgroup" reductions) | co-residency: every workgroup that must be resident at once fits the smallest gfx950 part (MI350P has 128 CUs; CPX/DPX partitions have fewer) — the package declares `RESIDENT` so `Routes` declines on a smaller GPU (Inferact/amd-kernels#98); spins have an exit or cannot deadlock; graph-replay reset of the tickets |
| F. Infra / CI / tools / docs | `tools/`, `.github/`, `docs/`, `env.sh`, `pyproject.toml` | does it keep the vLLM pin flow (`docs/vllm_integration.md`) and the CI image assumptions; docs match code |

## 3. Repo rules checklist

Run `scripts/check_pr_layout.py` first; it covers the mechanical half of this list. Verify each hit in the code, then
check the rest by reading. Cite these rules by their public names in the report ("Kernel rule 7", "AGENTS.md").

### Kernel rules (README)

- **K1 AMD only**: no platform-agnostic API, no kernel registry; the host picks the variant by shape.
- **K2 FlyDSL only**: no Triton / Gluon / HIP / C++ sources; glue is torch ops or FlyDSL. Inline asm and raw ROCDL
  intrinsics are fine.
- **K3 reference is the contract**: one function per op in the package's `reference.py`. Its docstring states where
  every rounding and quantization happens, the scale layout, the accumulate dtype and the tolerance (bit for bit where
  the kernel matches exactly, else cosine ~1; two runs always bitwise). Tests and benchmarks import it and never write
  their own reference. Test shapes are the served ones, including CUDA graph padding rows.
- **K4 every variant compiles before serving**: the public function is wrapped with `amd_kernels.warm_up.entry`
  (which compiles every size of a mode on that mode's first call, in worker processes) or compiled by
  `prepare_<op>`. Count the modes the entry can be called with (flags, tiers, `block_m`, zeroed / not, dtypes): each
  one a server can hit must be warmed, and the no-compile-after test must walk every one of them, not just the
  default.
- **K5 one kernel per served shape**: a new shape gets its own package; do not add a branch for it to another
  shape's kernel.
- **K6 names**: computation + shape tokens (`h`, `i`, `e`, `n` / `k`, `top<k>`, `ranks<n>`, `d`, `rot`, ...); never
  the model release, deployment, iteration or origin. The token count is a runtime argument.
- **K7 deterministic**: no atomic adds into outputs; split-K and expert partials are summed in a fixed order (reduce
  kernel, last workgroup of a tile, the next kernel). Atomics only count tickets and flags.

### Op entries (`docs/op_entries.md`)

- Callers import from `amd_kernels.<category>` only; the category `__init__.py` only re-exports; importing a
  category imports no shape package and no FlyDSL (`tests/test_entry_convention.py`).
- `<op>_blocker` takes the op's arguments (same names and order), reads host metadata only (shapes, dtypes, strides,
  devices; never `.item()` or tensor values), cheapest checks first through `first(...)`, and returns `None` only
  where the kernel serves the call and beats the caller's path (`Rows`).
- Shape key -> package only in `Routes`; row spans only in `Rows` (or the shape package's tuned rows); no
  `_SHAPE_HOSTS`-style tables elsewhere and no row table in the caller.
- `prepare_<op>` for ops that bind a weight, workspace or communicator: takes the checkpoint layout, compiles every
  variant the caller can hit, returns a `Prepared` handle or a reason string.
- `Rows` and performance tables come from measurement on the target GPU, never from an estimate.

### Writing rules (`AGENTS.md`)

- Minimal comments: only a reason the code cannot show (hardware hazard, measured crossover, ordering a caller
  relies on).
- No history in code, docstrings or READMEs (no superseded variants, dates, commit references).
- Adapted code: SPDX lines, then `# Portions adapted from <project> (<PR URL>), <path> at <rev>:` and the source's
  SPDX + copyright lines; the module docstring names in one sentence what came from where.
- No comparison with AITER in READMEs, docstrings or comments.
- A measured constant gets at most one line: the result and where the sweep lives.
- Imports: AGENTS.md says the package itself (relative), torch, FlyDSL and AITER. In practice every package also
  imports the repo's shared helpers (`amd_kernels.common`, `routes`, `warm_up`); do not flag those. Flag imports of
  another shape package or of third-party modules.
- Entry README: at most 60 lines, four sections (what it does incl. numerics contract; entry points one line each;
  performance: one graph-replay table M -> us vs the baseline; tests: the commands). A new result replaces the table.
  "Baseline" and "no comparison with AITER" fit together: the baseline is named as the path the server runs today
  ("the path vLLM serves for this layer today"), never as "AITER". Many merged READMEs show no baseline row at all;
  ask for one (⚠️) when the PR's `Rows` spans rest on that comparison, otherwise it is a 📝 note.
- One line per new package / family in `amd_kernels/README.md`.

### PR body

- States the case (new shape / new op / faster kernel), the served shapes, and the numerics contract.
- Pastes the commands and results of the host-only convention tests and the package tests.
- Performance: CUDA graph replay over inputs larger than the LLC, the baseline path named, the GPU, the row counts
  served. Untraceable numbers are `[unverified]`.

## 4. Kernel quality: applying the FlyDSL playbook

Read the playbook of `vllm-flydsl-kernel-writer` (`~/.claude/skills/vllm-flydsl-kernel-writer/references/`):
`perf-lessons.md`, `robustness-lessons.md`, `measure-and-verify.md`, and `gemm-lessons.md` for GEMM / MFMA /
fused-epilogue kernels. Lesson IDs are internal: state the problem in plain words in the report, never "P-05".

Questions to answer for every kernel the PR adds or changes:

1. **Regime**: grid vs 256 CUs, waves per CU, bytes, FLOPs at the served row counts. Latency-bound (one wave of the
   GPU) → is there an avoidable dependent load on the critical path, and are selection-independent loads issued at
   entry? Bandwidth-bound → vector widths, read-once data, L2 / XCD locality. Compute-bound → MFMA tiles, occupancy.
2. **Integer math**: 64-bit or signed `/`, `%` where an unsigned 32-bit range is provable; hashes or byte offsets
   that can reach 2^31 must be unsigned or 64-bit.
3. **Memory safety**: scalars loaded with their real width; buffer `num_records` covering exactly the valid bytes;
   32-bit offsets proven to fit (host assert); tails handled by buffer bounds or one `valid` mask, not by reading
   past the allocation.
4. **Invalid inputs**: every invalid state (padding rows, ids out of range, empty groups) folds into one mask that
   drives all outputs.
5. **Pipelines (GEMM-like)**: LDS read before the next stage's async copy (no `vmcnt(0)` inside a step); stage count
   vs LDS budget (≤ 160 KB); bank conflicts on same-column reads (swizzle / rotation / padding); `sched_barrier`
   after early prefetches; `readfirstlane` for wave-uniform values and async-DMA bases.
6. **Epilogue / fusion**: quantization groups inside one workgroup; rounding to the same intermediate dtype as the
   unfused path; cross-lane reductions with converged quads (`select` clamp, masked stores); heavy float math in an
   epilogue that cannot be hidden (full VGPRs).
7. **Atomics, multi-GPU and inter-workgroup waits**: atomics only for tickets / flags (K7); contention (picks per
   slot); memory ordering and fences between ranks; flags reset safely between graph replays; any workgroup that
   waits for another one in the same launch needs co-residency (type G: `RESIDENT`, smallest part 128 CUs).
8. **CUDA graphs and state**: tables rewritten in place between replays are read every launch; nothing value-
   dependent is baked into compile-time constants or host caches.
9. **Tests that can fail**: production value ranges reached (e.g. replica counts > 2, max row tier, partial last
   tile); a mutation check for the new path when the PR adds a subtle branch; bitwise claims backed by a test.
10. **Measurement**: graph replay, A/B against the baseline commit with run-to-run spread; per-change attribution
    only from separate runs or ISA, labelled as inferred.

Optional evidence (only when the user asks for a deep / verified review, and only on an idle GPU — check
`rocm-smi --showpids` first): run the package tests from a scratch clone of the PR head, dump the ISA (playbook
`measure-and-verify.md`) and check scratch spills in the main loop, `.group_segment_fixed_size`, dependent waits.
Findings from these runs are `[已验证]`; reasoning from the diff alone is `[推测]` unless the code proves it.

## 5. Gates, severity and AI-code diagnostics

- **🔴 必须修复** needs a concrete trigger: the row count / shape / mode / rank count / input values that produce a
  wrong result, a hang, an out-of-bounds access, a nondeterministic output, or a compile while serving. A broken
  Kernel rule with a runtime effect (an atomic add into an output, a variant missing from warm-up) is 🔴.
- **⚠️ 建议修复**: repo-rule violations without a runtime effect (README over 60 lines, missing index line, history or
  AITER comparison in docs, own reference in tests, missing benchmark), missing tests for a new path, performance
  left on the table with a clear cause.
- **📝 建议/备注**: style, naming nits, follow-ups.
- **Number provenance**: every number in the PR body or README traces to a script and config; otherwise
  `[unverified]` and an ask.
- **CI**: `kernel-tests-mi355x` / `kernel-tests-mi350x` red is not automatically the PR's fault; compare with main
  and look at the log before blaming the diff. Pending or missing checks → say CI status is unknown.
- **Mergeability**: `gh pr view <N> -R Inferact/amd-kernels --json mergeable,mergeStateStatus`; do not rely on
  `git merge-tree --write-tree` (git < 2.38 lacks it and prints misleading output).
- **Partly verified findings**: mark a finding `[已验证]` only for what the code proves (e.g. "nothing declines
  this launch on a 128-CU GPU"); state the consequence that rests on the author's word or on hardware ("it hangs")
  as such, and phrase it as a question in the English comment.
- **AI-code diagnostics**: hallucinated symbols (does every FlyDSL / ROCDL / AITER call exist in the installed
  version?), twin divergence (a copied shape package whose fix was not applied to its twin), safety theater (checks
  that can never fire), tests calibrated to pass (reference computed by the kernel's own helper, tolerances widened
  until green), magic constants without a measurement line (LDS sizes, tile tables, fp8 max 448 / 240).
- **Blind-spot question** before writing: is there any correctness risk, resource hazard or edge case in this diff
  that none of the above caught?
