---
name: vllm-flydsl-kernel-writer
description: Write, optimize and review FlyDSL GPU kernels for AMD Instinct GPUs (MI355X / gfx950, e.g. in Inferact/amd-kernels for vLLM) using a growing playbook of performance lessons, robustness pitfalls and measurement methods learned from past local tuning and reviewer feedback; and, when the user asks, distill the lessons of the current kernel work into that playbook so later kernels are faster and more robust. Use when writing a new FlyDSL kernel, optimizing or debugging one (latency, ISA, atomics, register pressure, CUDA graph replay timing), addressing review comments on one, or when the user asks to fold this session's kernel lessons into the skill. Triggered by requests like "用 FlyDSL 写一个 xxx kernel", "优化这个 flydsl kernel 的延迟", "帮我看看这个 kernel 的 ISA", "处理 amd-kernels PR 的 review 意见", "把这次 kernel 优化的经验总结进 skill", "write a FlyDSL kernel for ...", "distill these kernel lessons into the skill", "/vllm-flydsl-kernel-writer".
---

# vLLM FlyDSL Kernel Writer

Two modes:

- **Write / optimize** a FlyDSL kernel, applying the playbook below.
- **Distill**: fold the lessons of the current kernel work into the playbook, only when the user asks.

Talk with the user in Chinese; code, comments, commit messages, PR text and the playbook files stay in English.

## Playbook

| File | Holds | Read when |
|---|---|---|
| [references/perf-lessons.md](references/perf-lessons.md) | P-xx performance rules | before designing or optimizing |
| [references/gemm-lessons.md](references/gemm-lessons.md) | P-09..P-22 MFMA GEMM main loop and fused epilogue | before writing a GEMM-style or MFMA kernel |
| [references/robustness-lessons.md](references/robustness-lessons.md) | R-xx correctness traps and review findings | before writing code and before the PR |
| [references/measure-and-verify.md](references/measure-and-verify.md) | M-xx timing, A/B, cost split, ISA dump and reading | before any measurement |
| [references/lesson-log.md](references/lesson-log.md) | where every lesson came from, next free IDs | in distill mode |
| [scripts/isa_stats.py](scripts/isa_stats.py) | ISA summary and baseline-vs-candidate diff | after every kernel change |

In an amd-kernels checkout, the repo process (package layout, `reference.py`, `@entry` warm-up, `Routes` / `Rows`,
README format, attribution) belongs to its `add-kernel` skill (`.claude/skills/add-kernel/SKILL.md` or
`.agents/skills/`), its root `README.md` "Kernel rules" and `AGENTS.md`. Follow them; this skill adds the performance
and robustness lessons on top and does not repeat them.

## Mode 1: write / optimize

1. **Read the playbook**: the perf, robustness and measurement files (they are short), plus `gemm-lessons.md` for any
   GEMM / MFMA / epilogue-fusion kernel. Cite lesson IDs in your plan.
2. **Classify the regime** from the served shapes: grid size vs CU count (256 on MI355X), waves per CU, bytes moved,
   FLOPs. Latency-bound (grid ≤ one wave of the GPU, typical for decode rows) → per-wave critical path (P-01..P-04).
   Bandwidth-bound → bytes and vector width. Compute-bound → MFMA tiles and occupancy.
3. **Draw the critical path** before coding: list the loads in order and mark which addresses depend on an earlier
   load or decision. Hoist everything that does not (P-02, P-03); prove ranges and narrow integer types (P-05).
4. **Correctness first**: reference and contract tests before the kernel; apply R-01..R-08 while writing (scalar
   widths, unsigned index math, one `valid` mask, in-place table updates between replays, warm-up of every variant,
   production value ranges, mutation check).
5. **Verify with evidence**: dump ISA for baseline and candidate (M-05) and run `scripts/isa_stats.py` (M-06); time
   with graph replay and A/B (M-02, M-03); split costs with runtime switches (M-04). Never state a number you did
   not measure; label ISA-based attributions `[inferred]` (M-07).
6. **Self-review before the PR** against the checklist below.
7. **Offer to distill**: if the work produced something new (a speed-up with a clear cause, a bug, a review finding,
   a measurement trap), end with one line asking whether to fold it into the skill, listing 1–3 candidate lessons.
   Do not edit the playbook without the user's yes.

### Pre-PR checklist

- [ ] The critical path has no avoidable dependent load (P-01, P-02, P-03); the ISA confirms it.
- [ ] No 64-bit or signed `/`, `%` where the range fits unsigned 32-bit (P-05, R-02).
- [ ] Every scalar is loaded with its real width (R-01); invalid inputs map through one `valid` mask (R-03).
- [ ] Mutable tables are read every launch and tested with in-place rewrites between replays (R-05).
- [ ] Warm-up compiles every variant (R-06); tests reach production value ranges (R-07) and were mutation-checked (R-08).
- [ ] No scratch spills in the main loop (M-06); VGPR growth checked against occupancy.
- [ ] GEMM main loop: LDS is read before the next stage's copy is issued, no `vmcnt(0)` inside a step (P-09).
- [ ] LDS budget planned and matching `.group_segment_fixed_size`; same-column reads across rows are swizzled,
      rotated or padded (P-11, P-13, M-06).
- [ ] Timings come from graph replay with a same-version spread and a consistent direction (M-02, M-03).

## Mode 2: distill lessons into the skill

Run only when the user asks (e.g. "把这次的经验集成到 skill 里").

1. **Collect evidence** from the session and disk: code diff and commit messages, review comments
   (`gh api repos/<owner>/<repo>/pulls/<n>/comments`, `gh pr view <n> --json reviews`), benchmark logs, ISA dumps, a
   tutorial from `vllm-perf-optimize-report-writer` if one exists, and the user's own remarks.
2. **Draft candidates**. Keep a lesson only if it is
   - general: it would change how a *different* kernel is written or measured (not "kernel X uses tile 64");
   - actionable: a rule plus how to apply it (code snippet or command when it helps);
   - backed: a measured number with its conditions, an ISA fact, a review comment or a bug fix, tagged `[measured]` /
     `[inferred]`.
3. **Deduplicate**: grep the lesson files for the topic. If an entry already covers it, update that entry (new
   evidence, a sharper limit, a counter-example) instead of adding a new one. If new evidence contradicts an entry,
   rewrite or delete the entry and say so.
4. **Confirm with the user**: show a Chinese table (候选经验 / 类别 P·R·M / 新增·合并到 X·跳过 / 证据) and wait.
5. **Write** the approved entries in the existing format (`### <ID> <rule>`, When / Do / Limit / Evidence / Source,
   only the fields that apply), under the right section, with the next free ID from `lesson-log.md`; update the
   file's contents list. Add a new section or a new reference file only when a topic grows past ~5 entries (e.g.
   `mfma-lessons.md`), and link it from the Playbook table.
6. **Update `lesson-log.md`**: one row (date, kernel / work, sources, `+`/`~` IDs) and the next free IDs.
7. **Promote**: if a lesson should be checked on every kernel, add one checklist line or workflow step in this file.
   Keep this file under ~200 lines; detail stays in the references.
8. **Repo sync** (vllm-dev-skills `AGENTS.md`): lesson-only edits leave the skill's description unchanged, so the
   READMEs, workflow diagram and blog need no change. If the skill's purpose, triggers or usage change, follow the
   "Sync project docs when adding/updating skills" rule. Do not commit or push unless asked.

## Writing rules for lessons

- One rule per entry, stated in the title as an instruction.
- Numbers keep their conditions (GPU, rows, graph replay, baseline commit); estimates are marked as such.
- Name the source (PR, review author, commit, date); no secrets, no internal-only links beyond repo paths.
- Prefer short code that shows the trick over prose.
