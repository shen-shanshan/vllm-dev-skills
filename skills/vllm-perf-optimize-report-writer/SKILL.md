---
name: vllm-perf-optimize-report-writer
description: >
  Write a Chinese Markdown teaching tutorial that explains the vLLM performance optimizations
  the user just completed with the agent in the current session (one or a series of them).
  For each optimization it explains the Motivation (what problem it solves), how it was
  implemented (with before/after diagrams and key code), and the measured gain over the
  baseline, plus the needed background (vLLM features, model structure, GPU hardware), with
  Mermaid diagrams, tables and SVG charts, built from the conversation plus diffs, benchmark
  logs and traces on disk. Saved to this skill's outputs/ by default (a sub-directory when
  there are images/scripts) or to a user-specified directory. Use when the user asks to
  summarize / write up / teach back the perf optimizations done in this session, e.g.
  "关于本次会话中 A/B/C/D 四处针对 DSv4.1-flash DSpark 的性能优化，请你为我总结一份中文 markdown 教程",
  "把这次做的性能优化写成教程", "write up this session's perf optimizations as a tutorial".
---

# vLLM Perf Optimization Report Writer

Turn the performance work done in this session into a Chinese tutorial that teaches the user
the principles behind every optimization. The reader did the work together with an agent;
the goal is that after reading they truly understand **why** each change was needed, **how**
it works, and **how much** it helped.

## Workflow

### Step 1: Parse the request

Extract from the user's prompt:
- **Scope**: which optimizations (e.g. "A/B/C/D"), or "all optimizations in this session".
  If the labels are ambiguous, map them to concrete changes from the conversation and list
  the mapping at the start of the tutorial; ask only if the mapping is genuinely unclear.
- **Subject**: model / feature / hardware / workload (e.g. DSv4.1-Flash DSpark on MI355X, AgentX c256).
- **Output location**: default `outputs/` of this skill; otherwise the user's directory
  (e.g. "放到 vllm-work-files/docs 下一个单独的目录中" → always create a sub-directory there).
- **Extra requirements**: emphasis, depth, sections to add or skip.

### Step 2: Collect the facts

The conversation may be long or partly summarized; do not write from memory alone.
For each optimization, gather and re-verify from disk:

1. **Problem / evidence**: the profile or trace findings, kernel timings, symptoms that motivated it.
2. **Implementation**: branch and commits (`git log`, `git show`, `git diff <base>..<head>`),
   touched files and functions, flags / env vars, related PRs and task docs (e.g. PR
   descriptions under `vllm-work-files/` or `vllm-dev-skills/docs/tasks/`).
3. **Results**: baseline vs optimized numbers from benchmark output, result JSON / logs,
   with the exact config. Record the source path of every number.
4. **Dead ends**: approaches tried and dropped, and why.

Keep a short fact sheet (optimization → evidence → change → numbers → source) before writing.
If a needed number or detail cannot be found anywhere, note it as missing rather than guessing.

### Step 3: Research the background

Decide which background topics the reader needs (vLLM features, model layers, quantization
formats, GPU architecture, communication, performance methodology) and verify details against
the actual code (`~/vllm/vllm`, kernels repos) and official docs. Reuse existing tutorials in
`vllm-dev-skills/skills/vllm-feature-tutorial/outputs/` and `.../vllm-model-tutorial/outputs/`
by linking them.

### Step 4: Write the tutorial

Read [references/tutorial-template.md](references/tutorial-template.md) for the document
skeleton, the per-optimization section template, the background-knowledge checklist,
teaching techniques and the performance-data rules. Key requirements:

- Simplified Chinese; keep technical terms, code identifiers and metric names in English.
- Easy to follow: problem first, then principle, then code; one concrete running example;
  back-of-envelope math; short analogies followed by precise statements.
- Rich figures: an overview figure, and at least one figure per optimization (before/after
  structure, kernel/stream timeline, or performance chart).
- For **every** optimization: Motivation → 实现 → 收益（对比基线）.
- Only measured numbers are presented as results; estimates are labeled `（估算）`.

For performance charts, write a JSON spec and render an SVG (no third-party dependencies):

```bash
python3 <skill-dir>/scripts/plot_perf.py <spec.json> <out_dir>/images/<name>.svg
```

The spec format is documented at the top of `scripts/plot_perf.py` (first series = baseline;
bars are annotated with % change vs baseline). Embed with `![说明](images/<name>.svg)`. If
`rsvg-convert` is available, render the SVG to PNG once and view it to check the layout.

### Step 5: Save the output

Name: `<subject>_perf_optimization_<YYYYMMDD>` in snake_case (e.g. `dsv41_flash_dspark_perf_optimization_20261203`).

| Case | Layout |
|------|--------|
| Only the Markdown file | `<out_dir>/<name>.md` |
| Plus images / scripts / data | `<out_dir>/<name>/README.md` + `images/`, `scripts/`, `data/` inside that directory |
| User asked for "a separate directory" | Always the directory layout |

`<out_dir>` defaults to `outputs/` next to this SKILL.md. Use relative links inside the
directory so it stays portable. Keep chart JSON specs in `data/` so charts can be regenerated.

### Step 6: Verify and report

Before finishing, check:
- [ ] Every optimization in scope has Motivation / 实现 / 收益 sub-sections
- [ ] Every result number has a baseline next to it and a traceable source; none is invented
- [ ] Background chapter covers each concept the later chapters rely on
- [ ] Overview figure + at least one figure per optimization; all image links resolve
- [ ] Mermaid labels with brackets or special characters are quoted
- [ ] Header has 代码版本 and `最后更新: YYYY-MM-DD`

Reply to the user in Chinese with the output path, the optimization list covered, and any
facts that were missing (e.g. an optimization never benchmarked in isolation).

## Resources

- [references/tutorial-template.md](references/tutorial-template.md) — document skeleton, section templates, background checklist, teaching and data rules
- `scripts/plot_perf.py` — baseline-vs-optimized grouped bar chart → SVG
