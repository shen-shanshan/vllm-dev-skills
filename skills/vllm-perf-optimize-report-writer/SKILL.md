---
name: vllm-perf-optimize-report-writer
description: >
  Write an easy-to-follow, illustrated Chinese Markdown teaching tutorial that explains the vLLM
  performance optimizations the user just completed with the agent in the current session (one
  or a series of them), with the necessary background built up from first principles. For each
  optimization it explains the Motivation (what problem it solves), how it was implemented (with
  before/after diagrams and key code), and the measured gain over the baseline, plus the needed
  background (vLLM features, model structure, GPU hardware). Figures carry the explanation:
  each principle is drawn as an SVG figure with its labels, numbers and conclusions written inside
  the figure, plus Mermaid diagrams, tables and measured charts, built from the conversation
  plus diffs, benchmark logs and traces on disk. Saved to this skill's outputs/ by default (a sub-directory when there are images/scripts) or to a
  user-specified directory. Use when the user asks to summarize / write up / teach back the perf
  optimizations done in this session, e.g.
  "关于本次会话中 A/B/C/D 四处针对 DSv4.1-flash DSpark 的性能优化，请你为我总结一份中文 markdown 教程",
  "把这次做的性能优化写成教程", "write up this session's perf optimizations as a tutorial".
---

# vLLM Perf Optimization Report Writer

Turn the performance work done in this session into a Chinese tutorial that teaches the user
the principles behind every optimization. The reader did the work together with an agent;
the goal is that after reading they truly understand **why** each change was needed, **how**
it works, and **how much** it helped.

## Three hard requirements: 通俗易懂、补充必要的背景知识、图文并茂

Every tutorial must meet all three. Write for a reader who knows Python and basic deep learning
but not this kernel, this model layer or this GPU detail (assume a beginner who knows neither
AMD GPUs nor kernel development); a list of changes with numbers is not enough. The user's own
wording: 写一份中文的、通俗易懂的、图文并茂的（尽量把文字放到图中，用图来说明优化的原理）markdown 文档。

1. **通俗易懂 (easy to follow)**
   - Open with a 阅读指南: what is covered, the one-sentence takeaway, which background sections
     can be skipped, and the running example.
   - Thread **one concrete example** through the whole tutorial (e.g. "第 3 行的 token 选中专家 17，
     它有 3 个副本"), with values computed by a script, not invented.
   - Every concept and every optimization: plain-language question first, then a short everyday
     analogy (网购快递、考前抄公式、开分店…), then the precise statement, then the code.
   - Walk through key code with the running example (`lane 0: out_id = 17 → 读 rc → …`) and explain
     each non-obvious line; define every term at first use and collect them in a 术语表 with plain
     explanations.
   - Short paragraphs, numbered steps, tables; no unexplained jargon or acronyms.
2. **补充必要的背景知识 (necessary background)**
   - Build a ladder from what the reader knows to what the optimization needs: model concept →
     system / parallelism → vLLM feature → GPU execution model → the specific mechanism
     (e.g. MoE → EP → EPLB → placement → CU / wave / lane → memory latency → atomics).
   - Every rung the later chapters rely on gets its own sub-section with a figure or a numeric
     example and ends with "这和本次优化的关系"; skip rungs nothing depends on.
   - Readers who know a rung can skip it: say so in the 阅读指南.
3. **图文并茂，用图讲原理 (illustrated; the figures do the explaining)**
   - **Put the text into the figures.** Each principle figure must be readable on its own: its
     title states the takeaway (e.g. "XOR swizzle：把“同一列”斜着摆开"), and the labels, the
     running example's numbers, short explanation lines and the verdict (✓ / ×, "1 拍 vs 8 拍",
     "161 KB > 160 KB 放不下") are written inside the figure. Prefer side-by-side before/after
     panels (red = problem, green = fix) and a note box at the bottom for the "why".
   - The prose around a figure is short: 1-3 sentences that pose the question and lead into the
     figure, then a pointer to the code. Do not repeat in prose what the figure already says.
   - Add a "技巧/优化地图" figure near the top that places every optimization (numbered badges) on
     the data flow or timeline, and reuse the same numbering in every later figure title.
   - One overview figure at the top, **one figure per background sub-section**, and at least one
     before/after figure per optimization, plus measured charts (`scripts/plot_perf.py`).
   - Prefer drawn SVG figures (`scripts/svg_kit.py`, kept in the tutorial's `scripts/` so they can be
     regenerated) for layouts, lane / register grids, timelines and queues; use Mermaid for flows.
   - A figure explains one idea, has a title, labels in Chinese, and says `（示意）` when lengths or
     heights are not measured.
   - Since figures hold most of the text, lay them out carefully: `svg_kit.Svg.save()` estimates
     text width (CJK ≈ 1 em, ASCII ≈ 0.6 em) and prints a `WARN` for every label wider or taller
     than its box and every text leaving the canvas; fix all of them before previewing.
   - **Look at every figure** before finishing: render all SVGs to PNG with
     `scripts/preview_svg.sh <dir>/images`, Read each PNG, and fix overflow, overlap, clipped text and
     missing glyphs (e.g. superscript `ᵀ` → write `W^T`; `✗` is missing from the CJK subset fonts →
     write `×`).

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
formats, GPU architecture, communication, performance methodology), order them as the ladder of
hard requirement 2, and verify details against
the actual code (`~/vllm/vllm`, kernels repos) and official docs. Reuse existing tutorials in
`vllm-dev-skills/skills/vllm-feature-tutorial/outputs/` and `.../vllm-model-tutorial/outputs/`
by linking them.

### Step 4: Write the tutorial

Read [references/tutorial-template.md](references/tutorial-template.md) for the document
skeleton, the per-optimization section template, the background-knowledge checklist,
teaching techniques and the performance-data rules. Key requirements:

- Simplified Chinese; keep technical terms, code identifiers and metric names in English.
- The three hard requirements above: easy to follow (阅读指南, running example, analogy →
  precise statement → code, 术语表), background ladder, figures for the overview, every
  background sub-section and every optimization.
- Back-of-envelope math where it explains a result.
- For **every** optimization: Motivation → 实现 → 收益（对比基线）.
- Only measured numbers are presented as results; estimates are labeled `（估算）`, inferences
  `（推断）`; if optimizations were measured only together, say so instead of splitting the gain.

For performance charts, write a JSON spec and render an SVG (no third-party dependencies):

```bash
python3 <skill-dir>/scripts/plot_perf.py <spec.json> <out_dir>/images/<name>.svg
```

The spec format is documented at the top of `scripts/plot_perf.py` (first series = baseline;
bars are annotated with % change vs baseline); keep chart titles short (they are not wrapped).
Embed with `![说明](images/<name>.svg)`.

For explanatory figures, write a figure script in the tutorial's `scripts/` that imports
`<skill-dir>/scripts/svg_kit.py` (usage at the top of that file) and writes `images/fig_*.svg`.
Then render everything with `bash <skill-dir>/scripts/preview_svg.sh <out_dir>/images` and Read
each PNG (it handles a missing `rsvg-convert` and missing CJK fonts; see its header).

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
- [ ] 通俗易懂: 阅读指南 at the top; one running example used in background, code walk-throughs
      and results; each concept has an analogy and a precise statement; 术语表 with plain
      explanations; 思考题 with answers
- [ ] 背景知识: the background ladder covers each concept the later chapters rely on, one
      sub-section each, ending with "这和本次优化的关系"
- [ ] 图文并茂: overview figure + optimization map, one figure per background sub-section, at least
      one figure per optimization, measured charts; each principle figure explains itself (title =
      takeaway, labels / numbers / verdict inside the figure) and the prose around it is 1-3
      sentences; every SVG rendered to PNG and looked at; all image links resolve
- [ ] Mermaid labels with brackets or special characters are quoted
- [ ] Header has 代码版本 and `最后更新: YYYY-MM-DD`

Reply to the user in Chinese with the output path, the optimization list covered, and any
facts that were missing (e.g. an optimization never benchmarked in isolation).

## Resources

- [references/tutorial-template.md](references/tutorial-template.md) — document skeleton, section templates, background checklist, teaching and data rules
- `scripts/plot_perf.py` — baseline-vs-optimized grouped bar chart → SVG
- `scripts/svg_kit.py` — boxes / text / arrows helper for explanatory SVG figures
- `scripts/preview_svg.sh` — render a tutorial's SVGs to PNG (with CJK font) to check them
- Example meeting all three requirements: `outputs/amd_kernels_router_eplb_tail_perf_optimization_20261221/`
- Example of text-in-figure style (21 self-explaining figures, short prose):
  `~/vllm/vllm-work-files/docs/woa_mxfp8_out_flydsl_kernel_tutorial/woa_mxfp8_out_optimization_tricks_illustrated.md`
