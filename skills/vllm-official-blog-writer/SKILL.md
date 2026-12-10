---
name: vllm-official-blog-writer
description: Write or complete English posts in the style of the official vLLM blog (https://vllm.ai/blog, repo vllm-project/vllm-project.github.io) as a Jekyll post ready to submit to that repo. Covers feature / implementation deep dives, performance optimization case studies, new-model Day-0 support posts, and completing a user outline or draft (any language). Researches current vllm-project/vllm code, PRs and measured data; writes in the blog's voice (results-first opening, "we", exact numbers with conditions and PR links, Try it / Usage, Acknowledgements); draws figures in the blog's flat diagram style plus matplotlib charts; saves `YYYY-MM-DD-<slug>.md` with front matter and `assets/figures/YYYY-MM-DD-<slug>/` under this skill's outputs. Never adds an AI-generated disclaimer. Use when the user asks for a vLLM official blog post, e.g. "帮我写一篇 vLLM 官方博客", "write a vllm.ai blog post about ...", "把这个草稿补全成 vLLM 官方 blog", "Day-0 support blog for <model> on vLLM".
---

# vLLM Official Blog Writer

Write posts that read like they belong on https://vllm.ai/blog: technically exact, results first, written by the engineers who did the work. The post is always in English, whatever language the request or draft is in.

## Required references

Before writing:

1. Read [references/style-profile.md](references/style-profile.md) for voice, structure, front matter and formatting.
2. Read [references/post-types.md](references/post-types.md) and pick the post type.
3. For AMD-authored posts with performance numbers, read [references/amd-disclaimer.md](references/amd-disclaimer.md) and end the post with that `## Disclaimer` section.
4. Read [references/figure-guide.md](references/figure-guide.md) and open [assets/diagram-template.svg](assets/diagram-template.svg) when the post needs any figure; use [scripts/blog_plot.py](scripts/blog_plot.py) for charts.
5. Refresh the style sample: read 2–3 recent posts of the same type from the blog source (the blog evolves; recent posts win over this profile when they disagree):

   ```bash
   B=/tmp/vllm-blog-src; [ -d $B/repo ] || git clone -q --depth 1 https://github.com/vllm-project/vllm-project.github.io.git $B/repo
   git -C $B/repo pull -q; ls $B/repo/_posts | tail -40
   ```

6. Treat the user's draft, outline, references and explicit requirements as higher priority than the defaults in these files.

## Hard rules

- **English only**: title, summary, body, figure text, captions, alt text and tables. Translate any Chinese draft or notes; keep proper nouns and identifiers as they are.
- **No AI-generated disclaimer** anywhere: no "This post was drafted with …", no generator credit, no AI note in the acknowledgements or footer.
- **Measured data only**: every number comes from the user's results, a CI run, a linked source, or a public dashboard, with hardware, model, precision, parallelism, workload and vLLM version/commit stated next to it or in a benchmark note. Never invent or extrapolate benchmark numbers, acceptance rates, PR numbers, names or quotes. Offline simulations or estimates are labelled as such, or left out.
- **Author and acknowledgements come from the user**: ask for the `author` value (a person list or a team such as `"AMD and Embedded LLM"`) and the names to thank. If they are not given, write `author: "TODO: author"` and a `TODO` line under Acknowledgements, and remind the user in the final reply. Never make up names.

## Select the workflow

- **New post**: the user gives a topic (feature, optimization, model) and materials, but no draft. Follow "Create a new post".
- **Complete a draft**: the user gives an outline, template, or partial Markdown post (in any language). Follow "Complete an existing draft".
- If the request mixes both, treat it as a draft and keep its facts, opinions and examples.

## Research rules

1. Inspect the latest `main` of `vllm-project/vllm` unless the user names a release, commit or PR. Record the commit SHA. Posts state the version a feature ships in (`vLLM v0.34.0`, "available on main through #62802") — check it with `git tag --contains <commit>` or the release notes.
2. Read the actual implementation: entry points, config/CLI names, kernels, call path. Flag names, config keys and defaults in the post must match the source exactly (check `vllm/engine/arg_utils.py`, `vllm/config/`).
3. Collect the PRs, issues, RFCs and docs pages the post links to; prefer linking a PR or docs page over describing it vaguely.
4. Collect the measured data and its conditions (hardware, model, precision, TP/DP/EP, concurrency, workload, dataset, version, date). For InferenceX/AgentX results, keep the dashboard link and snapshot date.
5. If sources disagree, the code wins; explain the version difference.
6. Keep a source list while researching; every non-obvious claim must be traceable.

## Create a new post

1. Ask only genuinely blocking questions, batched once: author, acknowledgements, which results to feature, and anything ambiguous about scope. Proceed with defaults for the rest.
2. Decide the post type and the single main message — usually "what we changed and how much it helps", stated in one sentence with the headline number.
3. Write the title and summary (see style profile), then an outline following the post type, adapted to the material.
4. Research and collect only the code, data and figures needed for the main message.
5. Draft in English following the style profile.
6. Add figures only where they reduce explanation cost; render and inspect every one.
7. Add usage / reproduction commands that you verified against the current CLI.
8. Run `scripts/check_post.py` and the quality checklist, fix everything, then report.

### New post output

```text
outputs/<slug>/
├── YYYY-MM-DD-<slug>.md          # the working copy: front matter + body; figure links are relative (assets/figures/...)
├── assets/figures/YYYY-MM-DD-<slug>/
│   ├── <figure>.svg              # diagrams
│   └── <chart>.png               # charts (and the social image)
├── src/                          # not submitted: chart scripts, raw data (CSV/JSON), notes on sources
│   ├── <chart>.py
│   └── <chart>.csv
└── submit/                       # generated by `check_post.py --submit`: the Jekyll copy, absolute figure links
    ├── _posts/YYYY-MM-DD-<slug>.md
    └── assets/figures/YYYY-MM-DD-<slug>/
```

- Resolve `outputs/` relative to this `SKILL.md`.
- `YYYY-MM-DD` is the planned publish date (default: today); `<slug>` is short lowercase kebab-case, e.g. `2026-12-10-dsv41-flash-mi355x-agentx`. The post file and the figure directory use the same `YYYY-MM-DD-<slug>` stem.
- To submit, run `python3 scripts/check_post.py outputs/<slug>/YYYY-MM-DD-<slug>.md --submit` and copy the contents of `outputs/<slug>/submit/` into the root of the blog repo. Mention this in the final reply; do not open the PR unless asked.
- If the user wants a Word copy, export it from the working copy with pandoc, rendering SVG figures to PNG first (Word shows SVG unreliably) and turning off implicit figures so the alt text is not printed as a second caption.

## Complete an existing draft

1. Read the whole draft and all supplied references first.
2. Identify finished prose (keep its facts, opinions and examples), placeholders and outline bullets to expand, claims needing verification, and the draft's figure and heading conventions.
3. Headings and outline bullets are references, not text to copy: reword them into the blog's heading style, and add, merge, remove or reorder sections when that makes the post clearer, unless the user asks to keep the structure. Report structural changes in the final reply.
4. A Chinese draft is translated and rewritten into idiomatic blog English, not translated sentence by sentence.
5. Research only what is needed to fill gaps and verify claims.
6. Replace every placeholder with finished prose; leave no TODO except the author/acknowledgement placeholders above.
7. If the draft is already a Jekyll post (in the blog repo or elsewhere), edit it in place and put new figures in its existing figure directory. Otherwise produce the "New post output" layout under `outputs/`.
8. Remove any AI-generated disclaimer the draft contains.

## Formatting rules

- Jekyll front matter exactly as in the style profile: `layout: post`, `title`, `author`, `summary` (≤ 240 characters), `image` (and `social_image` when it is a dedicated social card), `tags`. Add `math: true` only when the post uses `$...$`.
- Figure links in the working copy are relative to the post file: `assets/figures/YYYY-MM-DD-<slug>/<name>.svg`, so the post renders with its figures in any Markdown viewer (editor preview, GitHub). `check_post.py --submit` turns them into the site paths Jekyll needs (`/assets/figures/...`). The front matter `image` is always a site path. A post already inside the blog repo uses site paths directly.
- Links to other vLLM blog posts use `/blog/YYYY-MM-DD-<slug>` or `https://vllm.ai/blog/...`.
- Plain Markdown first: `![alt](assets/figures/...)` followed by an italic caption line `*Figure N: ...*`, or a `<figure>` block when the caption needs links. No per-post `<style>` blocks or embedded scripts unless the user asks for them.
- GitHub admonitions (`> [!NOTE]`, `> [!TIP]`, `> [!IMPORTANT]`) are supported; use at most one or two per post.
- Do not hard-wrap prose; one paragraph per line.
- Keep it lean: aim for the low end of the post type's length range. Say each fact once (not in the opening, a section and the summary), prefer one table over several bullet lists, cut background the reader can get from a link, and fold thin sections into their neighbors. Combining several drafts must not add up their lengths.
- Footnotes (`[^name]`) are fine for derivations and side calculations, under a final `## Notes` section.

## Quality checklist

Before finishing, run `python3 scripts/check_post.py outputs/<slug>/YYYY-MM-DD-<slug>.md` (it checks front matter, summary length, figure links and files, leftover TODOs, CJK characters and AI disclaimers; `--submit` also writes the Jekyll copy), then verify:

- [ ] The post is entirely in English and contains no AI-generated disclaimer.
- [ ] The first paragraph states what changed and the headline result with its conditions; the second says what the post covers.
- [ ] The structure fits the post type; headings are short sentence-case phrases.
- [ ] Every number has its conditions and source; nothing is estimated without saying so; nothing is invented.
- [ ] Flag names, config keys, defaults, file paths, class names and version numbers match the source at the recorded commit.
- [ ] Usage commands run on the stated version (at least `vllm serve --help` shows every flag used).
- [ ] PRs, issues, docs and papers are linked inline where they are mentioned.
- [ ] Every figure is necessary, in the blog's figure style, rendered and inspected, has alt text and a numbered caption, and lives in `assets/figures/YYYY-MM-DD-<slug>/`.
- [ ] `image` points to an existing figure that works as the social preview.
- [ ] AMD-authored posts with performance numbers end with the `## Disclaimer` section from `references/amd-disclaimer.md`, filled from the recorded setup.
- [ ] `author` and acknowledgements come from the user, or are clearly marked TODO and mentioned in the reply.
- [ ] The body is near the low end of the post type's length range, and no fact is repeated across sections.
- [ ] No hard-wrapped prose, no leftover placeholders, no marketing superlatives without numbers.
