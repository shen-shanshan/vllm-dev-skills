# Style profile: the official vLLM blog

Distilled from the posts in [vllm-project/vllm-project.github.io](https://github.com/vllm-project/vllm-project.github.io) `_posts/` (184 posts by December 2026), weighted towards the 2026 posts. It describes stable habits, not a template to fill in mechanically. When recent posts of the same type disagree with this file, follow the recent posts.

## Reference corpus

Read these when calibrating a post of the matching type (paths are under `_posts/`):

| Type | Posts |
|---|---|
| Feature deep dive | `2026-11-30-suffix-decoding-mrv2.md`, `2026-10-19-elastic-ep-near-zero-downtime.md`, `2026-11-11-encoder-disaggregation-epd.md`, `2026-10-14-adaptive-verification-online-estimator.md` |
| Performance case study | `2026-10-16-kimi-k3-mi355x.md`, `2026-11-18-flydsl-monokernels.md`, `2026-11-23-skip-the-dram-tier.md`, `2026-10-23-glm53-part2-pcp-dcp-hisparse.md`, `2026-10-23-deepseek-v41-flash-pd-wide-ep.md` |
| Day-0 model support | `2026-10-29-mistral-large-4.md`, `2026-10-23-minimax-m31-flash.md`, `2026-12-04-qwen4-35b-a3b.md`, `2026-12-01-amazon-ergo.md` |

## Voice

- Written by the engineers who did the work, for engineers who run or build on vLLM. First person plural: "we reorganized", "we measured", "In this post, we describe …".
- Results first, then mechanism. The reader learns the outcome in the first paragraph and the post spends the rest explaining why it holds.
- Plain, exact and calm. Short declarative sentences; one idea per sentence. No hype words ("revolutionary", "blazing", "game-changing"), no exclamation marks except in a rare celebratory heading of an announcement.
- Numbers carry the argument: "from 197 seconds to 0.82 seconds", "1.05–1.22× in offline throughput up to 64 concurrent requests". Ranges and multipliers are given with the condition they hold under.
- Honest about limits. Posts routinely say what a figure is not ("Schematic only: block widths are not measured durations"), when a feature does not help ("For open-ended chat at high concurrency, use adaptive verification or another speculator"), and what is still open ("What comes next").
- Explains the *why* in one or two sentences before the *how*: what was slow, what constraint the design had to respect, which alternative did not work and why.
- Credits others precisely: upstream papers, the project an idea came from, collaborating teams, prior blog posts.

## Title

- Sentence or title case, no trailing period, usually 5–14 words. A colon separates the subject from the claim or the angle.
- Common shapes:
  - `<Thing> in vLLM: <what it achieves>` — "Encoder Disaggregation in vLLM: Scaling Multimodal Serving with EPD".
  - `<Claim with number>` — "DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0".
  - `<Verb phrase>` — "Achieving near-zero-downtime scaling in Elastic Expert Parallelism", "Migrating vLLM to the LibTorch Stable ABI".
  - Short hook + subtitle — "Skip the DRAM Tier: MoRI UMBP Runs the Agentic KV Cache on NVMe", "Keeping Agents Fast: High-Interactivity Decode with FlyDSL MonoKernels in vLLM".
  - Day-0: "Day 0 support for <Model> on vLLM", "<Model> on vLLM: Day-0 Support", "vLLM Delivers Day-0 Support for <Model>".
- Name the hardware in the title when the post is hardware-specific ("on AMD Instinct MI355X", "on 16 H200s").

## Front matter

```yaml
---
layout: post
title: "Suffix Decoding on the GPU: Draft-Model-Free Speculation in vLLM's Model Runner V2"
author: "Nishant Revur"
summary: "vLLM v0.34.0 runs suffix decoding on the GPU in Model Runner V2: a hash-indexed corpus of past responses, frequency voting, no host sync and adaptive verification. Architecture, trade-offs, benchmarks and usage."
image: /assets/figures/2026-11-30-suffix-decoding-mrv2/throughput-speedup.png
tags:
  - speculative-decoding
  - performance
---
```

- `author`: people with affiliation in parentheses ("Itay Alroy (NVIDIA)"), or teams ("AMD and Embedded LLM", "Inferact and the vLLM Team"). Always supplied by the user.
- `summary`: one or two sentences, ≤ 240 characters, specific — it names the mechanism and the headline number. Used for SEO and the blog index.
- `image`: the figure that best works as a social preview (usually the headline chart). Add `social_image` only when a dedicated social card exists.
- `tags`: 2–6 lowercase kebab-case tags. Reuse existing ones; the most common are `performance`, `speculative-decoding`, `hardware`, `ecosystem`, `multimodal`, `disaggregation`, `model-support`, `moe`, `reinforcement-learning`, `quantization`, `large-scale-serving`, `kv-cache`, `kernels`, `day-0-support`, `amd`, `rocm`, `expert-parallelism`, `agentic`. Check `grep -h -A8 '^tags:' _posts/2026-*.md` before inventing a new tag.
- `math: true` only when the post contains LaTeX.

## Opening

The opening has no heading (an `## Introduction` heading is acceptable but uncommon) and is two to four paragraphs:

1. **Paragraph 1 — the result.** What shipped or what was optimized, on which model/hardware/version, and the headline number with its condition. Bold the key numbers sparingly. Example: "On AgentX, an eight-GPU AMD Instinct MI355X system serving Kimi K3 with vLLM delivers **24.4% more total tokens per second per GPU** than NVIDIA HGX B300 at 50 tokens/s/user P90 interactivity."
   - Alternative for problem-driven posts: paragraph 1 states the problem with a concrete cost ("Restarting vLLM … stopped serving for **197 seconds**"), paragraph 2 the prior state, paragraph 3 the new result.
2. **Paragraph 2 — the map.** One sentence on what the post covers: "This post explains how it works, the trade-offs we made, how it performs, and how to use it." Posts with several independent changes follow it with a bold-lead bullet list, one bullet per change.
3. Optionally: where it ships ("included in vLLM v0.32.0", "available on main through [#62802](...)"), and the tracker issue.

A `## TL;DR` section of 3–5 bullets is an alternative opening for long posts (used by about a third of posts).

## Body structure

- `##` for sections, `###` for subsections; rarely deeper. Headings are short sentence-case phrases, often a verb phrase that states the point of the section: "Expand EP communication in place", "Preserve CUDA graphs on existing workers", "PCP: split the tokens, not the heads". Numbered headings ("1. Cache: keep conversation state available for reuse") are used for a list of optimizations.
- A section starts with its point in one sentence, then the mechanism, then the evidence.
- Lists of design goals or changes use **bold lead-ins**: "- **No host sync** on the propose path, so async scheduling keeps working."
- Numbered steps for sequential mechanisms: "**1. The request's own history.** A Triton kernel finds …".
- Code identifiers, flags, config keys, env vars and file paths in backticks, exactly as in the source.
- Link PRs inline by number: "introduced in [asynchronous preparation](https://github.com/vllm-project/vllm/pull/47288)" or "through [#62802](https://github.com/vllm-project/vllm/pull/62802)". Link papers on first mention.
- Tables for option lists (`Key | Default | What it does`), configuration matrices, and result tables. Keep tables narrow; put long explanations in prose.
- Footnotes for side derivations (arithmetic intensity, memory sizing), collected under `## Notes` at the end.

## Results

- Lead with the chart, then interpret it in prose: what the reader should notice, and why.
- State the setup once, completely: hardware and count, model and precision, parallelism (TP/DP/EP/DCP), workload or dataset, concurrency, vLLM version or commit, date. Long setups go into a "Benchmark notes" or "Appendix: Reproducing our results" section.
- Compare against a named baseline (previous vLLM version, feature off, another engine or GPU with a public source). Give both the absolute values and the relative change.
- InferenceX / AgentX results link the public dashboard with the snapshot date, and name the metric precisely ("total tokens/s/GPU at 50 tokens/s/user P90 interactivity").
- Separate end-to-end results from per-optimization measurements, and say so ("The measurements beside each optimization come from separate tests …").

## Usage and closing

- A `## Try it` / `## Usage` / `## Getting started` section with copy-pasteable commands: `pip install` or the Docker image tag, then `vllm serve <model> \` with one flag per line, followed by an options table or short notes on when to enable what. Link the docs page and the implementing PR.
- `## What comes next` / `## Next steps` (optional): concrete follow-up work, each with a link when one exists. No vague "stay tuned".
- An invitation to try or contribute is one or two sentences at most.
- `## Acknowledgements` (or `Acknowledgments`): who did the work and who helped, with affiliations; a plain paragraph or a bullet list. Only names the user provides.
- Optional trailing `## Appendix: …` (reproduction steps, full configs), `## Sources` (numbered list of data sources) and `## Notes` (footnotes).
- Vendor-authored performance posts (AMD, Intel, …) end with a `## Disclaimer` / `## Disclaimers` section stating the test conditions (who tested, when, on which hardware and software, where the numbers come from). For AMD-authored posts, always add it, following [amd-disclaimer.md](amd-disclaimer.md) (the standard form by default, the full legal form when the post links third-party content). This is a performance disclaimer, not an AI-generated disclaimer, which is never added.
- There is no generic "Conclusion" that repeats the post, and never an AI-generated disclaimer.

## Language details

- American spelling ("optimize", "behavior"), serial comma optional but consistent within a post.
- Numbers: thousands separators (`7,567`), `×` or `x` for multipliers (pick one per post), en dash for ranges (`1.05–1.22×`), SI units with a space (`8 TB/s`, `288 GB`), `tokens/s/user`, `tokens/s/GPU`.
- Expand an acronym on first use unless it is common in vLLM posts (GPU, KV cache, MoE, TP, EP): "decode context parallelism (DCP)".
- Product and project names as their owners write them: vLLM, AMD Instinct MI355X (AMD-authored posts write `AMD Instinct™ MI355X` on first mention), NVIDIA GB300 NVL72, ROCm, AITER, MoRI, DeepSeek-V4.1-Flash, InferenceX, AgentX.
- Avoid: "In this blog, we will dive deep into", "It is worth noting that", "In conclusion", "seamlessly", "cutting-edge", "unlock", rhetorical questions as section openers, and emoji.
