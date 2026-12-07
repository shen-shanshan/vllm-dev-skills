# Post types

Each type lists a typical skeleton taken from real posts. Adapt it to the material: drop sections with nothing to say, merge thin ones, and rename headings so each states its point. Typical lengths are body word counts.

## 1. Feature / implementation deep dive

A new capability or a redesign in vLLM: how it works, the trade-offs, the numbers, how to use it. 1,500–3,500 words.

Examples: `2026-11-30-suffix-decoding-mrv2.md`, `2026-10-19-elastic-ep-near-zero-downtime.md`, `2026-11-11-encoder-disaggregation-epd.md`, `2026-10-14-adaptive-verification-online-estimator.md`.

```markdown
<Opening: what ships, in which version, headline result. Then: "This post explains …">

## TL;DR                              (optional, long posts)
## <The idea in one paragraph> / Background
## Why a new implementation / Problem     (what was wrong or missing, constraints, prior work)
## Architecture / How it works            (### per component or step; figure)
## <Design choice>: <trade-off>           (one ### per non-obvious decision and why)
## Performance / Benchmarks               (setup, chart, interpretation, where it does not help)
## Limitations                            (optional but valued)
## Try it / Usage                         (commands, options table, docs + PR links)
## What comes next                        (optional)
## Acknowledgements
## Appendix: Reproducing our results      (optional)
```

Must have: the motivation in terms of a concrete cost, the key design decisions with their reasons, a measured comparison against the previous behavior, verified usage commands.

## 2. Performance optimization case study

A model × hardware × workload made faster through a series of optimizations; the post teaches why each one worked. 2,000–5,000 words.

Examples: `2026-10-16-kimi-k3-mi355x.md`, `2026-11-18-flydsl-monokernels.md`, `2026-11-23-skip-the-dram-tier.md`, `2026-10-23-glm53-part2-pcp-dcp-hisparse.md`, `2026-10-23-deepseek-v41-flash-pd-wide-ep.md`.

```markdown
<Opening: headline end-to-end result with metric, operating point and comparison; then the map of the post.>

## <Workload and results>                 (benchmark description, headline chart with source and date)
## <Inside the model / where time goes>   (just enough architecture and profiling to locate the bottlenecks)
## 1. <Area>: <what the optimization does>   (repeat per optimization)
   - the waste or bottleneck, with a measurement or profile
   - the change (figure: before/after), PR link
   - its isolated gain, under stated conditions
## <Putting it together>                  (optional: cumulative gains, ablation table)
## What to optimize next / Limits
## Run it on vLLM                         (image or version, full serve command, client/benchmark command)
## Acknowledgements
## Appendix: how we tested / Benchmark notes / Sources
```

Must have: one clearly defined headline metric (for AgentX: throughput per GPU at a named P90 interactivity, or the headline pair engine throughput + p90 interactivity), the baseline and its source, per-optimization evidence, and a statement separating end-to-end numbers from isolated measurements. Competitor or other-hardware numbers come only from public sources (InferenceX dashboard, CI artifacts) with dates.

## 3. New-model Day-0 support

A model is supported in vLLM on release day: what is special about it, how to run it, what was built. 1,000–3,500 words.

Examples: `2026-10-29-mistral-large-4.md`, `2026-10-23-minimax-m31-flash.md`, `2026-12-04-qwen4-35b-a3b.md`, `2026-12-01-amazon-ergo.md`.

```markdown
<Opening: one paragraph on the model (size, active params, context, modality, key architectural features); one on what supporting it took in vLLM.>

## Highlights / TL;DR                    (bold-lead bullets: architecture, checkpoints, spec decoding, long context, hardware incl. AMD)
## Usage / Quick start                   (Docker image or version; one serve command per checkpoint/hardware, with --tensor-parallel-size, --speculative-config, parsers)
### Supported hardware configurations     (optional table)
## Model architecture                    (figure of the layer pattern; what is new vs known families)
## Implementation details / Optimizations (### per new kernel, fusion, parallelism or spec-decode work, with PR links)
## Performance                           (optional: throughput/latency or AgentX curve, accuracy parity for quantized checkpoints)
## AMD / <other hardware>                (optional, when there is distinct work)
## Acknowledgements
```

Must have: correct model IDs and commands that run on the named image or version, the architecture facts from the model config (link it), and accuracy evidence for any quantized checkpoint that is recommended.

## 4. Completing a draft

Not a separate post shape: identify which of the three types the draft is, map its sections onto that skeleton, and fill the gaps. Keep the author's facts, opinions and examples; rewrite headings and outline bullets into the blog's style; translate Chinese material into idiomatic English. Report sections that were added, merged, removed or reordered.

## Choosing between types

- The change is a reusable vLLM capability → deep dive, even if the motivating example is one model.
- The story is "this model on this hardware got N× faster" → case study, even if one feature dominates.
- The model is new and the post is published at or near its release → Day-0.
- When two fit, pick the one matching the headline sentence of the opening.
