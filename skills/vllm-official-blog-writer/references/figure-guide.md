# Figure guide

Official vLLM blog figures fall into two families: flat explanatory diagrams (hand-written SVG) and data charts (matplotlib PNG). Both are clean, light, and labelled in plain English. Reference figures: `assets/figures/2026-10-16-kimi-k3-mi355x/*.svg`, `assets/figures/2026-11-18-flydsl-monokernels/*.svg` (diagrams) and `assets/figures/2026-11-suffix-decoding/throughput-speedup.png` (chart) in the blog repo.

## When to add a figure

- The headline result → one chart, near the top. It usually doubles as the `image` (social preview).
- An architecture, data flow or schedule that takes more than a paragraph to describe → one diagram.
- A before/after change → one diagram with two side-by-side panels.
- A comparison over a sweep (concurrency, context length, batch size, interactivity) → a line chart; a few discrete configurations → a bar chart or a table.
- Two-dimensional comparisons with few numbers → a Markdown table, not a figure.

A typical post has 2–6 figures. Each answers one question, stated in its title.

## Diagrams (SVG)

Start from [assets/diagram-template.svg](../assets/diagram-template.svg): copy its `<defs>`, `<style>` and building blocks.

- **Canvas**: white, width 900–1200 px, height as needed. `role="img"` with `<title>` and a `<desc>` that describes the figure in full sentences (accessibility; mirrors the alt text).
- **Title block**: the figure's claim as a title at top left (29 px bold, `#16324b`), e.g. "Divide the projection, keep the same all-reduce", and an optional one-line subtitle (19 px, `#52677a`) with the fixed context or "Schematic, not measured timing".
- **Font**: `'Segoe UI', Arial, Helvetica, 'DejaVu Sans', sans-serif`; code in `Consolas, 'DejaVu Sans Mono', monospace` colored `#7a4b12`. Sizes: panel title 23 px bold, node title 19 px bold, body 17 px, notes 15 px.
- **Panels**: rounded containers (`rx=10`, fill `#fbfcfd`, stroke `#ccd8e0`) with a bold title at top left, e.g. "Before · repeat the full projection" / "After · compute each coordinate once". Use `·` to join a label and its qualifier.
- **Nodes**: rounded (`rx=8`) white boxes with a 1.5 px stroke; a bold title line and an optional muted second line.
- **Color carries identity, not decoration**:
  - vLLM blue `#30a2ff` (fill `#e8f4ff`) and yellow `#fdb515` (fill `#fff3ce`) distinguish two parallel actors (GPU A / GPU B, prefill / decode, rank 0 / rank 1) or highlight "new" vs "existing".
  - Neutral nodes: stroke `#bdcbd6`; emphasized neutral (collective, shared stage): fill `#f2f5f8`, stroke `#16324b`.
  - Key result node: fill `#e8f4ff`, stroke `#30a2ff`.
  - Removed or skipped work: dashed stroke `#bdcbd6`, fill `#f7f9fb`.
  - Vendor comparison charts may use the vendors' colors (AMD black, NVIDIA green `#76b900`) as the Kimi K3 post does.
- **Data chips**: small rounded squares (36×30) with bold numbers or token labels, colored like the actor that owns them. Use concrete toy values (e.g. `[10, 20, 30, 40]`) so the reader can check the arithmetic.
- **Edges**: 1.4 px `#52677a` orthogonal paths with the open-chevron arrow marker; color an edge blue/yellow only when it belongs to that actor. Label edges with a short phrase in 15 px muted text.
- **Layout**: align to an 8 or 10 px grid; equal widths for sibling nodes; 24 px outer margin; left-to-right or top-to-bottom flow, never both in one figure. A shared result band across the bottom works well for "both paths give the same output".
- No shadows, gradients, icons, emoji, 3D or hand-drawn effects.

Estimate text width at ~0.55 × font size per character (≈ 9.5 px per character at 17 px) and keep nodes at least 24 px wider than their text.

## Charts (PNG)

Use [scripts/blog_plot.py](../scripts/blog_plot.py) (`import blog_plot as bp`), which reproduces the blog's chart style: white background, horizontal light grid only, no top/left/right spines, muted axis labels, left-aligned subplot titles, thick lines with white-edged markers, legend centered below the plot, value labels at the end of each series, and a dashed reference line for the baseline.

- Series order and colors: the subject of the post first (blue `#1685d6`), the baseline second (orange `#e8673a`), then green, yellow, gray.
- Axis labels name the metric and unit exactly: "Output throughput (tokens/s)", "P90 interactivity (tokens/s/user)", "Total tokens/s/GPU", "TTFT (s)".
- Subplot titles give the model and hardware: "Qwen2.5-7B · 1× H100", "Kimi K3 · 8× MI355X".
- Concurrency and batch axes are log2 with explicit ticks.
- Show relative change as end labels ("1.18×", "+24%") rather than a second axis.
- Throughput–interactivity Pareto curves (AgentX / InferenceX) put interactivity on x and throughput per GPU on y, mark the operating point being discussed, and cite the dashboard with its snapshot date in the caption.
- Save at dpi 200 (about 2000 px wide). Keep the script and the raw data in `outputs/<slug>/src/` so the chart can be regenerated.

## Markdown

```markdown
![Output throughput vs. concurrency for the new and previous suffix decoding on Qwen2.5-7B and Qwen2.5-1.5B](assets/figures/2026-12-10-my-post/throughput-speedup.png)

*Figure 2: Output throughput relative to no speculation. 1× H100, vLLM v0.34.0 vs. v0.33.0, ShareGPT prompts.*
```

- Links are relative in the working copy (`check_post.py --submit` makes them `/assets/...` for Jekyll).
- Alt text describes what the figure shows; the caption says how to read it and the conditions (hardware, versions, workload, source and date for external data).
- Number figures in order (`Figure 1`, `Figure 2`) when there are three or more, and refer to them in the text ("Figure 2 shows …").
- Use a `<figure>` / `<figcaption>` block instead when the caption needs links:

  ```html
  <figure>
    <img src="assets/figures/2026-12-10-my-post/agentx.png" alt="..." style="display: block; width: 100%; height: auto;">
    <figcaption>Figure 1. ... Source: <a href="https://inferencex.semianalysis.com/...">SemiAnalysis InferenceX</a>, December 5, 2026 snapshot.</figcaption>
  </figure>
  ```

## Render and inspect

1. Render every SVG to PNG and look at it: `rsvg-convert -w 1200 -o /tmp/<name>.png <name>.svg` (install with `sudo apt-get install -y librsvg2-bin` if missing). Open charts directly.
2. Check: text fits its boxes, nothing overlaps or is clipped, arrows point the right way and do not cross, colors follow the rules above, all text is English, numbers match the post.
3. Fix and re-render before linking the figure. Never reference a file that does not exist.
