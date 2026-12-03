#!/usr/bin/env python3
"""Render a baseline-vs-optimized grouped bar chart as a standalone SVG.

No third-party dependencies (the dev containers usually lack matplotlib and
CJK fonts); the SVG is drawn by the Markdown viewer, so Chinese labels work.

Input JSON:
{
  "title": "Decode 吞吐（c256）",
  "unit": "tok/s",
  "higher_is_better": true,
  "groups": ["c128", "c256"],            # x-axis categories
  "series": [                            # first series = baseline
    {"name": "Baseline", "values": [1000, 1800]},
    {"name": "+ 优化 A", "values": [1100, 2000]},
    {"name": "+ 优化 A+B", "values": [1200, 2150]}
  ]
}

Every non-baseline bar is annotated with its change vs the baseline of the
same group (green = better, red = worse, judged by higher_is_better).

Usage: plot_perf.py <spec.json> <out.svg>
"""

import json
import math
import sys
from xml.sax.saxutils import escape

PALETTE = ["#9aa0a6", "#4e79a7", "#f28e2b", "#59a14f", "#b07aa1", "#76b7b2"]
GOOD, BAD = "#2e7d32", "#c62828"
FONT = "font-family='Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif'"


def fmt(v: float) -> str:
    if abs(v) >= 1000 or float(v).is_integer():
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def nice_max(v: float) -> float:
    """Round up to a 1-8 x 10^k step so the 4 grid steps are round numbers."""
    if v <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(v / 4))
    step = next(m * mag for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * mag * 4 >= v)
    return step * 4


def render(spec: dict) -> str:
    groups, series = spec["groups"], spec["series"]
    higher = spec.get("higher_is_better", True)
    unit = spec.get("unit", "")
    for s in series:
        if len(s["values"]) != len(groups):
            raise ValueError(f"series {s['name']!r} has {len(s['values'])} "
                             f"values, expected {len(groups)}")

    bar_w, bar_gap, group_gap = 34, 6, 40
    group_w = len(series) * (bar_w + bar_gap) - bar_gap
    left, right, top, bottom, plot_h = 70, 20, 70, 60, 260
    legend_w = sum(24 + 7 * len(s["name"].encode("utf-8")) for s in series)
    width = max(left + len(groups) * (group_w + group_gap) + right,
                left + legend_w + right)
    # spread groups over the full plot width when the legend is wider
    group_gap = (width - left - right) / len(groups) - group_w
    height = top + plot_h + bottom
    vmax = nice_max(max(v for s in series for v in s["values"]) * 1.15)

    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' "
           f"height='{height}' viewBox='0 0 {width} {height}' {FONT}>",
           f"<rect width='{width}' height='{height}' fill='white'/>",
           f"<text x='{width / 2}' y='24' font-size='16' font-weight='bold' "
           f"text-anchor='middle'>{escape(spec.get('title', ''))}</text>"]

    # legend
    lx = left
    for i, s in enumerate(series):
        out.append(f"<rect x='{lx}' y='38' width='12' height='12' "
                   f"fill='{PALETTE[i % len(PALETTE)]}'/>")
        out.append(f"<text x='{lx + 16}' y='49' font-size='12'>"
                   f"{escape(s['name'])}</text>")
        lx += 24 + 7 * len(s["name"].encode("utf-8"))

    # y axis + grid
    base_y = top + plot_h
    for k in range(5):
        v = vmax * k / 4
        y = base_y - plot_h * k / 4
        out.append(f"<line x1='{left}' y1='{y}' x2='{width - right}' y2='{y}' "
                   f"stroke='#e0e0e0'/>")
        out.append(f"<text x='{left - 6}' y='{y + 4}' font-size='11' "
                   f"text-anchor='end' fill='#555'>{fmt(v)}</text>")
    out.append(f"<text x='16' y='{top + plot_h / 2}' font-size='12' "
               f"text-anchor='middle' transform='rotate(-90 16 {top + plot_h / 2})'"
               f">{escape(unit)}</text>")

    # bars
    for g, name in enumerate(groups):
        gx = left + group_gap / 2 + g * (group_w + group_gap)
        base = series[0]["values"][g]
        for i, s in enumerate(series):
            v = s["values"][g]
            h = plot_h * v / vmax
            x = gx + i * (bar_w + bar_gap)
            out.append(f"<rect x='{x}' y='{base_y - h}' width='{bar_w}' "
                       f"height='{h}' fill='{PALETTE[i % len(PALETTE)]}'/>")
            out.append(f"<text x='{x + bar_w / 2}' y='{base_y - h - 4}' "
                       f"font-size='10' text-anchor='middle'>{fmt(v)}</text>")
            if i and base:
                pct = (v - base) / base * 100
                good = (pct >= 0) == higher
                out.append(f"<text x='{x + bar_w / 2}' y='{base_y - h - 16}' "
                           f"font-size='10' font-weight='bold' "
                           f"text-anchor='middle' fill='{GOOD if good else BAD}'"
                           f">{pct:+.1f}%</text>")
        out.append(f"<text x='{gx + group_w / 2}' y='{base_y + 18}' "
                   f"font-size='12' text-anchor='middle'>{escape(name)}</text>")

    out.append(f"<line x1='{left}' y1='{base_y}' x2='{width - right}' "
               f"y2='{base_y}' stroke='#333'/>")
    note = "越高越好" if higher else "越低越好"
    out.append(f"<text x='{width - right}' y='{height - 12}' font-size='11' "
               f"text-anchor='end' fill='#777'>{note}</text>")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        spec = json.load(f)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(render(spec))


if __name__ == "__main__":
    main()
