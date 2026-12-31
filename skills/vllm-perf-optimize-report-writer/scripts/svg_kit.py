#!/usr/bin/env python3
"""Tiny dependency-free SVG helper for the tutorial's explanatory figures (boxes, text, arrows).

Use it for concept diagrams that Mermaid draws poorly: memory / register layouts, lane grids,
before/after timelines, queues. Import it from a figure script kept in the tutorial's scripts/:

    import sys; sys.path.insert(0, "<skill-dir>/scripts")
    from svg_kit import C, Svg
    s = Svg(900, 300)
    s.text(450, 28, "标题", 18, bold=True)
    s.box(40, 80, 200, 60, "读 partials\\n（在路上）", C["green"], C["green2"])
    s.arrow(240, 110, 320, 110)
    s.save("<out_dir>/images/fig_xxx.svg")

Text with "\\n" is drawn as several lines. Text width is estimated (CJK = 1 em, ASCII ~0.6 em):
save() prints a WARN for every box label wider / taller than its box and every text leaving the
canvas, so fix those first; then check the rendered PNG (scripts/preview_svg.sh) for overlap and
missing glyphs.
"""
import os
from xml.sax.saxutils import escape

# The first family must exist on the preview machine (cairosvg uses only the first one);
# viewers fall back along the list.
FONT = "Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, sans-serif"
C = dict(grey="#eceff1", grey2="#b0bec5", dark="#37474f", blue="#bbdefb", blue2="#1e88e5", orange="#ffe0b2",
         orange2="#ef6c00", green="#c8e6c9", green2="#2e7d32", red="#ffcdd2", red2="#c62828", purple="#e1bee7",
         purple2="#6a1b9a", yellow="#fff9c4", white="#ffffff")


def text_width(s, size):
    """Estimated rendered width of one line (CJK and full-width punctuation = 1 em)."""
    return sum(size if ord(ch) >= 0x2E80 or ch in "①②③④⑤⑥⑦⑧⑨⑩→←×≤≥✓" else size * 0.6 for ch in s)


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items, self._n, self.warnings = w, h, [], 0, []

    def rect(self, x, y, w, h, fill, stroke=None, rx=6, sw=1.5, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{rx}' fill='{fill}' "
                          f"stroke='{stroke or C['dark']}' stroke-width='{sw}'{d}/>")

    def text(self, x, y, s, size=14, anchor="middle", color=None, bold=False):
        weight = " font-weight='bold'" if bold else ""
        for i, line in enumerate(str(s).split("\n")):
            tw = text_width(line, size)
            left = {"start": x, "middle": x - tw / 2, "end": x - tw}[anchor]
            if left < 0 or left + tw > self.w or y + i * (size + 4) > self.h:
                self.warnings.append(f"text leaves the canvas: {line!r}")
            self.items.append(f"<text x='{x}' y='{y + i * (size + 4)}' font-size='{size}' text-anchor='{anchor}' "
                              f"fill='{color or C['dark']}' font-family='{FONT}'{weight}>{escape(line)}</text>")

    def box(self, x, y, w, h, s, fill, stroke=None, size=14, bold=False, color=None, dash=None):
        """A rectangle with centered (multi-line) text."""
        self.rect(x, y, w, h, fill, stroke, dash=dash)
        lines = str(s).split("\n")
        n = len(lines)
        for line in lines:
            if text_width(line, size) > w - 8:
                self.warnings.append(f"label wider than its box ({w}px): {line!r}")
        if n * (size + 4) > h + 4:
            self.warnings.append(f"label taller than its box ({h}px): {lines[0]!r}")
        self.text(x + w / 2, y + h / 2 - (n - 1) * (size + 4) / 2 + size * 0.35, s, size, bold=bold, color=color)

    def line(self, x1, y1, x2, y2, color=None, sw=1.5, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color or C['dark']}' "
                          f"stroke-width='{sw}'{d}/>")

    def arrow(self, x1, y1, x2, y2, color=None, sw=1.8, dash=None):
        color = color or C["dark"]
        self._n += 1
        mid = f"arrow{self._n}"
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<defs><marker id='{mid}' markerWidth='10' markerHeight='8' refX='9' refY='4' "
                          f"orient='auto'><path d='M0,0 L10,4 L0,8 z' fill='{color}'/></marker></defs>"
                          f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='{sw}'{d} "
                          f"marker-end='url(#{mid})'/>")

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                    f"viewBox='0 0 {self.w} {self.h}'><rect width='100%' height='100%' fill='white'/>\n"
                    + "\n".join(self.items) + "\n</svg>\n")
        print("wrote", path)
        for w in self.warnings:
            print("WARN", os.path.basename(path), w)
