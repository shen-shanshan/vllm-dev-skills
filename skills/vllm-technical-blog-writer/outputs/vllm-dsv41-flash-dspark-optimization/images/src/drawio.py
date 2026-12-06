"""Tiny helper that writes SVGs in the author's draw.io style (defs/style copied from
assets/diagram-style-template.svg). Each figure script builds a Fig and calls save()."""
import re
from pathlib import Path
from xml.sax.saxutils import escape

TEMPLATE = Path(__file__).resolve().parents[4] / "assets" / "diagram-style-template.svg"


def _defs_and_style() -> str:
    t = TEMPLATE.read_text()
    t = t[t.index("-->") + 3:]  # skip the header comment, which mentions <defs>/<style>
    defs = re.search(r"<defs>.*?</defs>", t, re.S).group(0)
    style = re.search(r"<style>.*?</style>", t, re.S).group(0)
    extra = """
    .n-gray { fill: #f5f5f5; stroke: #666666; }
    .tag { font-weight: bold; fill: #cc0000; }
    .small { font-size: 12px; }
    .dash { fill: none; stroke: #000000; stroke-dasharray: 4 3; }
    .e-plain { fill: none; stroke: #000000; }
  </style>"""
    style = style.replace("</style>", extra)
    return defs + "\n  " + style


class Fig:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.items = w, h, []

    def add(self, s: str):
        self.items.append(s)

    # ---- shapes ----
    def rect(self, x, y, w, h, cls="n-gray", rx=0, fill=None, stroke=None, dash=False):
        a = f'x="{x}" y="{y}" width="{w}" height="{h}"'
        if rx:
            a += f' rx="{rx}"'
        if cls:
            a += f' class="{cls}"'
        if fill:
            a += f' fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}"'
        if dash:
            a += ' stroke-dasharray="4 3"'
        self.add(f"<rect {a}/>")

    def text(self, x, y, s, cls="c", fill=None, size=None, anchor=None, bold=False):
        a = f'x="{x}" y="{y}"'
        if cls:
            a += f' class="{cls}"'
        st = []
        if fill:
            st.append(f"fill:{fill}")
        if size:
            st.append(f"font-size:{size}px")
        if anchor:
            st.append(f"text-anchor:{anchor}")
        if bold:
            st.append("font-weight:bold")
        if st:
            a += f' style="{";".join(st)}"'
        self.add(f"<text {a}>{s}</text>")

    def node(self, x, y, w, h, label, cls="n-gray", white=False, rx=0, fill=None, stroke=None):
        """A box with one or more centered lines (label may contain '\\n'; already-escaped markup allowed)."""
        self.rect(x, y, w, h, cls, rx=rx, fill=fill, stroke=stroke)
        lines = label.split("\n")
        cy = y + h / 2
        for i, ln in enumerate(lines):
            ty = cy + (i - (len(lines) - 1) / 2) * 18
            self.text(x + w / 2, ty, ln, cls="c w" if white else "c")

    def container(self, x, y, w, h, title, cls="box-outer", dash=False, rx=0):
        self.rect(x, y, w, h, None if dash else cls, rx=rx,
                  fill="none" if dash else None, stroke="#666666" if dash else None, dash=dash)
        if title:
            self.text(x + 12, y + 16, title, cls="b")

    def panel_title(self, cx, y, s):
        self.text(cx, y, s, cls="panel-title")

    def edge(self, pts, cls="e", label=None, lx=None, ly=None, anchor="start"):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.add(f'<path d="{d}" class="{cls}"/>')
        if label is not None:
            self.text(lx, ly, label, cls=None, anchor=anchor)

    def tag(self, x, y, s):
        """A small red letter tag like A/B/C/D, drawn as a circle."""
        self.add(f'<circle cx="{x}" cy="{y}" r="11" fill="#ffffff" stroke="#cc0000"/>')
        self.text(x, y, s, cls="c tag")

    def save(self, path):
        body = "\n  ".join(self.items)
        svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
               f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}">\n  {_defs_and_style()}\n'
               f'  <rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n  {body}\n</svg>\n')
        Path(path).write_text(svg)


def esc(s: str) -> str:
    return escape(s)
