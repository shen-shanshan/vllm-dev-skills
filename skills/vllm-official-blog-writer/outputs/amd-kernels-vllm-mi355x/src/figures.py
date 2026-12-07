"""Diagrams for the amd-kernels post, in the vLLM blog figure style.

    python3 src/figures.py   # writes assets/figures/2026-12-07-amd-kernels-vllm-mi355x/*.svg
"""

import os
import re
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "assets", "figures", "2026-12-07-amd-kernels-vllm-mi355x")
TEMPLATE = os.path.join(HERE, "..", "..", "..", "assets", "diagram-template.svg")


def style_block():
    t = open(TEMPLATE).read()
    return re.search(r"<defs>.*?</style>", t, re.S).group(0)


class Svg:
    def __init__(self, w, h, title, desc, subtitle=None):
        self.w, self.h = w, h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            style_block(),
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
            f'<text x="24" y="36" class="title">{escape(title)}</text>',
        ]
        if subtitle:
            self.parts.append(f'<text x="24" y="67" class="subtitle">{escape(subtitle)}</text>')

    def add(self, s):
        self.parts.append(s)

    def panel(self, x, y, w, h, title=None, cls="panel"):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" class="{cls}"/>')
        if title:
            self.add(f'<text x="{x + 18}" y="{y + 32}" class="panel-title">{escape(title)}</text>')

    def text(self, x, y, s, cls=None, anchor="start", weight=None):
        c = f' class="{cls}"' if cls else ""
        wgt = f' font-weight="{weight}"' if weight else ""
        self.add(f'<text x="{x}" y="{y}"{c}{wgt} text-anchor="{anchor}">{escape(s)}</text>')

    def node(self, x, y, w, h, title, lines=(), cls="node", line_cls=None, center=True):
        """Rounded node: bold title, then lines; each line is text or ('code'|'small'|'muted', text)."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="{cls}"/>')
        n = 1 + len(lines)
        step = 24
        top = y + h / 2 - (n - 1) * step / 2 + 6
        cx = x + w / 2 if center else x + 16
        anchor = "middle" if center else "start"
        self.text(cx, top, title, "node-title", anchor)
        for i, line in enumerate(lines, 1):
            kind, s = line if isinstance(line, tuple) else (line_cls or "muted", line)
            self.text(cx, top + i * step, s, kind, anchor)

    def chip(self, x, y, w, h, s, cls="chip-yellow", text_cls="code"):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" class="{cls}"/>')
        self.text(x + w / 2, y + h / 2 + 5, s, text_cls, "middle")

    def edge(self, d, cls="edge", dashed=False, label=None, lx=None, ly=None, anchor="start"):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.add(f'<path d="{d}" class="{cls}"{dash}/>')
        if label:
            self.text(lx, ly, label, "small", anchor)

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, name)
        with open(path, "w") as f:
            f.write("\n".join(self.parts + ["</svg>"]) + "\n")
        print(path)


def fig_layers():
    s = Svg(
        1200, 660,
        "How vLLM reaches an amd-kernels kernel",
        "Three layers. vLLM model code declares its routes and, at each call site, asks an amd-kernels op entry "
        "whether it serves the call. The op entry, in amd_kernels.<category>, prepares weights at load time, "
        "answers with a blocker that reads host metadata only, and maps the shape key to a shape package. Each "
        "shape package is one FlyDSL kernel for one served shape, with a torch reference. When a route is off or "
        "the blocker declines, vLLM runs its stock AITER, Triton or torch path. On the right, a kernel's "
        "lifecycle: it starts from an AITER kernel, is adapted in amd-kernels for a new model, is upstreamed to "
        "AITER, and then vLLM calls AITER and the copy is deleted.",
        "Imports and calls go top to bottom; any declined call runs vLLM's stock path",
    )
    # vLLM
    s.panel(24, 90, 752, 162, "vLLM · model code (vllm/models/<model>/amd/)")
    s.node(42, 136, 348, 100, "Routes, per model",
           ["switches · platform · prerequisites", ("code", "AmdKernelsRoutes")], cls="node-blue")
    s.node(410, 136, 348, 100, "Call site, every step",
           ["ask the entry, then run it", ("code", "handle.blocker(x) → handle(x)")], cls="node-blue")
    s.edge("M400 252 V290", label="import amd_kernels.<category>", lx=412, ly=278)
    # op entry
    s.panel(24, 292, 752, 172, "amd-kernels · op entry (<category>/<op>_common)")
    for i, (t, a, b) in enumerate([
        ("prepare_<op>", "load time", "lay out weights, compile"),
        ("<op>_blocker", "every step", "host metadata only"),
        ("Routes table", "shape key → package", "imported on first use"),
    ]):
        s.node(42 + i * 244, 340, 228, 104, t, [a, ("small", b)], cls="node-yellow")
    s.edge("M400 464 V502", label="one shape key", lx=412, ly=490)
    # shape packages
    s.panel(24, 504, 752, 132, "Shape packages · one FlyDSL kernel per served shape")
    s.chip(42, 552, 300, 36, "moe/mxfp4_h6144_i768_e128_top4")
    s.chip(358, 552, 352, 36, "activation/clamp_silu_mul_mxfp8_i2304")
    s.text(42, 614, "kernel.py · host.py · reference.py (the torch contract) · README.md", "small")
    # stock path
    s.panel(800, 90, 376, 162, "vLLM stock path")
    s.node(818, 136, 340, 100, "AITER · Triton · torch",
           ["route off, or the entry", "declines the call"], cls="node")
    s.edge("M758 186 H816", dashed=True)
    # lifecycle
    s.panel(800, 292, 376, 344, "Lifecycle of a kernel")
    steps = [
        ("AITER kernel", "the starting point", "node"),
        ("Copy in amd-kernels", "new model's shapes, dtypes, fusions", "node-yellow"),
        ("Upstreamed to AITER", "pull request merged", "node"),
        ("vLLM calls AITER", "the copy here is deleted", "node-blue"),
    ]
    for i, (t, sub, cls) in enumerate(steps):
        y = 340 + i * 72
        s.node(818, y, 340, 54, t, [("small", sub)], cls=cls)
        if i:
            s.edge(f"M988 {y - 18} V{y - 2}")
    s.save("amd-kernels-layers.svg")


def fig_route():
    s = Svg(
        1200, 556,
        "One route, from load time to every step",
        "Left, load time, once per process: the route is on if the GPU is gfx950, amd_kernels imports and the "
        "route is not disabled; its prerequisites must be on; prepare_<op> must return a handle rather than a "
        "reason; warm-up then compiles every kernel variant before CUDA graph capture. Right, every step: the "
        "decision uses the static, padded row count, so a captured graph takes one branch; collective routes "
        "decide on the data-parallel group's largest row count; the handle's blocker either returns None, and "
        "the amd-kernels op runs, or a reason, and the stock kernel runs with the reason logged once.",
        "A \"no\" at load time keeps the stock kernel for the whole process; at run time, for that call",
    )
    s.panel(24, 90, 560, 444, "Load time · once per process")
    left = [
        ("Route on?", "gfx950 · amd_kernels imports · not disabled"),
        ("Prerequisites on?", "e.g. wq_b needs norm_dual's MXFP8 rows"),
        ("prepare_<op> gives a handle?", "or a reason: ROUTES.fail(route), logged"),
        ("Warm-up compiles every variant", "before CUDA graph capture"),
    ]
    for i, (t, sub) in enumerate(left):
        y = 140 + i * 96
        s.node(42, y, 524, 72, t, [("small", sub)], cls="node-blue" if i == 3 else "node")
        if i:
            s.edge(f"M304 {y - 24} V{y - 2}", label="yes", lx=314, ly=y - 8)
    s.panel(616, 90, 560, 444, "Every step")
    right = [
        ("Static row count m", "padded batch size: a captured graph takes one branch"),
        ("Collective route? use the DP-group max m", "all EP ranks take the same branch (fused_ep8)"),
        ("handle.blocker(x) is None?", "shape, dtype, and the Rows where it measured faster"),
    ]
    for i, (t, sub) in enumerate(right):
        y = 140 + i * 96
        s.node(634, y, 524, 72, t, [("small", sub)])
        if i:
            s.edge(f"M896 {y - 24} V{y - 2}")
    y = 444
    s.node(634, y, 254, 72, "amd-kernels op", [("small", "FlyDSL kernel")], cls="node-yellow")
    s.node(904, y, 254, 72, "Stock kernel", [("small", "reason logged once")], cls="node")
    s.edge(f"M896 404 V420 H761 V{y - 2}", label="None", lx=771, ly=y - 8)
    s.edge(f"M896 420 H1031 V{y - 2}", dashed=True, label="a reason", lx=1041, ly=y - 8)
    s.save("amd-kernels-route.svg")


def route_chip(s, x, y, w, name, rows):
    s.add(f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="5" class="chip-yellow"/>')
    s.text(x + 10, y + 21, name, "code")
    s.text(x + w - 10, y + 21, rows, "small", "end")


def group(s, x, y, w, title, chips):
    s.text(x, y, title, "node-title")
    for i, (name, rows) in enumerate(chips):
        route_chip(s, x, y + 14 + i * 40, w, name, rows)


def fig_dsv41():
    s = Svg(
        1200, 632,
        "DeepSeek-V4.1-Flash at DEP8: where the 21 routes run",
        "Map of the 21 amd_kernels routes of DeepSeek-V4.1-Flash, grouped by where they sit in the model, each "
        "with the token rows m it serves. Attention: dense_gemm 1-768, wq_b 769-1024, norm_dual and kv_score "
        "1-1024; rope_insert and compressor 1-1024, indexer 1-768; sparse_mla 1-768; wo_a 1-1024, wo_b "
        "769-1024, mhc_wo_b 1-64. mHC: mhc_seam 1-288 and 513-720, mhc_tail 1-1024. MoE: router 1-1024, "
        "shared_expert 1-192, fused_ep8 1-1024 per rank, mhc_ffn 1-192. Model ends and DSpark draft: lm_head "
        "113-128 and 496-512, main_proj 640-1024, draft_router 1-1024, markov up to 160 requests.",
        "Route name and the token rows m it serves; every other row count runs the stock kernel",
    )
    s.panel(24, 90, 1152, 252, "Attention")
    groups = [
        ("Projections", [("norm_dual", "1–1024"), ("dense_gemm", "1–768"), ("wq_b", "769–1024"),
                         ("kv_score", "1–1024")]),
        ("KV cache and indexer", [("rope_insert", "1–1024"), ("compressor", "1–1024"), ("indexer", "1–768")]),
        ("Sparse attention", [("sparse_mla", "1–768")]),
        ("Output projection", [("wo_a", "1–1024"), ("wo_b", "769–1024"), ("mhc_wo_b", "1–64")]),
    ]
    for i, (t, chips) in enumerate(groups):
        group(s, 42 + i * 284, 158, 258, t, chips)
    s.panel(24, 362, 300, 248, "mHC")
    group(s, 42, 430, 264, "Seams", [("mhc_seam", "1–288, 513–720"), ("mhc_tail", "1–1024")])
    s.panel(344, 362, 400, 248, "MoE")
    group(s, 362, 430, 364, "Router and experts", [("router", "1–1024"), ("shared_expert", "1–192"),
                                                    ("fused_ep8", "1–1024 per rank"), ("mhc_ffn", "1–192")])
    s.panel(764, 362, 412, 248, "LM head and DSpark draft")
    group(s, 782, 430, 376, "Model ends and draft", [("lm_head", "113–128, 496–512"), ("main_proj", "640–1024"),
                                                       ("draft_router", "1–1024"), ("markov", "≤ 160 requests")])
    s.save("dsv41-routes.svg")


if __name__ == "__main__":
    fig_layers()
    fig_route()
    fig_dsv41()
