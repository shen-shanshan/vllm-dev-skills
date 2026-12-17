"""Diagrams for the amd-kernels post, in the vLLM blog figure style.

    python3 src/figures.py   # writes assets/figures/2026-12-17-amd-kernels-vllm-mi355x/*.svg
"""

import os
import re
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "assets", "figures", "2026-12-17-amd-kernels-vllm-mi355x")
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
        "the blocker declines, vLLM runs its original path (AITER, Triton or torch). On the right, a kernel's "
        "lifecycle: it starts from an AITER kernel, is adapted in amd-kernels for a new model, is upstreamed to "
        "AITER, and then vLLM calls AITER and the copy is deleted.",
        "Imports and calls go top to bottom; any declined call runs vLLM's original path",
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
    # original path
    s.panel(800, 90, 376, 162, "vLLM original path")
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
        "the amd-kernels op runs, or a reason, and the original kernel runs with the reason logged once.",
        "A \"no\" at load time keeps the original kernel for the whole process; at run time, for that call",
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
    s.node(904, y, 254, 72, "Original kernel", [("small", "reason logged once")], cls="node")
    s.edge(f"M896 404 V420 H761 V{y - 2}", label="None", lx=771, ly=y - 8)
    s.edge(f"M896 420 H1031 V{y - 2}", dashed=True, label="a reason", lx=1041, ly=y - 8)
    s.save("amd-kernels-route.svg")


# Per-call latency (us) from the amd-kernels READMEs at ce97074.
MLA_T = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768]
MLA_STOCK = [17.2, 18.7, 18.9, 20.7, 21.1, 21.5, 27.3, 28.3, 45.5, 53.6, 77.9]
MLA_AKR = [13.8, 14.3, 14.5, 14.6, 15.4, 15.7, 22.6, 24.1, 41.2, 45.0, 66.7]
GEMM_M = [16, 32, 64, 128, 192, 256, 384, 512, 768]
GEMM_STOCK = [7.01, 7.55, 8.73, 10.82, 12.57, 14.04, 15.88, 19.68, 20.71]
GEMM_AKR = [5.78, 6.85, 8.02, 9.97, 11.73, 13.17, 15.53, 18.23, 22.53]
AKR_COLOR, STOCK_COLOR = "#30a2ff", "#16324b"


def line_panel(s, x, y, w, h, title, xs, series, ymax, ystep, band=None, callout=None):
    """A rounded panel with a log2-x line chart. series: [(values, color)]."""
    import math
    s.panel(x, y, w, h, title)
    l, r, t, b = x + 70, x + w - 34, y + 92, y + h - 70
    lo, hi = math.log2(16), math.log2(768)
    px = lambda v: l + (math.log2(v) - lo) / (hi - lo) * (r - l)
    py = lambda v: b - v / ymax * (b - t)
    if band:
        x0, x1 = px(band[0]) - 10, px(band[1]) + 10
        s.add(f'<rect x="{x0:.1f}" y="{t - 6}" width="{x1 - x0:.1f}" height="{b - t + 6}" fill="#f2f5f8"/>')
        for i, word in enumerate(band[2].split("|")):
            s.text((x0 + x1) / 2, t + 16 + i * 20, word, "small", "middle")
    v = 0
    while v <= ymax + 1e-9:
        s.add(f'<path d="M{l} {py(v):.1f} H{r}" stroke="#dde4ea" stroke-width="1.2" fill="none"/>')
        s.text(l - 12, py(v) + 5, f"{v:g}", "small", "end")
        v += ystep
    s.text(l - 12, t - 22, "µs", "small", "end")
    for tick in (16, 32, 64, 128, 256, 512, 768):
        s.text(px(tick), b + 26, str(tick), "small", "middle")
    s.text((l + r) / 2, b + 54, "Token rows per call", "small", "middle")
    for vals, color in series:
        pts = " ".join(f"{px(a):.1f},{py(c):.1f}" for a, c in zip(xs, vals))
        s.add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
        for a, c in zip(xs, vals):
            s.add(f'<circle cx="{px(a):.1f}" cy="{py(c):.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
    if callout:
        at, val, lines, (bx_v, by_v) = callout  # box anchored at data coords (x rows, y us), top-left
        cx, cy = px(at), py(val)
        bw, bh = 200, 62
        bx, by = px(bx_v), py(by_v)
        s.add(f'<path d="M{cx:.1f} {cy - 7:.1f} V{by + bh:.1f}" stroke="#52677a" stroke-width="1.2" fill="none"/>'
              if abs(cx - (bx + bw / 2)) < 1 else
              f'<path d="M{cx:.1f} {cy - 7:.1f} L{bx + bw / 2:.1f} {by + bh:.1f}" stroke="#52677a" '
              f'stroke-width="1.2" fill="none"/>')
        s.add(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh}" rx="6" fill="#ffffff" '
              f'stroke="#bdcbd6" stroke-width="1.2"/>')
        for i, line in enumerate(lines):
            s.text(bx + bw / 2, by + 26 + i * 24, line, "node-title" if i == 0 else "small", "middle")


def fig_kernel_shape():
    s = Svg(
        1200, 700,
        "The faster kernel depends on the batch",
        "Two DeepSeek-V4.1-Flash operators on one MI355X, latency per call against token rows from 16 to 768. "
        "Left, sparse MLA decode with MXFP8 output: the amd-kernels FlyDSL kernel is faster at every row count, "
        "20.7 versus 14.6 microseconds at 64 rows. Right, the fused wq_a plus wkv projection: FlyDSL is faster up "
        "to 512 rows, 5.78 versus 7.01 microseconds at 16 rows, but at 768 rows vLLM's original path takes 20.71 "
        "microseconds against 22.53, and the amd-kernels entry hands rows 384 to 768 back to the original path.",
        "DeepSeek-V4.1-Flash operators · one AMD Instinct MI355X · graph-replay latency per call",
    )
    s.add(f'<rect x="24" y="92" width="22" height="22" rx="3" fill="{AKR_COLOR}"/>')
    s.text(56, 110, "amd-kernels FlyDSL")
    s.add(f'<rect x="270" y="92" width="22" height="22" rx="3" fill="{STOCK_COLOR}"/>')
    s.text(302, 110, "vLLM original path")
    s.text(1176, 110, "Lower is better", "small", "end")
    line_panel(s, 24, 132, 566, 476, "Sparse MLA decode + MXFP8 output", MLA_T,
               [(MLA_STOCK, STOCK_COLOR), (MLA_AKR, AKR_COLOR)], 80, 20,
               callout=(64, 20.7, ["64 rows: −29%", "20.7 → 14.6 µs"], (24, 66)))
    line_panel(s, 610, 132, 566, 476, "Fused wq_a + wkv projection", GEMM_M,
               [(GEMM_STOCK, STOCK_COLOR), (GEMM_AKR, AKR_COLOR)], 25, 5,
               band=(384, 768, "original|path"),
               callout=(16, 7.01, ["16 rows: −18%", "7.01 → 5.78 µs"], (19, 21)))
    s.text(24, 640, "Baseline: vLLM's original path (left: Triton sparse MLA + cast / quant; right: Triton "
           "quantizer + block-scaled GEMM).", "small")
    s.text(24, 666, "Source: Inferact/amd-kernels operator READMEs (ce97074). Per-operation latency, not serving "
           "throughput.", "small")
    s.save("kernel-shape.svg")


def route_node(s, x, y, w, h, name, does, needs=None):
    s.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="node-yellow"/>')
    s.text(x + 14, y + 26, name, "code")
    s.text(x + 14, y + 49, does, "small")
    if needs:
        s.text(x + w - 12, y + 26, f"needs {needs}", "small", "end")


def fig_minimax_routes():
    s = Svg(
        1200, 482,
        "MiniMax-M3.1-Flash at TP4: the ten routes",
        "The ten amd_kernels routes of MiniMax-M3.1-Flash in three groups. Attention: gemm runs the dense MXFP8 "
        "linears such as qkv_proj and o_proj; qkv fuses the QKV GEMM, norms, RoPE and NVFP4 KV inserts; attention "
        "runs sparse decode and prefill; indexer, which needs attention, picks the top-16 blocks. MoE and norms: moe "
        "runs the whole MoE block as one MXFP4 kernel; norm fuses the TP4 all-reduce, residual add and Gemma RMSNorm "
        "and needs gemm and moe; sp_prefill runs sequence-parallel prefill from 4,096 tokens and needs gemm and moe. "
        "DSpark draft and sampling: draft runs the draft model's attention, context K/V, linears and LM head; "
        "sampling, which needs draft, runs the logits exchange and the Markov draft steps; top_p runs the top-p "
        "chain in one launch for up to 64 rows.",
        "Route name, what it replaces, and the routes it needs; anything a route declines runs the original kernels",
    )
    w, h, gap = 340, 64, 14
    groups = [
        (24, "Attention", [
            ("gemm", "dense MXFP8 linears (qkv_proj, o_proj)", None),
            ("qkv", "QKV GEMM + norms + RoPE + KV insert", None),
            ("attention", "sparse decode and prefill", None),
            ("indexer", "top-16 block selection", "attention"),
        ]),
        (412, "MoE and norms", [
            ("moe", "whole MoE block, one MXFP4 kernel", None),
            ("norm", "TP4 all-reduce + add + RMSNorm", "gemm, moe"),
            ("sp_prefill", "sequence-parallel prefill, ≥ 4,096 tokens", "gemm, moe"),
        ]),
        (800, "Draft and sampling", [
            ("draft", "draft attention, context K/V, linears", None),
            ("sampling", "logits exchange + Markov draft steps", "draft"),
            ("top_p", "top-p chain in one launch, ≤ 64 rows", None),
        ]),
    ]
    for x, title, routes in groups:
        s.panel(x, 90, 376, 372, title)
        for i, (name, does, needs) in enumerate(routes):
            route_node(s, x + 18, 142 + i * (h + gap), w, h, name, does, needs)
    s.save("minimax-routes.svg")


def fig_minimax_agentx():
    import csv
    import math
    rows = list(csv.DictReader(line for line in open(os.path.join(HERE, "minimax_agentx_ci.csv"))
                               if not line.startswith("#")))
    arms = {a: sorted(((int(r["conc"]), float(r["p90_interactivity"]), float(r["total_tput_per_gpu"]))
                       for r in rows if r["arm"] == a)) for a in ("before", "after")}
    s = Svg(
        1200, 700,
        "MiniMax-M3.1-Flash on AgentX, before and after amd-kernels",
        "Total tokens per second per GPU against P90 interactivity for MiniMax-M3.1-Flash at TP4 on four MI355X "
        "GPUs, InferenceX AgentX CI, concurrency 1 to 64. The curve with the amd-kernels image (InferenceX #5035) "
        "lies up and to the right of the previous nightly image (#4866) at every concurrency: at concurrency 16, "
        "32 and 64, P90 interactivity rises by 82, 86 and 92 percent and throughput per GPU by 3.5, 9 and 25 percent.",
        "InferenceX CI · TP4 on 4× AMD Instinct MI355X · one 3,600 s run per point",
    )
    before_c, after_c = STOCK_COLOR, AKR_COLOR
    s.add(f'<rect x="24" y="92" width="22" height="22" rx="3" fill="{before_c}"/>')
    s.text(56, 110, "Before: nightly-4fab5a07 (InferenceX #4866)")
    s.add(f'<rect x="510" y="92" width="22" height="22" rx="3" fill="{after_c}"/>')
    s.text(542, 110, "After: minimax-m31-flash-75bc8cf1, amd-kernels routes on (#5035)")
    s.panel(24, 132, 1152, 470)
    l, r, t, b = 120, 1140, 160, 540
    xmax = 650
    ylo, yhi = math.log2(6000), math.log2(170000)
    px = lambda v: l + v / xmax * (r - l)
    py = lambda v: b - (math.log2(v) - ylo) / (yhi - ylo) * (b - t)
    for v in (8000, 16000, 32000, 64000, 128000):
        s.add(f'<path d="M{l} {py(v):.1f} H{r}" stroke="#dde4ea" stroke-width="1.2" fill="none"/>')
        s.text(l - 12, py(v) + 5, f"{v // 1000}k", "small", "end")
    for v in range(0, 700, 100):
        s.text(px(v), b + 26, str(v), "small", "middle")
    s.text((l + r) / 2, b + 54, "P90 interactivity (tokens/s/user)", "small", "middle")
    s.text(l - 12, t - 8, "Total tokens/s/GPU (log)", "small", "start")
    # shift arrows for the points where the change is largest
    b_pts = {c: (x, y) for c, x, y in arms["before"]}
    for c, x, y in arms["after"]:
        if c in (16, 32, 64):
            x0, y0 = b_pts[c]
            s.add(f'<path d="M{px(x0) + 8:.1f} {py(y0):.1f} L{px(x) - 9:.1f} {py(y):.1f}" stroke="#8a9aa9" '
                  f'stroke-width="1.4" stroke-dasharray="5 4" fill="none" marker-end="url(#arrow)"/>')
    for arm, color, dy in (("before", before_c, 24), ("after", after_c, -14)):
        pts = arms[arm]
        poly = " ".join(f"{px(x):.1f},{py(y):.1f}" for _, x, y in pts)
        s.add(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
        for c, x, y in pts:
            s.add(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="5.5" fill="{color}" stroke="#ffffff" '
                  f'stroke-width="1.5"/>')
            if arm == "after" and c == 2:
                continue  # same interactivity as c1; label c1 only
            s.text(px(x), py(y) + dy, f"c{c}", "small", "middle")
    # callout
    s.add('<rect x="700" y="180" width="300" height="92" rx="6" fill="#ffffff" stroke="#bdcbd6" stroke-width="1.2"/>')
    s.text(850, 208, "c16 / c32 / c64", "node-title", "middle")
    s.text(850, 234, "P90 interactivity +82% / +86% / +92%", "small", "middle")
    s.text(850, 258, "throughput per GPU +3.5% / +9% / +25%", "small", "middle")
    s.text(24, 632, "The recipe also changed between the runs: NVFP4 KV cache and DBO at every point, no c1–c8 "
           "mono decode,", "small")
    s.text(24, 656, "c32 on the CPU KV tier, batch-sharded sampling from c2. Interactivity = 1 / P90 full-response "
           "inter-token latency.", "small")
    s.text(24, 680, "Source: InferenceX CI runs 42224368840 (#4866) and 43171131215 (#5035).", "small")
    s.save("minimax-agentx.svg")


def fig_mfma_schedule():
    s = Svg(
        1200, 572,
        "Same instructions, better order",
        "Two scheduling examples from amd-kernels GEMMs on MI355X. Main loop: before, two panels in ping-pong put a "
        "vmcnt wait and all global-to-LDS and LDS-to-register loads at the start of each block, so the matrix unit "
        "idles between bursts of MFMAs: 62.3 cycles per MFMA. After, a ring buffer prefetches three steps ahead and "
        "issues one load after each MFMA, so the matrix unit stays busy: 37.6 cycles per MFMA against a floor of 32. "
        "Epilogue: before, a BF16 GEMM finished the MFMAs of the last two K steps and then wrote 48 stores while the "
        "matrix unit idled, 20,341 cycles; after, each 16-row block is written as soon as it is done and 45 of the "
        "48 stores hide under the MFMAs, 16,940 cycles, 17% fewer, bit-identical results.",
        "Schematic; cycle counts measured on our GEMM kernels. g2s = global to LDS (buffer_load), "
        "s2r = LDS to registers",
    )
    s.panel(24, 90, 816, 462, "Main loop")
    lx, x0 = 44, 160

    def lane_labels(y):
        s.text(lx, y + 21, "wave issues", "small")
        s.text(lx, y + 71, "matrix unit", "small")

    def block(x, y, w, label, cls, text_cls="small"):
        s.chip(x, y, w, 30, label, cls, text_cls)

    # before: wait + 4 loads, 6 MFMAs, wait + 4 loads
    y = 206
    s.text(lx, y - 46, "Before · two panels in ping-pong", "node-title")
    s.text(lx, y - 22, "a vmcnt wait and all loads at the start of each block · 62.3 cyc/MFMA", "small")
    lane_labels(y)
    u, x = 36, x0
    for k in range(2):
        block(x, y, 2 * u - 4, "vmcnt", "node-removed", "code")
        x += 2 * u
        for name in ("g2s", "g2s", "s2r", "s2r"):
            block(x, y, u - 4, name, "chip-yellow", "code")
            x += u
        block(x - 6 * u, y + 50, 6 * u - 4, "idle", "node-removed")
        if k == 0:
            block(x, y, 6 * u - 4, "6 × MFMA", "chip-blue")
            block(x, y + 50, 6 * u - 4, "busy", "node-key")
            x += 6 * u
    # after: ring buffer, one load per MFMA
    y = 396
    s.text(lx, y - 46, "After · ring buffer, prefetch 3 steps ahead", "node-title")
    s.text(lx, y - 22, "one load after each MFMA · 37.6 cyc/MFMA (floor 32)", "small")
    lane_labels(y)
    step = 84
    for i in range(8):
        x = x0 + i * step
        block(x, y, 50, "MFMA", "chip-blue")
        block(x + 52, y, 28, "g2s" if i % 2 == 0 else "s2r", "chip-yellow", "code")
        block(x, y + 50, step - 4, "busy", "node-key")
    s.text(lx, 522, "In a good main loop the MFMA pipeline is busy 90–96% of the time.", "small")

    # epilogue panel
    ex, ew = 876, 280
    s.panel(856, 90, 320, 462, "Epilogue")
    mf = 16713 / 20341 * ew  # schematic split; totals are measured

    s.text(ex, 160, "Before · 20,341 cycles", "node-title")
    s.text(ex, 184, "MFMAs of the last two K steps,", "small")
    s.text(ex, 204, "then 48 stores; matrix unit idle", "small")
    block(ex, 224, mf, "last 2 K steps · MFMA", "node-key")
    block(ex + mf + 2, 224, ew - mf - 2, "48", "chip-yellow")
    s.text(ex, 330, "After · 16,940 cycles", "node-title")
    s.text(ex, 354, "17% fewer: each 16-row block is", "small")
    s.text(ex, 374, "written when done; 45 stores hide", "small")
    s.text(ex, 394, "under the MFMAs", "small")
    block(ex, 414, mf, "last 2 K steps · MFMA", "node-key")
    block(ex + 30, 454, mf - 30, "45 stores", "chip-yellow")
    block(ex + mf + 2, 454, 26, "3", "chip-yellow")
    s.text(ex, 522, "BF16 GEMM; results bit-identical.", "small")
    s.save("mfma-schedule.svg")

if __name__ == "__main__":
    fig_layers()
    fig_route()
    fig_minimax_routes()
    fig_minimax_agentx()
    fig_kernel_shape()
    fig_mfma_schedule()
