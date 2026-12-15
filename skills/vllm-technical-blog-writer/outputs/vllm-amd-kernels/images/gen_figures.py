#!/usr/bin/env python3
"""Generate the article's figures in the author's draw.io style.

    python3 gen_figures.py        # writes *.svg (and *.png when rsvg-convert exists) next to this file

The <defs>/<style> block is copied from the skill's assets/diagram-style-template.svg.
"""

import csv
import math
import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "..", "..", "..", "assets", "diagram-style-template.svg")


def template_head() -> str:
    text = open(TEMPLATE, encoding="utf-8").read()
    return re.search(r"  <defs>.*?</style>\n", text, re.S).group(0)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.items = [f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    def add(self, s):
        self.items.append(s)

    def rect(self, x, y, w, h, cls="", rx=0, extra=""):
        r = f' rx="{rx}"' if rx else ""
        c = f' class="{cls}"' if cls else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}"{r}{c}{extra}/>')

    def text(self, x, y, s, cls="", raw=False, extra=""):
        c = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x}" y="{y}"{c}{extra}>{s if raw else esc(s)}</text>')

    def node(self, x, y, w, h, cls, lines, white=False, rx=0, bold_first=False):
        """A box with 1-2 centered lines; lines may contain raw <tspan>."""
        self.rect(x, y, w, h, cls, rx)
        cy = y + h / 2
        offs = [0] if len(lines) == 1 else [-9, 9]
        for i, (line, dy) in enumerate(zip(lines, offs)):
            k = "c" + (" w" if white else "") + (" b" if bold_first and i == 0 else "")
            self.text(x + w / 2, cy + dy, line, k, raw=True)

    def container(self, x, y, w, h, cls, title, rx=0):
        self.rect(x, y, w, h, cls, rx)
        self.text(x + 12, y + 16, title, "b", raw=True)

    def edge(self, d, cls="e", label=None, lx=0, ly=0, anchor=""):
        self.add(f'<path d="{d}" class="{cls}"/>')
        if label:
            self.text(lx, ly, label, anchor, raw=True)

    def save(self, name):
        path = os.path.join(HERE, name)
        body = "\n  ".join(self.items)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<?xml version="1.0" encoding="UTF-8"?>\n'
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                    f'viewBox="0 0 {self.w} {self.h}">\n{template_head()}\n  {body}\n</svg>\n')
        if shutil.which("rsvg-convert"):
            subprocess.run(["rsvg-convert", "-z", "2", "-o", path[:-4] + ".png", path], check=True)


# --------------------------------------------------------------------------- 1. layers

def fig_layers():
    s = Svg(1000, 520)
    # vLLM side
    s.container(20, 30, 300, 470, "box-outer", "vLLM（DeepSeek-V4.1 模型代码）")
    s.node(40, 60, 260, 40, "n-sys", ["ROUTES = AmdKernelsRoutes(...)"], white=True)
    s.node(40, 140, 260, 40, "n-purple", ["加载期：run_post_load()"])
    s.node(40, 240, 260, 40, "n-key", ["调用点：_wq_b_proj()"], white=True)
    s.node(40, 420, 260, 50, "n-blue", ["原生路径", "AITER / Triton / torch"])
    s.edge("M170 100 V140", "e", "routes()", 180, 120)
    s.edge("M170 280 V420", "e-alt2", "blocker 返回原因", 180, 350)

    # amd_kernels side
    s.container(360, 30, 400, 470, "box-outer", "amd_kernels")
    s.node(380, 60, 360, 40, "n-cream", ["category：amd_kernels.gemm（只做 re-export）"], rx=6)
    s.container(380, 120, 360, 220, "box-inner", "family：mxfp8_common（op entry）")
    s.node(400, 150, 180, 40, "n-key", ["prepare_mxfp8_linear()"], white=True)
    s.node(400, 220, 180, 40, "n-key", ["mxfp8_linear_blocker()"], white=True)
    s.node(400, 280, 180, 40, "n-key", ["mxfp8_linear()"], white=True)
    s.node(600, 150, 120, 50, "n-cream", ["Routes", "key → package"], rx=6)
    s.node(600, 220, 120, 50, "n-cream", ["Rows", "实测更快的行数"], rx=6)
    s.node(380, 380, 170, 50, "n-orange", ["mxfp8_n1792_k5120", "FlyDSL kernel"])
    s.node(570, 380, 170, 50, "n-orange", ["mxfp8_n4608_k5120", "FlyDSL kernel"])
    s.text(560, 460, "shape package：每个 Shape 一个 Kernel（共 23 个）", "c")
    s.edge("M300 160 H340 V170 H400", "e", "load", 306, 150)
    s.edge("M300 260 H340 V240 H400", "e-req", "call", 306, 250)
    s.edge("M490 260 V280", "e-alt1")
    s.text(498, 270, "None")
    s.edge("M465 320 V380", "e-alt1", "Routes[key]", 473, 360)
    s.edge("M580 170 H600", "e")
    s.edge("M580 240 H600", "e")

    # lifecycle
    s.container(790, 30, 190, 470, "box-dashed", "Kernel 的生命周期")
    s.node(810, 70, 150, 40, "n-blue", ["AITER 已有 Kernel"])
    s.node(810, 160, 150, 50, "n-yellow", ["amd-kernels", "按模型 Shape 调优"])
    s.node(810, 260, 150, 50, "n-blue", ["等价 Kernel", "合入 AITER"])
    s.node(810, 360, 150, 50, "n-cream", ["vLLM 改调 AITER", "删除暂存副本"], rx=6)
    s.edge("M885 110 V160", "e", "移植", 893, 135)
    s.edge("M885 210 V260", "e", "上游化", 893, 235)
    s.edge("M885 310 V360", "e")
    s.save("amd-kernels-layers.svg")


# --------------------------------------------------------------------------- 2. kernel shape chart

MLA_T = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768]
MLA_STOCK = [17.2, 18.7, 18.9, 20.7, 21.1, 21.5, 27.3, 28.3, 45.5, 53.6, 77.9]
MLA_AKR = [13.8, 14.3, 14.5, 14.6, 15.4, 15.7, 22.6, 24.1, 41.2, 45.0, 66.7]
GEMM_M = [16, 32, 64, 128, 192, 256, 384, 512, 768]
GEMM_STOCK = [7.01, 7.55, 8.73, 10.82, 12.57, 14.04, 15.88, 19.68, 20.71]
GEMM_AKR = [5.78, 6.85, 8.02, 9.97, 11.73, 13.17, 15.53, 18.23, 22.53]
RED, BLUE = "#cc0000", "#0066cc"


def axes(s, x0, y0, w, h, xlabel, ylabel):
    """Axes with draw.io arrowheads; (x0, y0) is the origin (bottom-left)."""
    s.edge(f"M{x0} {y0} H{x0 + w}", "e")
    s.edge(f"M{x0} {y0} V{y0 - h}", "e")
    s.text(x0 + w / 2, y0 + 44, xlabel, "c", raw=True)
    s.add(f'<text x="{x0 - 52}" y="{y0 - h / 2}" class="c" '
          f'transform="rotate(-90 {x0 - 52} {y0 - h / 2})">{ylabel}</text>')


def series(s, pts, color, hollow=None):
    hollow = hollow or set()
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    s.add(f'<path d="{d}" fill="none" stroke="{color}" style="stroke-width:1.5"/>')
    for i, (x, y) in enumerate(pts):
        fill = "#ffffff" if i in hollow else color
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{fill}" stroke="{color}" style="stroke-width:1.5"/>')


def line_panel(s, x0, y0, w, h, title, xs, stock, akr, ymax, ystep):
    s.text(x0 + w / 2, y0 - h - 30, title, "panel-title", raw=True)
    axes(s, x0, y0, w, h, "Token 行数 m（log2）", "单次调用延迟（µs）")
    lx = lambda v: x0 + 20 + (math.log2(v) - 4) / (math.log2(768) - 4) * (w - 50)
    ly = lambda v: y0 - v / ymax * (h - 20)
    for v in range(0, ymax + 1, ystep):
        s.add(f'<path d="M{x0 - 4} {ly(v):.1f} H{x0}" stroke="#000000" fill="none"/>')
        s.text(x0 - 8, ly(v), str(v), "", extra=' text-anchor="end"')
        if v:
            s.add(f'<path d="M{x0} {ly(v):.1f} H{x0 + w - 10}" stroke="#dddddd" stroke-dasharray="3 3" fill="none"/>')
    for v in xs:
        s.add(f'<path d="M{lx(v):.1f} {y0} V{y0 + 4}" stroke="#000000" fill="none"/>')
        s.text(lx(v), y0 + 16, str(v), "c")
    series(s, [(lx(a), ly(b)) for a, b in zip(xs, stock)], BLUE)
    series(s, [(lx(a), ly(b)) for a, b in zip(xs, akr)], RED)
    return lx, ly


def fig_kernel_shape():
    s = Svg(1000, 470)
    lx, ly = line_panel(s, 90, 380, 380, 300, "Sparse MLA Decode + MXFP8 输出", MLA_T, MLA_STOCK, MLA_AKR, 80, 20)
    s.edge(f"M{lx(64):.0f} {ly(42):.0f} V{ly(21.8):.0f}", "e", None)
    s.text(lx(16), ly(52), "64 行：20.7 → 14.6 µs", raw=True)
    s.text(lx(16), ly(46), "延迟降低 29%", raw=True)
    lx, ly = line_panel(s, 580, 380, 380, 300, "wq_a + wkv 融合投影（MXFP8 GEMM）", GEMM_M, GEMM_STOCK, GEMM_AKR, 25, 5)
    s.edge(f"M{lx(64):.0f} {ly(3.2):.0f} H{lx(16) + 6:.0f} V{ly(5.4):.0f}", "e")
    s.text(lx(64) + 6, ly(3.2), "16 行：7.01 → 5.78 µs", raw=True)
    s.edge(f"M{lx(512) - 30:.0f} {ly(24.5):.0f} H{lx(768) - 6:.0f} V{ly(23.0):.0f}", "e")
    s.text(lx(512) - 36, ly(24.5), "768 行：AITER 更快，交回原生路径", raw=True, extra=' text-anchor="end"')
    # legend
    s.add(f'<path d="M300 450 H340" stroke="{RED}" style="stroke-width:4"/>')
    s.text(350, 450, "amd-kernels FlyDSL Kernel")
    s.add(f'<path d="M560 450 H600" stroke="{BLUE}" style="stroke-width:4"/>')
    s.text(610, 450, "原生路径（AITER）")
    s.save("kernel-shape.svg")


# --------------------------------------------------------------------------- 3. route decision

def fig_route():
    s = Svg(960, 600)
    # load time
    s.container(20, 30, 420, 540, "box-dashed", "加载期（每个进程一次）", rx=0)
    s.node(60, 70, 340, 50, "n-sys", ["ROUTES.routes()", "enabled − disabled_routes − 缺 needs 的路由"], white=True)
    s.node(60, 170, 340, 50, "n-key", ["run_post_load()", "每个路由调用 prepare_&lt;op&gt;()"], white=True)
    s.node(60, 280, 340, 50, "n-cream", ["prepare 失败：ROUTES.fail(route)", "依赖它的路由一并关闭，打一次 Warning"], rx=6)
    s.node(60, 390, 340, 50, "n-purple", ["prefill_warmup", "编译 Prefill 才会用到的 Kernel 变体"])
    s.node(60, 490, 340, 40, "n-blue", ["CUDA Graph Capture"])
    s.edge("M230 120 V170", "e")
    s.edge("M230 220 V280", "e-alt2", "返回原因 / 抛异常", 240, 250)
    s.edge("M400 195 H420 V415 H400", "e-alt1", "handle", 414, 365)
    s.edge("M230 330 V390", "e")
    s.edge("M230 440 V490", "e")

    # per step
    s.container(480, 30, 460, 540, "box-dashed", "每一步（Capture 时定下分支）", rx=0)
    s.node(520, 70, 380, 40, "n-red", ['ROUTES.on(route) 且有 handle？'])
    s.node(520, 150, 380, 50, "n-red", ["decode_rows(m)：1 ≤ m ≤ 1024？", "m 是 Padding 后的静态行数"])
    s.node(520, 240, 380, 50, "n-red", ["集合通信路由（fused_ep8）：", "dp_max_tokens(m) ≤ 1024？"])
    s.node(520, 330, 380, 40, "n-red", ["&lt;op&gt;_blocker(...) 返回 None？"])
    s.node(520, 420, 170, 50, "n-key", ["amd_kernels op", "FlyDSL Kernel"], white=True)
    s.node(730, 420, 170, 50, "n-blue", ["原生路径", "AITER / Triton"])
    for y0, y1 in ((110, 150), (200, 240), (290, 330)):
        s.edge(f"M600 {y0} V{y1}", "e-alt1")
        s.text(610, (y0 + y1) / 2, "是")
    s.edge("M600 370 V420", "e-alt1")
    s.text(610, 395, "是")
    for y in (90, 175, 265, 350):
        s.edge(f"M900 {y} H920 V445 H900", "e-alt2")
    s.text(816, 395, "任一步为否", "", extra=' text-anchor="middle"')
    s.text(710, 530, "非集合通信路由跳过第三步", "c")
    s.save("amd-kernels-route.svg")


# --------------------------------------------------------------------------- 4. MiniMax routes

def route(s, x, y, w, name, does, needs=None):
    first = f'<tspan class="b">{esc(name)}</tspan>'
    if needs:
        first += f' · needs <tspan class="hl">{esc(needs)}</tspan>'
    s.node(x, y, w, 50, "n-yellow", [first, esc(does)])


def fig_minimax_routes():
    s = Svg(1040, 380)
    s.text(520, 24, "MiniMax-M3.1-Flash · TP4 · 10 条路由（#67850）", "panel-title", raw=True)
    groups = [
        (20, "Attention", [
            ("gemm", "稠密 MXFP8 Linear（qkv_proj、o_proj）", None),
            ("qkv", "QKV GEMM + Norm + RoPE + NVFP4 KV 写入", None),
            ("attention", "Sparse Attention 的 Decode 与 Prefill", None),
            ("indexer", "Top-16 Block 选择", "attention"),
        ]),
        (360, "MoE 与 Norm", [
            ("moe", "整个 MoE Block，一个 MXFP4 Kernel", None),
            ("norm", "TP4 All-Reduce + Residual Add + RMSNorm", "gemm, moe"),
            ("sp_prefill", "序列并行 Prefill，≥ 4096 Token", "gemm, moe"),
        ]),
        (700, "DSpark Draft 与采样", [
            ("draft", "Draft 的 Attention、Context K/V 与 Linear", None),
            ("sampling", "Logits 交换 + Markov Draft Steps", "draft"),
            ("top_p", "Top-p 链一次 Launch，≤ 64 行", None),
        ]),
    ]
    for x, title, routes in groups:
        s.container(x, 50, 320, 310, "box-outer", title)
        for i, (name, does, needs) in enumerate(routes):
            route(s, x + 20, 80 + i * 70, 280, name, does, needs)
    s.text(870, 300, "needs：前置路由关闭时本路由也关闭", "c")
    s.text(870, 325, "路由拒绝的调用都走原生 Kernel", "c")
    s.save("minimax-routes.svg")


# --------------------------------------------------------------------------- 5. AgentX

def fig_agentx():
    rows = [r for r in csv.DictReader(l for l in open(os.path.join(HERE, "minimax_agentx_ci.csv"), encoding="utf-8")
                                      if not l.startswith("#"))]
    s = Svg(1000, 560)
    x0, y0, w, h = 110, 490, 830, 430
    axes(s, x0, y0, w, h, "P90 Interactivity（tok/s/user）", "每 GPU 总吞吐（tok/s，log）")
    xmax = 700
    lx = lambda v: x0 + v / xmax * (w - 20)
    lo, hi = math.log10(5000), math.log10(160000)
    ly = lambda v: y0 - (math.log10(v) - lo) / (hi - lo) * (h - 20)
    for v in (5000, 10000, 20000, 50000, 100000):
        s.add(f'<path d="M{x0 - 4} {ly(v):.1f} H{x0}" stroke="#000000" fill="none"/>')
        s.text(x0 - 8, ly(v), f"{v // 1000}k", "", extra=' text-anchor="end"')
        if v > 5000:
            s.add(f'<path d="M{x0} {ly(v):.1f} H{x0 + w - 10}" stroke="#dddddd" stroke-dasharray="3 3" fill="none"/>')
    for v in range(0, 701, 100):
        s.add(f'<path d="M{lx(v):.1f} {y0} V{y0 + 4}" stroke="#000000" fill="none"/>')
        s.text(lx(v), y0 + 16, str(v), "c")
    for arm, color, dy in (("before", BLUE, 16), ("after", RED, -16)):
        pts = sorted(((float(r["p90_interactivity"]), float(r["total_tput_per_gpu"]), r["conc"])
                      for r in rows if r["arm"] == arm), key=lambda p: p[0])
        series(s, [(lx(x), ly(y)) for x, y, _ in pts], color)
        for x, y, c in pts:
            if arm == "after" and c == "2":  # c1 and c2 share one interactivity value
                continue
            t = "c1/c2" if arm == "after" and c == "1" else f"c{c}"
            s.add(f'<text x="{lx(x):.1f}" y="{ly(y) + dy:.1f}" class="c" style="fill:{color}">{t}</text>')
    s.add(f'<path d="M500 80 H540" stroke="{BLUE}" style="stroke-width:4"/>')
    s.text(550, 80, "Before：#4866，nightly-4fab5a07，无 amd-kernels")
    s.add(f'<path d="M500 106 H540" stroke="{RED}" style="stroke-width:4"/>')
    s.text(550, 106, "After：#5035，minimax-m31-flash-75bc8cf1，10 条路由全开")
    s.text(500, 132, "MI355X × 4（TP4），每个点一次 3600 s AgentX 运行")
    s.save("minimax-agentx.svg")


if __name__ == "__main__":
    fig_layers()
    fig_kernel_shape()
    fig_route()
    fig_minimax_routes()
    fig_agentx()
