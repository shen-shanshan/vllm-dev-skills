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
    s = Svg(900, 520)
    # vLLM side
    s.container(20, 30, 300, 470, "box-outer", "vLLM（DeepSeek-V4.1 模型代码）")
    s.node(40, 60, 260, 40, "n-sys", ['ROUTES.on("dense_gemm")'], white=True)
    s.node(40, 140, 260, 50, "n-purple", ["加载期：akr_routes.mxfp8_linear()", "传入 fused_wqa_wkv 的权重"])
    s.node(40, 240, 260, 50, "n-key", ["调用点：_fused_wqa_wkv_gemm()", "akr_attn.dense_gemm()"], white=True)
    s.node(40, 420, 260, 50, "n-blue", ["vLLM 原有路径", "Triton 量化 + Block-scaled GEMM"])
    s.edge("M170 100 V140", "e")
    s.edge("M170 290 V420", "e-alt2", "blocker 返回原因", 180, 355)

    # amd_kernels side
    s.container(360, 30, 520, 470, "box-outer", "amd_kernels")
    s.node(380, 60, 480, 40, "n-cream", ["category：amd_kernels.gemm（只做 re-export）"], rx=6)
    s.container(380, 120, 480, 220, "box-inner", "family：mxfp8_common（op entry）")
    s.node(400, 150, 240, 40, "n-key", ["prepare_mxfp8_linear()"], white=True)
    s.node(400, 215, 240, 40, "n-key", ["Mxfp8Linear.blocker()"], white=True)
    s.node(400, 280, 240, 40, "n-key", ["Mxfp8Linear.__call__()"], white=True)
    s.node(660, 150, 180, 50, "n-cream", ["_SHAPE_HOSTS", "(N, K) → shape package"], rx=6)
    s.node(660, 215, 180, 50, "n-cream", ["_rows_blocker()", "host.covers(m)"], rx=6)
    s.node(380, 380, 230, 50, "n-orange", ["mxfp8_n1792_k5120", "fused wq_a + wkv"])
    s.node(630, 380, 230, 50, "n-orange", ["mxfp8_n6144_k2048 ...", "其他 (N, K)"])
    s.text(620, 460, "shape package：每个 Shape 一个目录（host.py + kernel.py 行表）", "c")
    s.edge("M300 165 H340 V170 H400", "e", "load", 306, 155)
    s.edge("M300 265 H340 V235 H400", "e-req", "call", 306, 255)
    s.edge("M520 255 V280", "e-alt1")
    s.text(528, 268, "None")
    s.edge("M495 320 V380", "e-alt1", "host.linear()", 503, 355)
    s.edge("M640 170 H660", "e")
    s.edge("M640 240 H660", "e")
    s.save("amd-kernels-layers.svg")


# --------------------------------------------------------------------------- 2. kernel shape chart

# amd-kernels ce97074 READMEs: attention/sparse_mla_decode_fp8kv_h64_d512_rot64, gemm/mxfp8_n1792_k5120
MLA_T = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768]
MLA_BASE = [17.2, 18.7, 18.9, 20.7, 21.1, 21.5, 27.3, 28.3, 45.5, 53.6, 77.9]
MLA_AKR = [13.8, 14.3, 14.5, 14.6, 15.4, 15.7, 22.6, 24.1, 41.2, 45.0, 66.7]
GEMM_M = [16, 32, 64, 128, 192, 256, 384, 512, 768]
GEMM_BASE = [7.01, 7.55, 8.73, 10.82, 12.57, 14.04, 15.88, 19.68, 20.71]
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


def line_panel(s, x0, y0, w, h, title, xs, base, akr, ymax, ystep, ticks=None):
    s.text(x0 + w / 2, y0 - h - 30, title, "panel-title", raw=True)
    axes(s, x0, y0, w, h, "Token 行数 m（log2）", "单次调用延迟（µs）")
    lo, hi = math.log2(xs[0]), math.log2(xs[-1])
    lx = lambda v: x0 + 20 + (math.log2(v) - lo) / (hi - lo) * (w - 50)
    ly = lambda v: y0 - v / ymax * (h - 20)
    for v in range(0, ymax + 1, ystep):
        s.add(f'<path d="M{x0 - 4} {ly(v):.1f} H{x0}" stroke="#000000" fill="none"/>')
        s.text(x0 - 8, ly(v), str(v), "", extra=' text-anchor="end"')
        if v:
            s.add(f'<path d="M{x0} {ly(v):.1f} H{x0 + w - 10}" stroke="#dddddd" stroke-dasharray="3 3" fill="none"/>')
    for v in ticks or xs:
        s.add(f'<path d="M{lx(v):.1f} {y0} V{y0 + 4}" stroke="#000000" fill="none"/>')
        s.text(lx(v), y0 + 16, str(v), "c")
    series(s, [(lx(a), ly(b)) for a, b in zip(xs, base)], BLUE)
    series(s, [(lx(a), ly(b)) for a, b in zip(xs, akr)], RED)
    return lx, ly


def fig_kernel_shape():
    s = Svg(1000, 470)
    ticks = [16, 32, 64, 128, 256, 512, 768]
    lx, ly = line_panel(s, 90, 380, 380, 300, "Sparse MLA Decode（sparse_mla 路由）", MLA_T, MLA_BASE, MLA_AKR,
                        80, 10, ticks=ticks)
    s.edge(f"M{lx(64) + 40:.0f} {ly(6):.0f} H{lx(64):.0f} V{ly(13):.0f}", "e")
    s.text(lx(64) + 46, ly(6), "64 行：20.7 → 14.6 µs", raw=True)
    lx, ly = line_panel(s, 580, 380, 380, 300, "fused wq_a + wkv GEMM（dense_gemm 路由）", GEMM_M, GEMM_BASE,
                        GEMM_AKR, 24, 4, ticks=ticks)
    s.edge(f"M{lx(16) + 40:.0f} {ly(2):.0f} H{lx(16):.0f} V{ly(5.2):.0f}", "e")
    s.text(lx(16) + 46, ly(2), "16 行：7.01 → 5.78 µs", raw=True)
    for m in (384, 768):
        s.add(f'<circle cx="{lx(m):.1f}" cy="{ly(GEMM_AKR[GEMM_M.index(m)]):.1f}" r="10" fill="none" '
              f'stroke="#666666" stroke-dasharray="3 3"/>')
    s.text(lx(300), ly(23.5), "384 / 768 行：Blocker 拒绝，", "c", raw=True)
    s.text(lx(300), ly(22), "交回 vLLM 原有路径", "c", raw=True)
    # legend
    s.add(f'<path d="M300 450 H340" stroke="{RED}" style="stroke-width:4"/>')
    s.text(350, 450, "amd-kernels FlyDSL Kernel")
    s.add(f'<path d="M560 450 H600" stroke="{BLUE}" style="stroke-width:4"/>')
    s.text(610, 450, "vLLM 原有路径")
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
    s.edge("M400 195 H420 V415 H400", "e-alt1")
    s.text(414, 365, "handle", "", extra=' text-anchor="end"')
    s.edge("M230 330 V390", "e")
    s.edge("M230 440 V490", "e")

    # per step
    s.container(480, 30, 460, 540, "box-dashed", "每一步（Capture 时定下分支）", rx=0)
    s.node(520, 70, 380, 40, "n-red", ['ROUTES.on(route) 且有 handle？'])
    s.node(520, 150, 380, 50, "n-red", ["decode_rows(m)：1 ≤ m ≤ 1024？", "m 是 Padding 后的静态行数"])
    s.node(520, 240, 380, 50, "n-red", ["集合通信路由（fused_ep8）：", "dp_max_tokens(m) ≤ 1024？"])
    s.node(520, 330, 380, 40, "n-red", ["&lt;op&gt;_blocker(...) 返回 None？"])
    s.node(520, 420, 170, 50, "n-key", ["amd_kernels op", "FlyDSL Kernel"], white=True)
    s.node(730, 420, 170, 50, "n-blue", ["vLLM 原有路径"])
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
    s.text(870, 325, "路由拒绝的调用都走 vLLM 原有路径", "c")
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


# --------------------------------------------------------------------------- 6. MFMA schedule

def chip(s, x, y, w, h, cls, label, white=False):
    s.rect(x, y, w, h, cls)
    s.text(x + w / 2, y + h / 2, label, "c" + (" w" if white else ""), raw=True)


def fig_mfma_schedule():
    s = Svg(1060, 520)
    # main loop
    s.container(20, 30, 680, 470, "box-outer", "GEMM 主循环（示意图，周期为实测值）")
    x0, lx = 140, 40

    def lanes(y):
        s.text(lx, y + 15, "Wave 发射")
        s.text(lx, y + 55, "矩阵单元")

    y = 110
    s.text(lx, y - 30, "改之前：两块 Panel Ping-pong，搬运全堆在块开头 · 62.3 cyc/MFMA", "b", raw=True)
    lanes(y)
    u, x = 30, x0
    for k in range(2):
        chip(s, x, y, 2 * u - 4, 30, "n-red", "vmcnt(0)")
        x += 2 * u
        for name in ("g2s", "g2s", "s2r", "s2r"):
            chip(s, x, y, u - 4, 30, "n-yellow", name)
            x += u
        chip(s, x - 6 * u, y + 40, 6 * u - 4, 30, "n-cream", "空转")
        if k == 0:
            chip(s, x, y, 6 * u - 4, 30, "n-blue", "6 × MFMA")
            chip(s, x, y + 40, 6 * u - 4, 30, "n-key", "满载", white=True)
            x += 6 * u
    y = 290
    s.text(lx, y - 30, "改之后：环形缓冲提前 3 步预取，每条 MFMA 后跟一条搬运 · 37.6 cyc/MFMA", "b", raw=True)
    lanes(y)
    step = 66
    for i in range(8):
        x = x0 + i * step
        chip(s, x, y, 40, 30, "n-blue", "MFMA")
        chip(s, x + 40, y, 22, 30, "n-yellow", "g" if i % 2 == 0 else "s")
        chip(s, x, y + 40, step - 4, 30, "n-key", "满载", white=True)
    s.text(lx, 420, "g2s / g = buffer_load（显存 → LDS），s2r / s = LDS read（LDS → 寄存器）")
    s.text(lx, 444, "一条 FP8 MFMA 占用矩阵单元 32 cycle，理论下限是 32 cyc/MFMA")
    s.text(lx, 468, "vmcnt 按发射顺序计数：等一条 load，就要把它之前发出的全部等完")

    # epilogue
    s.container(730, 30, 310, 470, "box-outer", "BF16 GEMM 尾部（Epilogue）")
    ex, ew = 750, 270
    mf = round(16713 / 20341 * ew)
    s.text(ex, 80, "改之前：20,341 cycle", "b", raw=True)
    s.text(ex, 102, "最后两个 K 步的 MFMA 全部算完，")
    s.text(ex, 122, "再写 48 个 Store，矩阵单元空转")
    chip(s, ex, 140, mf, 30, "n-key", "最后 2 个 K 步 · MFMA", white=True)
    chip(s, ex + mf + 2, 140, ew - mf - 2, 30, "n-yellow", "48")
    s.text(ex, 250, "改之后：16,940 cycle（-17%）", "b", raw=True)
    s.text(ex, 272, "每算完一个 16 行的块就立刻写出，")
    s.text(ex, 292, "45 个 Store 藏进 MFMA 下面")
    chip(s, ex, 310, mf, 30, "n-key", "最后 2 个 K 步 · MFMA", white=True)
    chip(s, ex + 30, 350, mf - 30, 30, "n-yellow", "45 个 Store")
    chip(s, ex + mf + 2, 350, 26, 30, "n-yellow", "3")
    s.text(ex, 444, "结果逐位一致")
    s.save("mfma-schedule.svg")


# --------------------------------------------------------------------------- 7. beginner figures

def fig_gpu_arch():
    s = Svg(1040, 560)
    s.container(20, 30, 620, 510, "box-outer", "MI355X GPU（gfx950）")
    s.container(40, 60, 580, 330, "box-inner", "XCD（共 8 个，图中只画 1 个）")
    s.container(60, 90, 380, 280, "box-dashed", "CU（每个 XCD 32 个，共 256 个）")
    for i in range(4):
        s.node(80 + i * 90, 120, 80, 50, "n-key", [f"SIMD {i}", "+ 矩阵单元"], white=True)
    s.node(80, 190, 350, 40, "n-cream", ["每个 SIMD 轮流执行若干个 Wave（64 个线程一组）"], rx=6)
    s.node(80, 250, 170, 40, "n-yellow", ["VGPR：每个线程私有"])
    s.node(260, 250, 170, 40, "n-yellow", ["SGPR：整个 Wave 共享"])
    s.node(80, 310, 170, 40, "n-green", ["LDS 160 KB（共享内存）"])
    s.node(260, 310, 170, 40, "n-green", ["L1 Cache 32 KB"])
    s.node(460, 150, 140, 60, "n-cyan", ["L2 Cache", "4 MB / XCD"])
    s.node(460, 250, 140, 60, "n-cream", ["其余 31 个 CU"], rx=6)
    s.node(40, 410, 580, 40, "n-cyan", ["Infinity Cache（MALL）256 MB，8 个 XCD 共享"])
    s.node(40, 470, 580, 50, "n-blue", ["HBM3E 显存 288 GB · 8 TB/s", "模型权重、KV Cache 都放在这里"])

    s.container(670, 30, 350, 510, "box-dashed", "离计算单元越近，越快也越小")
    s.node(700, 70, 290, 50, "n-key", ["矩阵单元（MFMA）", "只从寄存器读操作数"], white=True)
    ladder = [(160, "n-yellow", "寄存器：VGPR / SGPR"), (240, "n-green", "LDS / L1：每个 CU 一份"),
              (320, "n-cyan", "L2：每个 XCD 一份"), (400, "n-cyan", "Infinity Cache：全卡共享"),
              (480, "n-blue", "HBM 显存：容量最大，最慢")]
    for y, cls, label in ladder:
        s.node(700, y, 290, 40, cls, [label])
    s.edge("M845 160 V120", "e-resp")
    s.edge("M845 240 V200", "e-resp", "LDS read", 855, 220)
    s.edge("M845 320 V280", "e-resp", "buffer_load", 855, 300)
    s.edge("M845 400 V360", "e-resp")
    s.edge("M845 480 V440", "e-resp")
    s.save("gpu-arch.svg")


def fig_gemm_tiling():
    s = Svg(1040, 500)
    s.container(20, 30, 500, 450, "box-outer", "Y = X · Wᵀ 的分块")
    # W^T [K, N] on top, X [M, K] on the left, Y [M, N] bottom right
    s.rect(270, 70, 200, 160, "n-cream")
    s.text(370, 58, "Wᵀ：权重 [K, N]", "c", raw=True)
    s.rect(40, 250, 200, 140, "n-yellow")
    s.text(140, 404, "X：激活 [M, K]", "c", raw=True)
    s.rect(270, 250, 200, 140, "n-cream")
    s.text(370, 404, "Y：输出 [M, N]", "c", raw=True)
    # highlighted strips and the output tile
    s.rect(330, 70, 40, 160, "n-orange")
    s.rect(40, 290, 200, 30, "n-orange")
    s.rect(330, 290, 40, 30, "n-key")
    for i in range(1, 4):
        s.add(f'<path d="M{40 + i * 50} 290 V320" stroke="#d79b00" fill="none"/>')
        s.add(f'<path d="M330 {70 + i * 40} H370" stroke="#d79b00" fill="none"/>')
    for i in range(4):
        s.text(65 + i * 50, 305, f"K{i + 1}", "c")
        s.text(350, 90 + i * 40, f"K{i + 1}", "c")
    s.edge("M370 305 H400", "e")
    s.text(404, 305, "输出 Tile")
    s.text(40, 238, "M 行 = 这一步的 Token 数", raw=True)
    s.text(270, 440, "每个 Workgroup 算一块 Tile：沿 K 方向分 4 步，", "c", raw=True)
    s.text(270, 460, "每步取 X 的一小段和 Wᵀ 的一小段相乘、累加", "c", raw=True)

    s.container(550, 30, 470, 450, "box-outer", "一个 Workgroup 里的流水")
    s.node(590, 70, 200, 40, "n-blue", ["HBM：X、W 的一小段"])
    s.node(590, 160, 200, 40, "n-green", ["LDS"])
    s.node(590, 250, 200, 40, "n-yellow", ["寄存器（VGPR）"])
    s.node(590, 340, 200, 50, "n-key", ["MFMA", "累加到累加器寄存器"], white=True)
    s.edge("M690 110 V160", "e-req", "① buffer_load", 700, 135)
    s.edge("M690 200 V250", "e-req", "② LDS read", 700, 225)
    s.edge("M690 290 V340", "e-req", "③ MFMA", 700, 315)
    s.edge("M790 365 H820 V90 H790", "e", None)
    s.text(826, 230, "下一个 K 步", raw=True)
    s.text(826, 250, "（主循环）", raw=True)
    s.node(860, 340, 140, 50, "n-purple", ["Epilogue", "转 BF16 / 量化"])
    s.node(860, 70, 140, 40, "n-blue", ["HBM：写出 Y"])
    s.edge("M690 390 V420 H930 V390", "e", "K 步全部做完", 760, 410)
    s.edge("M930 340 V110", "e-resp", "④ Store", 940, 225)
    s.text(785, 455, "主循环反复做 ①②③，Epilogue 做 ④", "c", raw=True)
    s.save("gemm-tiling.svg")


def fig_waitcnt():
    s = Svg(1000, 400)
    s.container(20, 30, 470, 350, "box-outer", "vmcnt：按发射顺序计数")
    s.text(40, 66, "发射顺序 →")
    for i, (cls, label) in enumerate((("n-yellow", "① load A"), ("n-orange", "② store C"), ("n-yellow", "③ load B"))):
        chip(s, 40 + i * 140, 80, 120, 40, cls, label)
    s.edge("M40 140 H440", "e-req")
    s.text(240, 155, "要用 B：s_waitcnt vmcnt(0)，①②③ 都得回来", "c", raw=True)
    s.edge("M40 180 H160", "e-resp")
    s.text(170, 180, "要用 A：vmcnt(2) 就够了（最多还剩 2 条）", raw=True)
    s.node(40, 230, 430, 50, "n-cream", ["计数器只知道“还剩几条”，不知道“剩的是哪条”", "所以只能按顺序等：等 ③ 就得把 ①② 一起等完"], rx=6)
    s.node(40, 300, 430, 50, "n-cream", ["② 这条 Store 夹在中间，等 B 时也被它拖住", "调度时要把 Store 挪开，别挡在 Load 前面"], rx=6)

    s.container(520, 30, 460, 350, "box-outer", "lgkmcnt：s_load 会乱序返回")
    s.text(540, 66, "发射顺序 →")
    for i, (cls, label) in enumerate((("n-green", "① LDS read"), ("n-orange", "② s_load 参数"), ("n-green", "③ LDS read"))):
        chip(s, 540 + i * 140, 80, 120, 40, cls, label)
    s.edge("M540 140 H940", "e-req")
    s.text(740, 155, "② 可能比 ③ 更晚回来，按顺序数不准了", "c", raw=True)
    s.node(540, 230, 420, 50, "n-cream", ["只要还有 s_load 在路上，就只能写 lgkmcnt(0)", "所有 LDS read 都被一起卡住"], rx=6)
    s.node(540, 300, 420, 50, "n-cream", ["如果参数提前放进了 SGPR（Preload），", "Kernel 里就不需要这条 s_load"], rx=6)
    s.save("waitcnt.svg")


def fig_hazard_preload():
    s = Svg(1000, 420)
    s.container(20, 30, 470, 370, "box-outer", "Hazard：结果还没写回就去读")
    s.add('<path d="M400 70 V250" stroke="#666666" stroke-dasharray="4 4" fill="none"/>')
    s.text(400, 60, "MFMA 结果在这里才写回", "c", raw=True)
    s.text(40, 110, "间隔不够")
    chip(s, 120, 90, 100, 40, "n-blue", "MFMA")
    chip(s, 230, 90, 120, 40, "n-red", "读结果：旧值")
    s.text(40, 210, "间隔足够")
    chip(s, 120, 190, 100, 40, "n-blue", "MFMA")
    chip(s, 230, 190, 160, 40, "n-cream", "其他独立指令 / s_nop")
    chip(s, 410, 190, 60, 40, "n-green", "读结果")
    s.node(40, 280, 430, 50, "n-cream", ["硬件不会自动停下来等，间隔由编译器算好并补齐", "Inline Asm 里的指令编译器看不全，间隔要自己保证"], rx=6)

    s.container(520, 30, 460, 370, "box-outer", "参数 Preload：启动前把参数放进 SGPR")
    s.text(540, 110, "不 Preload")
    chip(s, 620, 90, 110, 40, "n-orange", "s_load 读参数")
    chip(s, 735, 90, 90, 40, "n-cream", "等访存")
    chip(s, 830, 90, 120, 40, "n-yellow", "加载数据")
    s.text(540, 170, "Preload")
    chip(s, 620, 150, 120, 40, "n-yellow", "加载数据")
    s.text(745, 170, "← 一启动就能发")
    s.text(540, 230, "User SGPR 最多 16 个（clamp_silu_mul_mxfp8_i2304 为例）：", raw=True)
    cls = ["box-inner"] * 2 + ["n-yellow"] * 6 + ["n-green"] * 3 + ["n-cream"] * 5
    for i, c in enumerate(cls):
        s.rect(540 + i * 26, 250, 20, 20, c)
    s.text(540, 300, "灰：其他用途（如 Kernarg 段指针）")
    s.text(540, 322, "黄：3 个 64 位指针，各占 2 个")
    s.text(540, 344, "绿：3 个 int32（行数 m、Stride、limit）")
    s.text(540, 366, "白：空闲；N、K 等写成编译期常量，不占 SGPR")
    s.save("hazard-preload.svg")


if __name__ == "__main__":
    fig_layers()
    fig_kernel_shape()
    fig_route()
    fig_minimax_routes()
    fig_agentx()
    fig_mfma_schedule()
    fig_gpu_arch()
    fig_gemm_tiling()
    fig_waitcnt()
    fig_hazard_preload()
