#!/usr/bin/env python3
"""Generate the article's figures in the author's draw.io style.

    python3 gen_figures.py        # writes *.svg (and *.png when rsvg-convert exists) next to this file

The <defs>/<style> block is copied from the skill's assets/diagram-style-template.svg.
"""

import json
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
        offs = [(i - (len(lines) - 1) / 2) * 18 for i in range(len(lines))]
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

RED, BLUE, GREEN, GREY = "#cc0000", "#0066cc", "#60a917", "#999999"
DEC_FILL, DEC_STROKE = "#ffe6cc", "#d79b00"   # decode load
PRE_FILL, PRE_STROKE = "#dae8fc", "#6c8ebf"   # prefill load


def bar(s, x, y0, w, h, fill, stroke):
    """A bar standing on baseline y0."""
    s.add(f'<rect x="{x:.1f}" y="{y0 - h:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}"/>')


def hline(s, x1, x2, y, color="#000000", dash=None, width=1):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s.add(f'<path d="M{x1:.1f} {y:.1f} H{x2:.1f}" stroke="{color}" fill="none" style="stroke-width:{width}"{d}/>')


def vtext(s, x, y, t):
    s.add(f'<text x="{x}" y="{y}" class="c" transform="rotate(-90 {x} {y})">{t}</text>')


def legend(s, x, y, items):
    for i, (fill, stroke, label) in enumerate(items):
        s.add(f'<rect x="{x}" y="{y + i * 22 - 6}" width="14" height="12" fill="{fill}" stroke="{stroke}"/>')
        s.text(x + 22, y + i * 22, label, raw=True)


# --------------------------------------------------------------------------- 1. EPLB basics

def fig_eplb_basics():
    s = Svg(1000, 470)
    s.add('<rect x="20" y="40" width="120" height="40" fill="url(#g-red)" stroke="#b85450"/>')
    s.text(80, 60, "Token 行", "c")
    s.node(190, 30, 200, 60, "n-key", ["Router（Top-6）", "每个 Token 选 6 个逻辑专家"], white=True)
    s.node(440, 30, 240, 60, "n-sys", ["EPLB 映射：逻辑专家 → 物理副本", "热点专家有多个副本，轮流分摊"], white=True)
    s.node(730, 30, 250, 60, "n-green", ["8 × MI355X（DEP8）", "每卡每层 49 个槽位 = 392 / 8"])
    s.edge("M140 60 H190", "e-req")
    s.edge("M390 60 H440", "e-req")
    s.edge("M680 60 H730", "e-req")
    s.text(500, 118, "DeepSeek-V4.1-Flash：每层 384 个路由专家 + 8 个冗余副本（R=8），All-to-All 之后每张卡只算自己槽位上的专家", "c")

    # two bar panels: default placement vs EPLB placement (illustrative heights, measured ratios)
    def panel(x, title, loads, ratio, note):
        s.rect(x, 150, 460, 300, "panel", rx=20)
        s.text(x + 230, 172, title, "panel-title", raw=True)
        base, top = 400, 200
        mean = sum(loads) / len(loads)
        mx = max(loads)
        sc = (base - top) / 1.8
        for g, v in enumerate(loads):
            bx = x + 40 + g * 50
            hot = v == mx
            bar(s, bx, base, 34, v * sc, "#f8cecc" if hot else DEC_FILL, "#b85450" if hot else DEC_STROKE)
            s.text(bx + 17, base + 14, f"GPU{g}", "c")
        hline(s, x + 6, x + 440, base - mean * sc, BLUE, "4 3")
        s.text(x + 6, base - mean * sc + 12, "平均", extra=' style="fill:#0066cc"')
        hline(s, x + 30, x + 440, base - mx * sc, RED, "4 3")
        s.text(x + 440, base - mx * sc - 10, f"最忙卡 = 平均 × {ratio}", extra=' text-anchor="end" style="fill:#cc0000"')
        s.text(x + 230, 432, note, "c", raw=True)

    panel(20, "默认放置（R=0）", [1.0, 0.8, 1.67, 0.9, 1.1, 0.7, 0.95, 0.88], "1.67",
          "这一层所有 GPU 都要等 GPU2 算完")
    panel(520, "EPLB 放置（R=8）", [1.0, 1.07, 0.97, 1.02, 0.98, 1.03, 0.96, 0.97], "1.07",
          "热点专家加副本、重新装箱后各卡接近平均")
    s.text(500, 462, "柱高示意；1.67 / 1.07 为 AgentX c512 路由数据上 decode 步的离线回放值（每步最忙卡 / 平均）", "c")
    s.save("eplb-basics.svg")


# --------------------------------------------------------------------------- 2. dynamic EPLB loop in vLLM

def fig_eplb_loop():
    s = Svg(1000, 470)
    s.container(20, 30, 380, 420, "box-dashed", "每一步 forward（GPU）")
    s.node(50, 70, 320, 50, "n-key", ["MoE 层：按 EPLB 映射分发 Token", "顺带给每个物理槽位计数"], white=True)
    s.node(50, 170, 320, 50, "n-orange", ["expert_load_window", "[W 步, 层, 槽位]（环形缓冲）"])
    s.node(50, 270, 320, 50, "n-red", ['<tspan class="hl">expert_load_window_has_prefill</tspan>',
                                        "[W]：这一步有没有 prefill（lpt_2d 新增）"])
    s.node(50, 370, 320, 50, "n-cream", ['runner：<tspan class="hl">set_step_kind(has_prefill)</tspan>',
                                         "每步告诉 EPLB 这一步的类型"], rx=6)
    s.edge("M210 120 V170", "e")
    s.edge("M210 420 V440 H30 V295 H50", "e")
    s.edge("M210 270 V220", "e")

    s.container(440, 30, 540, 420, "box-outer", "每 I 步一次 rearrange()")
    s.node(470, 70, 480, 50, "n-blue", ["汇总窗口：总负载 + 其中有 prefill 的步的负载",
                                        '→ <tspan class="hl">PhasedEplbStats</tspan>（needs_prefill_load 的策略才汇总）'])
    s.node(470, 160, 480, 50, "n-key", ["policy.rebalance_experts(stats, old_map)",
                                         '"default"（只看总负载） / "lpt_2d"（decode、prefill 两个目标）'], white=True)
    s.node(470, 250, 480, 50, "n-cream", ["ROCm 同步路径：新放置改善不足 5% 就不迁移",
                                          '策略 <tspan class="hl">gates_itself</tspan> 时跳过（lpt_2d 自带 1% 门限）'], rx=6)
    s.node(470, 340, 230, 70, "n-purple", ["同步：阻塞推理", "一次搬完所有层"])
    s.node(720, 340, 230, 70, "n-purple", ["异步（默认）：", "CPU 子进程规划，", "后台逐层搬权重"])
    s.edge("M710 120 V160", "e-req")
    s.edge("M710 210 V250", "e-req")
    s.edge("M585 300 V340", "e-req")
    s.edge("M835 300 V340", "e-req")
    s.edge("M370 195 H440", "e", "W 步窗口", 380, 182)
    s.save("eplb-loop.svg")


# --------------------------------------------------------------------------- 3. analysis pipeline

def fig_pipeline():
    s = Svg(1000, 300)
    xs = [20, 270, 520, 770]
    row1 = [("① 采集按步路由", "AgentX c512，47,343 步", "× 40 层 × 384 专家"),
            ("② 两个计数器互验", "插件 vs 内置累计计数", "路由总数之比 1.0086"),
            ("③ 看数据", "步构成、热点分布", "漂移、warm-up 结构"),
            ("④ 离线仿真器", "按 vLLM 的 W / I 节奏", "回放每一步、算代价")]
    row2 = [("⑧ GPU 验证", "GSM8K、同步检查、显存", "→ AgentX 3600 s"),
            ("⑦ 实现放回仿真器", "vLLM 的 lpt_2d 直接回放", "结果与工具版一致"),
            ("⑥ 比较策略 / 门限", "默认、LPT-2D、只看 decode、", "增量迁移 × 多种门限"),
            ("⑤ 先复现 GPU 现象", "12-02 每次整层重排：", "仿真 16 次判断迁移 15 次")]
    for x, (a, b, c) in zip(xs, row1):
        s.node(x, 40, 210, 80, "n-blue" if not a.startswith("④") else "n-key", [a, b, c],
               white=a.startswith("④"), bold_first=True)
    for x, (a, b, c) in zip(xs, row2):
        s.node(x, 180, 210, 80, "n-green" if a[0] in "⑧⑦" else "n-yellow", [a, b, c], bold_first=True)
    for i in range(3):
        s.edge(f"M{xs[i] + 210} 80 H{xs[i + 1]}", "e-req")
        s.edge(f"M{xs[i + 1]} 220 H{xs[i] + 210}", "e-req")
    s.edge("M875 120 V180", "e-req")
    s.text(500, 285, "先确认数据和仿真可信，再相信仿真的结论；实现之后回到仿真器和 GPU 各验证一遍", "c")
    s.save("analysis-pipeline.svg")


# --------------------------------------------------------------------------- 4. decode vs prefill hot experts

def fig_decode_vs_prefill():
    data = json.load(open(os.path.join(HERE, "data", "decode_vs_prefill.json")))
    s = Svg(1000, 430)
    experts = {}
    for e, d, p in data["layer5_top_decode"][:5] + data["layer5_top_prefill"][:5]:
        experts[e] = (d, p)
    order = [e for e in experts if experts[e][0] > experts[e][1]] + [e for e in experts if experts[e][0] <= experts[e][1]]
    # left panel
    x0, y0, h = 80, 340, 260
    s.text(330, 40, "第 5 层：decode 步和带 prefill 的步，最热的专家不同", "panel-title", raw=True)
    s.edge(f"M{x0} {y0} H{x0 + 520}", "e")
    s.edge(f"M{x0} {y0} V{y0 - h - 10}", "e")
    vtext(s, x0 - 50, y0 - h / 2, "占本层路由的 %")
    ly = lambda v: y0 - v / 9 * h
    for v in range(0, 10, 2):
        hline(s, x0 - 4, x0, ly(v))
        s.text(x0 - 8, ly(v), str(v), extra=' text-anchor="end"')
    hline(s, x0, x0 + 510, ly(0.26), GREY, "3 3")
    s.text(x0 + 515, ly(0.26) - 10, "均匀 0.26%", extra=' text-anchor="end" style="fill:#666666"')
    for i, e in enumerate(order):
        d, p = experts[e]
        bx = x0 + 15 + i * 50
        bar(s, bx, y0, 18, d / 9 * h, DEC_FILL, DEC_STROKE)
        bar(s, bx + 18, y0, 18, p / 9 * h, PRE_FILL, PRE_STROKE)
        s.text(bx + 18, y0 + 14, f"E{e}", "c")
    s.text(x0 + 130, y0 + 40, "decode 步的热点", "c")
    s.text(x0 + 390, y0 + 40, "带 prefill 的步的热点", "c")
    s.add(f'<path d="M{x0 + 262} {y0 - 5} V{y0 + 45}" stroke="#666666" stroke-dasharray="3 3" fill="none"/>')
    legend(s, x0 + 330, 80, [(DEC_FILL, DEC_STROKE, "decode 步"), (PRE_FILL, PRE_STROKE, "带 prefill 的步")])
    # right panel: TVD per layer
    x1, w1 = 690, 280
    s.text(x1 + w1 / 2, 40, "40 层的分布差异", "panel-title", raw=True)
    s.edge(f"M{x1} {y0} H{x1 + w1}", "e")
    s.edge(f"M{x1} {y0} V{y0 - h - 10}", "e")
    for v in (0, 0.25, 0.5, 0.75):
        hline(s, x1 - 4, x1, y0 - v * h)
        s.text(x1 - 8, y0 - v * h, f"{v:g}", extra=' text-anchor="end"')
    for l, v in enumerate(data["tvd"]):
        bar(s, x1 + 5 + l * 6.8, y0, 5, v * h, "#e1d5e7", "#9673a6")
    for l in (0, 20, 39):
        s.text(x1 + 7.5 + l * 6.8, y0 + 14, str(l), "c")
    s.text(x1 + w1 / 2, y0 + 40, "层号", "c")
    s.text(x1 + w1 / 2, 80, "总变差距离 TVD：0 相同，1 完全不重叠", "c")
    s.text(x1 + w1 / 2, 100, "第 0～19 层平均 0.57，第 20～39 层 0.49", "c")
    s.text(500, 415, f"数据：AgentX c512 正式测量阶段，decode {data['steps'][0]:,} 步、带 prefill {data['steps'][1]:,} 步", "c")
    s.save("decode-vs-prefill.svg")


# --------------------------------------------------------------------------- 5. cold start

def fig_cold_start():
    s = Svg(900, 400)
    x0, y0, h = 110, 320, 240
    names = [("warm-up 全程", "（只有 1 步 decode）"), ("正式测量", "前 1 分钟"), ("正式测量", "前 2 分钟"), ("正式测量", "前 5 分钟")]
    vals = [1.530, 1.087, 1.076, 1.065]
    lo, hi = 1.0, 1.75
    ly = lambda v: y0 - (v - lo) / (hi - lo) * h
    s.text(450, 30, "用哪段数据拟合放置：decode 步每步最忙卡 / 平均（离线回放，越低越好）", "panel-title", raw=True)
    s.edge(f"M{x0} {y0} H{x0 + 700}", "e")
    s.edge(f"M{x0} {y0} V{y0 - h - 10}", "e")
    for v in (1.0, 1.2, 1.4, 1.6):
        hline(s, x0 - 4, x0, ly(v))
        s.text(x0 - 8, ly(v), f"{v:.1f}", extra=' text-anchor="end"')
    for i, ((a, b), v) in enumerate(zip(names, vals)):
        bx = x0 + 40 + i * 140
        bar(s, bx, y0, 70, y0 - ly(v), "#f8cecc" if i == 0 else "#d5e8d4", "#b85450" if i == 0 else "#82b366")
        s.text(bx + 35, ly(v) - 12, f"{v:.3f}", "c")
        s.text(bx + 35, y0 + 16, a, "c")
        s.text(bx + 35, y0 + 34, b, "c")
    hline(s, x0, x0 + 690, ly(1.669), GREY, "4 3")
    s.text(x0 + 690, ly(1.669) - 10, "默认顺序 1.669", extra=' text-anchor="end" style="fill:#666666"')
    hline(s, x0, x0 + 690, ly(1.072), BLUE, "4 3")
    s.text(x0 + 690, ly(1.072) - 10, "离线拟合的静态放置 1.072", extra=' text-anchor="end" style="fill:#0066cc"')
    s.text(450, 385, "LPT-2D、R=8，评估区间为正式测量第 5 分钟以后；warm-up 共 562 步，只有 1 步 decode", "c")
    s.save("cold-start.svg")


# --------------------------------------------------------------------------- 6. running example: two objectives

EX_D = [40, 30, 10, 8, 4, 4, 2, 2]
EX_P = [2, 4, 6, 8, 10, 30, 20, 20]
# Placements returned by vllm/distributed/eplb/policy/{default,lpt_2d}.py (main 979bef9d71) on EX_D / EX_P,
# 4 GPUs x 3 slots (data/running_example.py).
EX_DEFAULT = [[7, 3, 4], [0, 5, 6], [0, 1, 6], [5, 1, 2]]
EX_LPT = [[0, 2, 6], [0, 3, 7], [0, 1, 5], [1, 4, 5]]


def ex_loads(rows):
    flat = [e for r in rows for e in r]
    n = [flat.count(e) for e in range(8)]
    d = [sum(EX_D[e] / n[e] for e in r) for r in rows]
    p = [sum(EX_P[e] / n[e] for e in r) for r in rows]
    return d, p


def fig_two_objectives():
    s = Svg(1000, 560)
    # expert table
    s.text(20, 30, "8 个专家在一个窗口里的负载（decode、prefill 各自合计 100）；4 张 GPU，每卡 3 个槽位（12 = 8 + 4 个冗余）", raw=True)
    s.text(60, 62, "专家", "c")
    s.text(60, 88, "decode", "c")
    s.text(60, 114, "prefill", "c")
    for e in range(8):
        x = 110 + e * 70
        s.node(x, 50, 70, 24, "n-cream", [f"E{e}"])
        s.node(x, 76, 70, 24, "n-orange" if EX_D[e] >= 20 else "n-cream", [str(EX_D[e])])
        s.node(x, 102, 70, 24, "n-blue" if EX_P[e] >= 20 else "n-cream", [str(EX_P[e])])
    s.text(700, 76, "decode 热点：E0、E1", raw=True)
    s.text(700, 102, "prefill 热点：E5、E6、E7", raw=True)

    def panel(x, title, rows, foot1, foot2):
        s.rect(x, 150, 470, 390, "panel", rx=20)
        s.text(x + 235, 172, title, "panel-title", raw=True)
        d, p = ex_loads(rows)
        base, sc = 440, 3.0
        for g, r in enumerate(rows):
            gx = x + 30 + g * 110
            s.text(gx + 45, 200, f"GPU{g}", "c b")
            for i, e in enumerate(r):
                cls = "n-orange" if EX_D[e] >= 20 else ("n-blue" if EX_P[e] >= 20 else "n-cream")
                s.node(gx, 212 + i * 26, 90, 26, cls, [f"E{e}"])
            bar(s, gx + 6, base, 36, d[g] * sc, DEC_FILL, DEC_STROKE)
            bar(s, gx + 48, base, 36, p[g] * sc, PRE_FILL, PRE_STROKE)
            s.text(gx + 24, base - d[g] * sc - 10, f"{d[g]:.0f}", "c")
            s.text(gx + 66, base - p[g] * sc - 10, f"{p[g]:.0f}", "c")
            s.text(gx + 45, base + 16, f"合计 {d[g] + p[g]:.0f}", "c")
        hline(s, x + 20, x + 450, base, "#000000")
        dm, pm = max(d) / (sum(d) / 4), max(p) / (sum(p) / 4)
        s.text(x + 235, base + 44, foot1.format(dm=dm, pm=pm), "c", raw=True)
        s.text(x + 235, base + 66, foot2, "c", raw=True)

    panel(20, '"default"：只看总负载', EX_DEFAULT,
          '<tspan class="hl">decode 最忙卡 = 平均 × {dm:.2f}，prefill × {pm:.2f}</tspan>', "合计很均衡，但两类步各自都不均衡")
    panel(510, '"lpt_2d"：decode、prefill 两个目标', EX_LPT,
          "decode 最忙卡 = 平均 × {dm:.2f}，prefill × {pm:.2f}", "每张卡同时混搭 decode 热点和 prefill 热点")
    legend(s, 860, 40, [(DEC_FILL, DEC_STROKE, "decode 负载"), (PRE_FILL, PRE_STROKE, "prefill 负载")])
    s.save("two-objectives.svg")


# --------------------------------------------------------------------------- 7. lpt_2d per-rearrangement flow

def fig_lpt2d_flow():
    s = Svg(1000, 600)
    s.node(330, 20, 340, 50, "n-blue", ["PhasedEplbStats：每层的 decode 负载 D、prefill 负载 P",
                                        "各自归一化到 1，作为两个目标"])
    s.container(20, 100, 960, 330, "box-outer", "对每一层（40 层逐层处理）")
    s.node(300, 130, 400, 50, "n-red", ["当前放置下，两个目标中较差的最忙卡负载 × 卡数",
                                       '> <tspan class="hl">full_replan_imbalance</tspan>（1.3）？'])
    s.container(40, 220, 440, 190, "box-inner", "是：离均衡很远（如冷启动），从头规划")
    s.node(60, 250, 400, 40, "n-key", ["_plan_layer()：副本给「两目标峰值 / 副本数」最大的专家"], white=True)
    s.node(60, 300, 400, 40, "n-key", ["向量 LPT：副本依次放到「放进去后两目标取大最小」的卡"], white=True)
    s.node(60, 350, 400, 40, "n-cream", ["_match_gpus()：新旧 GPU 按重合最多对应，少搬一些"], rx=6)
    s.container(520, 220, 440, 190, "box-inner", "否：已接近均衡，增量调整")
    s.node(540, 250, 400, 50, "n-key", ['_improve_layer()：最多搬 <tspan class="hl">max_moved_replicas_per_layer</tspan>（8）个',
                                        "每步选让「各卡代价的 8 次方和」下降最多的操作"], white=True)
    s.node(540, 315, 195, 75, "n-cream", ["交换（swap）", "最忙卡的一个副本与", "别的卡互换，搬 2 个"], rx=6)
    s.node(745, 315, 195, 75, "n-cream", ["改副本（retarget）", "把一个冗余副本改成", "热点专家的新副本，搬 1 个"], rx=6)
    s.edge("M500 180 V200 H260 V220", "e-alt1")
    s.text(270, 190, "是")
    s.edge("M500 180 V200 H740 V220", "e-alt2")
    s.text(750, 190, "否")
    s.node(250, 450, 500, 40, "n-cream", ["preserve_intragpu_slots()：留在原卡的专家保持原槽位"], rx=6)
    s.node(200, 520, 600, 60, "n-red", ['全模型门限：把 decode、prefill 当成两组层叠起来算不均衡度',
                                        '下降不到 <tspan class="hl">min_improvement</tspan>（1%）就返回旧放置，不迁移'])
    s.edge("M260 410 V430 H500 V450", "e-req")
    s.edge("M740 410 V430 H500 V450", "e-req")
    s.edge("M500 70 V130", "e-req")
    s.edge("M500 490 V520", "e-req")
    s.save("lpt2d-flow.svg")


# --------------------------------------------------------------------------- 8. migration volume

def fig_migration():
    s = Svg(1000, 430)
    s.text(240, 30, "真实数据第 5 层：规划一次后，负载漂移到下一个窗口", "panel-title", raw=True)
    rows = [("① default 每次从头算", "1.225", "1.073", "339 / 392", "n-cream"),
            ("② LPT-2D 每次从头算", "1.000", "1.001", "312 / 392", "n-cream"),
            ("③ LPT-2D + 增量（≤ 8）", "1.004", "1.005", "8 / 392", "n-green")]
    heads = ["", "decode 最忙 / 平均", "prefill 最忙 / 平均", "跨卡搬动"]
    xs, ws = [20, 200, 330, 460], [180, 130, 130, 0]
    for i, hd in enumerate(heads[1:], 1):
        s.text(xs[i] + 65 if i < 3 else xs[i] + 0, 70, hd, "c" if i < 3 else "")
    for j, (name, d, p, mv, cls) in enumerate(rows):
        y = 90 + j * 60
        s.node(20, y, 180, 50, cls, [name])
        s.node(200, y, 130, 50, cls, [d])
        s.node(330, y, 130, 50, cls, [p])
        s.text(470, y + 25, mv, raw=True)
    s.text(240, 300, "②比①均衡得多，但两者都几乎整层重排；", "c")
    s.text(240, 322, "③均衡和②一样好，只搬 8 个副本", "c")
    # right: per-event moves, 40 layers, log scale
    x0, y0, h = 640, 340, 260
    s.text(800, 30, "收敛后每次迁移搬动的副本数（40 层，仿真）", "panel-title", raw=True)
    s.edge(f"M{x0} {y0} H{x0 + 340}", "e")
    s.edge(f"M{x0} {y0} V{y0 - h - 10}", "e")
    lg = lambda v: (math.log10(v) - 2) / (math.log10(20000) - 2) * h
    for v in (100, 1000, 10000):
        hline(s, x0 - 4, x0, y0 - lg(v))
        s.text(x0 - 8, y0 - lg(v), f"{v:,}", extra=' text-anchor="end"')
    vals = [("从头规划", 12491, "#f8cecc", "#b85450"), ("增量 B=4", 157, "#d5e8d4", "#82b366"),
            ("增量 B=8", 314, "#d5e8d4", "#82b366"), ("增量 B=16", 587, "#d5e8d4", "#82b366")]
    for i, (n, v, f, st) in enumerate(vals):
        bx = x0 + 20 + i * 80
        bar(s, bx, y0, 50, lg(v), f, st)
        s.text(bx + 25, y0 - lg(v) - 12, f"{v:,}", "c")
        s.text(bx + 25, y0 + 16, n, "c")
    s.text(810, 380, "GPU 实测（同步）：冷启动整体重排 12,066 个槽位 1.18 s，", "c")
    s.text(810, 400, "之后每次增量 316 个槽位 0.09 s", "c")
    s.save("migration-volume.svg")


# --------------------------------------------------------------------------- 9. simulation: policy matters

def fig_sim_policy():
    rows = [("不开 EPLB（默认顺序，R=0）", 55.57, 64.73),
            ("default，R=8", 18.08, 6.47),
            ("default，只用 prefill 负载", 39.11, 0.61),
            ("LPT 只看 decode", 0.36, 42.94),
            ("LPT-2D 每次从头规划，不设门限", 0.43, 0.52),
            ("LPT-2D 每次从头规划，2% 门限", 0.73, 0.45),
            ("lpt_2d（vLLM 实现回放）", 0.08, -0.24)]
    s = Svg(1000, 500)
    s.text(500, 26, "离线仿真：MoE 路由代价相对离线拟合的静态放置（越小越好；冷启动，R=8）", "panel-title", raw=True)
    x0, w = 300, 640
    lx = lambda v: x0 + v / 70 * w
    top = 60
    for i, (name, d, p) in enumerate(rows):
        y = top + i * 52
        s.text(x0 - 12, y + 18, name, extra=' text-anchor="end"')
        for k, (v, f, st) in enumerate(((d, DEC_FILL, DEC_STROKE), (p, PRE_FILL, PRE_STROKE))):
            yy = y + 4 + k * 16
            x = min(lx(0), lx(v))
            s.add(f'<rect x="{x:.1f}" y="{yy}" width="{abs(lx(v) - lx(0)):.1f}" height="14" fill="{f}" stroke="{st}"/>')
            s.text(max(lx(v), lx(0)) + 6, yy + 7, f"{v:+.1f}%")
    s.add(f'<path d="M{lx(0):.1f} {top - 6} V{top + 7 * 52}" stroke="#000000" fill="none"/>')
    for v in (0, 10, 20, 30, 40, 50, 60, 70):
        s.text(lx(v), top + 7 * 52 + 14, f"{v}%", "c")
    legend(s, 760, 300, [(DEC_FILL, DEC_STROKE, "decode 步"), (PRE_FILL, PRE_STROKE, "带 prefill 的步")])
    s.text(500, 485, "代价 = 正式测量阶段每步每层最忙卡的路由数之和；W=1000，default / 从头规划 I=3000，lpt_2d I=1000", "c")
    s.save("sim-policy.svg")


# --------------------------------------------------------------------------- 10. review fixes + #75078

def mini_bars(s, x, base, d, p, sc, label_fmt="{:g}"):
    for g in range(4):
        gx = x + g * 70
        bar(s, gx, base, 26, d[g] * sc, DEC_FILL, DEC_STROKE)
        bar(s, gx + 26, base, 26, p[g] * sc, PRE_FILL, PRE_STROKE)
        s.text(gx + 13, base - d[g] * sc - 9, label_fmt.format(d[g]), "c")
        s.text(gx + 39, base - p[g] * sc - 9, label_fmt.format(p[g]), "c")
        s.text(gx + 26, base + 14, f"GPU{g}", "c")
    hline(s, x - 5, x + 270, base)


def fig_review_fixes():
    s = Svg(1000, 520)
    # (a) full re-plan check
    s.rect(10, 40, 320, 470, "panel", rx=20)
    s.text(170, 24, "① 要不要从头规划", "panel-title", raw=True)
    mini_bars(s, 30, 200, [0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], 300)
    s.text(170, 240, "每卡代价 = 两目标取大：", "c")
    s.text(170, 260, "[0.4, 0.3, 0.3, 0.4]，均值 0.35", "c")
    s.node(30, 290, 280, 60, "n-red", ["修正前：max / mean = 1.14 &lt; 1.3", "→ 只做增量微调（漏判）"])
    s.node(30, 370, 280, 60, "n-green", ["修正后：max × 卡数 = 1.6 > 1.3", "→ 从头规划"])
    s.text(170, 460, "两类步的热点越错开，均值越大，", "c")
    s.text(170, 480, "max / mean 反而越小", "c")
    # (b) gate
    s.rect(340, 40, 320, 470, "panel", rx=20)
    s.text(500, 24, "② 新放置值不值得迁移", "panel-title", raw=True)
    s.text(500, 62, "旧放置", "c b")
    mini_bars(s, 360, 170, [400, 300, 200, 100], [100, 200, 300, 400], 0.22, "{:d}")
    s.text(500, 200, "新放置：两类步都是 [250] × 4", "c b")
    s.node(360, 220, 280, 60, "n-red", ["修正前（D + P 相加）：新旧都是 [500] × 4", "改善 0% → 丢弃新放置"])
    s.node(360, 300, 280, 60, "n-green", ["修正后（两阶段分开叠加）：", "Σmax 400 + 400 → 250 + 250"])
    s.text(500, 385, "decode 步和 prefill 步是分开的 forward，", "c")
    s.text(500, 405, "各等各的最忙卡，相加会让峰值互相抵消", "c")
    s.text(500, 440, "这一层实际快了 37.5%", "c b")
    # (c) #75078
    s.rect(670, 40, 320, 470, "panel", rx=20)
    s.text(830, 24, "③ #75078：有空位却放不下", "panel-title", raw=True)
    grid = [["E0", "E5", "E1", "E2"], ["E0", "E6", "E4", ""], ["E0", "E7", "E1", "E3"], ["E0", "E1", "E2", "E3"]]
    for g, r in enumerate(grid):
        s.text(715, 80 + g * 36, f"GPU{g}", "c")
        for i, e in enumerate(r):
            cls = "n-orange" if e == "E4" else ("n-cream" if e else "box-dashed")
            s.node(745 + i * 55, 66 + g * 36, 55, 28, cls, [e or "空"])
    s.text(830, 225, "待放：E4 的第 2 个副本", "c b")
    s.text(830, 247, "唯一的空位在 GPU1，但 GPU1 已有 E4", "c")
    s.node(690, 270, 280, 60, "n-red", ["修复前：best = -1，held[-1] 把它", "塞进 GPU3 → 5 个槽位，切分错位"])
    s.node(690, 350, 280, 60, "n-green", ["修复后（_relocate_for）：GPU3 的 E2", "挪到 GPU1，E4 放进 GPU3 腾出的槽位"])
    s.text(830, 440, "最忙卡 prefill 负载 0.50 → 0.281", "c")
    s.text(830, 460, "（均衡值 0.25）", "c")
    for i, (f, st, lab) in enumerate(((DEC_FILL, DEC_STROKE, "decode"), (PRE_FILL, PRE_STROKE, "prefill"))):
        s.add(f'<rect x="{80 + i * 110}" y="{52}" width="14" height="12" fill="{f}" stroke="{st}"/>')
        s.text(102 + i * 110, 58, lab)
    s.save("review-fixes.svg")


# --------------------------------------------------------------------------- 11. placement kernel

def chain(s, x, y, cls="n-cream"):
    labels = ["读 id", "读副本数", "读映射表", "原子加"]
    for i, l in enumerate(labels):
        s.node(x + i * 64, y, 56, 26, cls, [l])
        if i:
            s.edge(f"M{x + i * 64 - 8} {y + 13} H{x + i * 64}", "e")


def fig_place_kernel():
    s = Svg(1000, 470)
    # (a)
    s.rect(10, 40, 320, 360, "panel", rx=20)
    s.text(170, 24, "原 kernel：top-k 逐个串行", "panel-title", raw=True)
    for j, k in enumerate(["k = 0", "k = 1", "k = 2", "…", "k = 5"]):
        y = 70 + j * 56
        s.text(36, y + 13, k, "c")
        if k != "…":
            chain(s, 52, y)
    for j in range(4):
        s.edge(f"M300 {83 + j * 56} H312 V{118 + j * 56} H66 V{126 + j * 56}", "e-req")
    s.text(170, 360, "6 条访存依赖链首尾相接", "c")
    s.text(170, 380, "≈ 10.5～11.8 µs / 层", "c b")
    # (b)
    s.rect(340, 40, 320, 360, "panel", rx=20)
    s.text(500, 24, "#75188：一次处理 [BLOCK_M, TOPK] 块", "panel-title", raw=True)
    for j in range(6):
        chain(s, 384 + (5 - j) * 4, 90 + j * 34, "n-cream" if j < 5 else "n-blue")
    s.text(500, 320, "6 个路由的读和原子加同时发出，", "c")
    s.text(500, 340, "延迟约等于一条链", "c")
    s.text(500, 380, "≈ 3.4～3.6 µs / 层", "c b")
    # (c)
    s.rect(670, 40, 320, 360, "panel", rx=20)
    s.text(830, 24, "amd-kernels#52 + #75197：融进 router", "panel-title", raw=True)
    s.container(690, 60, 280, 230, "box-outer", "router_topk(eplb=...) 一个 kernel")
    s.node(710, 90, 240, 40, "n-key", ["sqrt-softplus 打分 + 选 Top-6"], white=True)
    s.node(710, 150, 240, 40, "n-cream", ["lane k 的寄存器里就是第 k 个专家 id"], rx=6)
    s.node(710, 210, 240, 50, "n-key", ["查映射表 → 写物理槽位 id", "原子加统计负载"], white=True)
    s.edge("M830 130 V150", "e-req")
    s.edge("M830 190 V210", "e-req")
    s.text(830, 320, "省掉一次 launch 和 id 的显存往返", "c")
    s.text(830, 380, "≈ 0.9～1.3 µs / 层", "c b")
    s.text(500, 430, "decode 时每个 rank 只有 132～198 行，BLOCK_M = 64 只有 2～4 个 program：算力几乎闲着，耗时由访存延迟决定", "c")
    s.text(500, 452, "耗时为 graph replay 下相对只跑 router 的增量（单卡 MI355X，40 层，统计负载开启）", "c")
    s.save("place-kernel.svg")


def fig_place_cost():
    s = Svg(900, 400)
    groups = [("132 行", [11.41, 3.39, 0.92]), ("198 行", [11.83, 3.58, 1.30]), ("1024 行", [12.83, 5.83, 4.81])]
    series_ = [("原放置 kernel", "#f5f5f5", "#666666"), ("#75188 向量化", PRE_FILL, PRE_STROKE),
               ("融进 router（amd-kernels#52 + #75197）", "#d5e8d4", "#82b366")]
    x0, y0, h = 90, 320, 250
    s.text(450, 26, "EPLB 放置的开销：router 之外每层多出的时间（µs）", "panel-title", raw=True)
    s.edge(f"M{x0} {y0} H{x0 + 560}", "e")
    s.edge(f"M{x0} {y0} V{y0 - h - 10}", "e")
    for v in (0, 4, 8, 12):
        hline(s, x0 - 4, x0, y0 - v / 14 * h)
        s.text(x0 - 8, y0 - v / 14 * h, str(v), extra=' text-anchor="end"')
    vtext(s, x0 - 45, y0 - h / 2, "µs / MoE 层")
    for gi, (name, vals) in enumerate(groups):
        gx = x0 + 30 + gi * 180
        for k, v in enumerate(vals):
            f, st = series_[k][1], series_[k][2]
            bar(s, gx + k * 45, y0, 40, v / 14 * h, f, st)
            s.text(gx + k * 45 + 20, y0 - v / 14 * h - 10, f"{v:.2f}", "c")
        s.text(gx + 67, y0 + 16, f"每 rank {name}", "c")
    legend(s, 670, 90, [(f, st, n) for n, f, st in series_[:2]])
    s.add(f'<rect x="670" y="128" width="14" height="12" fill="#d5e8d4" stroke="#82b366"/>')
    s.text(692, 134, "融进 router")
    s.text(692, 154, "（amd-kernels#52 + #75197）")
    s.text(450, 360, "router 本身：132 行 12.04 µs，198 行 11.14 µs，1024 行 21.34 µs；动态 EPLB 统计负载开启", "c")
    s.text(450, 382, "单卡 MI355X，CUDA graph replay，40 层真实 amd-kernels router", "c")
    s.save("place-cost.svg")


# --------------------------------------------------------------------------- 12. AgentX end to end

def fig_agentx():
    arms = [("E", "不开 EPLB", "（估算）", 349100, 116.3, "#f5f5f5", "#666666"),
            ("F", "default 异步", "+5% 门限*", 354550, 127.07, "#fff2cc", "#d6b656"),
            ("B", "lpt_2d", "同步", 355766, 128.29, "#d5e8d4", "#82b366"),
            ("C", "lpt_2d", "异步", 357459, 128.30, "#d5e8d4", "#82b366"),
            ("D", "lpt_2d 异步", "+draft R=8", 357356, 127.99, "#d5e8d4", "#82b366")]
    s = Svg(1050, 450)

    def panel(x0, title, idx, lo, hi, fmt, step):
        y0, h, w = 330, 240, 450
        s.text(x0 + w / 2, 30, title, "panel-title", raw=True)
        s.edge(f"M{x0} {y0} H{x0 + w}", "e")
        s.edge(f"M{x0} {y0} V{y0 - h - 10}", "e")
        ly = lambda v: y0 - (v - lo) / (hi - lo) * h
        v = lo
        while v <= hi + 1e-9:
            hline(s, x0 - 4, x0, ly(v))
            s.text(x0 - 8, ly(v), fmt(v), extra=' text-anchor="end"')
            v += step
        base = arms[0][idx]
        for i, a in enumerate(arms):
            bx = x0 + 15 + i * 88
            val = a[idx]
            bar(s, bx, y0, 56, y0 - ly(val), a[5], a[6])
            s.text(bx + 28, y0 - 14, a[0], "c b")
            lab = fmt(val) if idx == 3 else f"{val:.1f}"
            s.text(bx + 28, ly(val) - 22, lab, "c")
            s.text(bx + 28, ly(val) - 8, "基线" if i == 0 else f"{(val / base - 1) * 100:+.1f}%", "c")
            s.text(bx + 28, y0 + 16, a[1], "c")
            s.text(bx + 28, y0 + 34, a[2], "c")

    panel(70, "吞吐（tok/s/GPU）", 3, 340000, 360000, lambda v: f"{v / 1000:.0f}k", 5000)
    panel(580, "P90 交互（tok/s/user）", 4, 100, 130, lambda v: f"{v:.0f}", 5)
    s.text(525, 400, "DeepSeek-V4.1-Flash，DEP8，8 × MI355X，AgentX c512，3600 s，每组一次；R=8，W=1000，lpt_2d I=1000，default I=3000", "c")
    s.text(525, 425, "* F 组的异步 5% 门限只在测试分支上，未合入；E 组未实测，由此前同配置下「不开 EPLB / 静态放置」的实测比例推算", "c")
    s.save("agentx-e2e.svg")


if __name__ == "__main__":
    fig_eplb_basics()
    fig_eplb_loop()
    fig_pipeline()
    fig_decode_vs_prefill()
    fig_cold_start()
    fig_two_objectives()
    fig_lpt2d_flow()
    fig_migration()
    fig_sim_policy()
    fig_review_fixes()
    fig_place_kernel()
    fig_place_cost()
    fig_agentx()
