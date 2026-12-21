#!/usr/bin/env python3
"""Draw the explanatory SVG figures of this tutorial (no third-party dependencies).

usage: python3 scripts/draw_figures.py   (writes ../images/fig_*.svg relative to this file)
Timelines are illustrative (not measured); the numeric examples are computed here.
"""
import os
from xml.sax.saxutils import escape

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
FONT = "Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, sans-serif"
C = dict(grey="#eceff1", grey2="#b0bec5", dark="#37474f", blue="#bbdefb", blue2="#1e88e5", orange="#ffe0b2",
         orange2="#ef6c00", green="#c8e6c9", green2="#2e7d32", red="#ffcdd2", red2="#c62828", purple="#e1bee7",
         purple2="#6a1b9a", yellow="#fff9c4", white="#ffffff")
KNUTH = 2654435769


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def rect(self, x, y, w, h, fill, stroke=None, rx=6, sw=1.5, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{rx}' fill='{fill}' "
                          f"stroke='{stroke or C['dark']}' stroke-width='{sw}'{d}/>")

    def text(self, x, y, s, size=14, anchor="middle", color=None, bold=False):
        for i, line in enumerate(str(s).split("\n")):
            self.items.append(f"<text x='{x}' y='{y + i * (size + 4)}' font-size='{size}' text-anchor='{anchor}' "
                              f"fill='{color or C['dark']}' font-family='{FONT}'"
                              f"{' font-weight=\"bold\"' if bold else ''}>{escape(line)}</text>")

    def box(self, x, y, w, h, s, fill, stroke=None, size=14, bold=False, color=None, dash=None):
        self.rect(x, y, w, h, fill, stroke, dash=dash)
        n = len(str(s).split("\n"))
        self.text(x + w / 2, y + h / 2 - (n - 1) * (size + 4) / 2 + size * 0.35, s, size, bold=bold, color=color)

    def arrow(self, x1, y1, x2, y2, color=None, sw=1.8, dash=None):
        color = color or C["dark"]
        mid = f"m{abs(hash((x1, y1, x2, y2, color))) % 10**8}"
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<defs><marker id='{mid}' markerWidth='10' markerHeight='8' refX='9' refY='4' "
                          f"orient='auto'><path d='M0,0 L10,4 L0,8 z' fill='{color}'/></marker></defs>"
                          f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='{sw}'{d} "
                          f"marker-end='url(#{mid})'/>")

    def line(self, x1, y1, x2, y2, color=None, sw=1.5, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.items.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color or C['dark']}' "
                          f"stroke-width='{sw}'{d}/>")

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        body = "\n".join(self.items)
        with open(os.path.join(OUT, name), "w") as f:
            f.write(f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                    f"viewBox='0 0 {self.w} {self.h}'><rect width='100%' height='100%' fill='white'/>\n{body}\n</svg>\n")
        print("wrote", name)


def fig_moe_router():
    s = Svg(900, 330)
    s.text(450, 28, "MoE 层：router 为每个 token 从 384 个专家里挑 6 个", 18, bold=True)
    s.box(20, 120, 120, 70, "token 的隐藏向量\nx [5120]", C["blue"])
    s.arrow(140, 155, 185, 155)
    s.box(185, 95, 220, 120, "router\n① 打分 GEMM：x·W^T → 384 个 logit\n② score = sqrt(softplus)\n③ 加 bias 取 top-6", C["orange"],
          C["orange2"], size=13)
    s.arrow(405, 155, 450, 155)
    picked = {5, 17, 40, 77, 101, 140}
    x0, y0 = 460, 70
    for i in range(16):
        for j in range(12):
            e = i * 12 + j
            if e >= 192:
                continue
            hit = e in picked
            s.rect(x0 + i * 26, y0 + j * 15, 22, 11, C["orange2"] if hit else C["grey"], C["grey2"] if not hit else
                   C["orange2"], rx=2, sw=1)
    s.text(668, 268, "384 个专家（图中只画了一半），橙色 = 被选中的 6 个", 13)
    s.text(668, 292, "输出：topk_ids [6]（专家编号）+ topk_weights [6]（权重）", 13, color=C["orange2"])
    s.text(450, 320, "DeepSeek-V4.1-Flash 主模型每层：384 专家选 6；DSpark draft 层：128 专家选 3", 13, color=C["dark"])
    s.save("fig_moe_router.svg")


def fig_ep_eplb():
    s = Svg(900, 360)
    s.text(450, 28, "专家并行（EP8）的负载不均，以及 EPLB 的解决办法", 18, bold=True)
    loads_a = [3, 3, 9, 3, 2, 3, 3, 3]
    loads_b = [4, 4, 4, 4, 4, 4, 4, 4]
    for k, (title, loads, x0) in enumerate((("没有 EPLB：热门专家所在的 GPU 2 成了瓶颈", loads_a, 30),
                                           ("有 EPLB：给热门专家加副本，分到空闲的 GPU", loads_b, 470))):
        s.text(x0 + 200, 60, title, 14, bold=True, color=C["red2"] if k == 0 else C["green2"])
        for g, v in enumerate(loads):
            x = x0 + g * 50
            h = v * 22
            hot = k == 0 and g == 2
            s.rect(x, 280 - h, 36, h, C["red"] if hot else (C["green"] if k else C["blue"]),
                   C["red2"] if hot else None, rx=3)
            s.text(x + 18, 300, f"GPU{g}", 12)
        s.line(x0 - 5, 280, x0 + 395, 280)
        if k == 0:
            s.text(x0 + 118, 75 + 0, "", 12)
            s.text(x0 + 200, 330, "每一步都要等最慢的 GPU 2 算完", 13, color=C["red2"])
        else:
            s.text(x0 + 200, 330, "热门专家 17 有 3 份副本，各 GPU 工作量接近", 13, color=C["green2"])
    s.text(450, 352, "柱高 = 这一步分到的 token 数（示意）", 12, color="#607d8b")
    s.save("fig_ep_eplb.svg")


def fig_mapping():
    s = Svg(940, 430)
    s.text(470, 28, "放置（placement）：把「逻辑专家 17」换成它的某一份「物理副本」", 18, bold=True)
    s.text(150, 66, "replica_count[E]（每个专家几份）", 14, bold=True)
    rows = [("16", "1"), ("17", "3"), ("18", "2")]
    for i, (e, r) in enumerate(rows):
        hl = e == "17"
        s.box(60, 80 + i * 34, 80, 30, f"专家 {e}", C["orange"] if hl else C["grey"], size=13)
        s.box(140, 80 + i * 34, 80, 30, r, C["orange"] if hl else C["white"], size=13, bold=hl)
    s.text(600, 66, "logical_to_physical_map[E, R+1]（每份副本在哪个物理 slot）", 14, bold=True)
    m = [("16", ["16", "-1", "-1", "…"]), ("17", ["20", "135", "260", "-1"]), ("18", ["21", "301", "-1", "…"])]
    for i, (e, cols) in enumerate(m):
        hl = e == "17"
        s.box(400, 80 + i * 34, 80, 30, f"专家 {e}", C["orange"] if hl else C["grey"], size=13)
        for j, v in enumerate(cols):
            s.box(480 + j * 80, 80 + i * 34, 80, 30, v, C["orange"] if hl and v != "-1" else C["white"], size=13)
    for j in range(4):
        s.text(520 + j * 80, 196, f"第 {j} 份", 12, color="#607d8b")
    s.text(600, 218, "slot 20 在 GPU0，slot 135 在 GPU2，slot 260 在 GPU5（每卡 49 个 slot）", 12, color="#607d8b")
    s.text(470, 258, "哪一行用哪一份？按 token 的行号 t 做哈希：slot = map[17][ hash(t) % 3 ]，hash(t) = (t × 2654435769) mod 2³²",
           14, bold=True, color=C["blue2"])
    hdr = ["行号 t", "hash(t)", "hash(t) % 3", "用第几份", "物理 slot", "去哪张卡"]
    xs = [70, 200, 370, 510, 640, 780]
    for x, h in zip(xs, hdr):
        s.text(x + (75 if x == 200 else 60), 292, h, 13, bold=True)
    gpu = {20: "GPU0", 135: "GPU2", 260: "GPU5"}
    slots = [20, 135, 260]
    for i, t in enumerate((1, 2, 3, 4)):
        h = (t * KNUTH) % 2**32
        k = h % 3
        vals = [str(t), f"{h:,}", str(k), f"第 {k} 份", str(slots[k]), gpu[slots[k]]]
        for x, v in zip(xs, vals):
            s.box(x, 302 + i * 28, 120 if x != 200 else 150, 26, v, C["white"] if i % 2 else C["grey"], size=12)
    s.save("fig_mapping.svg")


def fig_gpu_hierarchy():
    s = Svg(920, 360)
    s.text(460, 28, "GPU 的执行层级，以及这个 top-k kernel 怎么用它", 18, bold=True)
    s.rect(20, 50, 400, 290, C["grey"])
    s.text(220, 72, "MI355X：256 个 CU（计算单元）", 14, bold=True)
    for i in range(8):
        for j in range(6):
            used = i * 6 + j < 33
            s.rect(40 + i * 46, 86 + j * 36, 38, 28, C["orange"] if used else C["white"], rx=3, sw=1)
    s.text(220, 316, "图中 48 格代表 256 个 CU；橙色 ≈ 132 行时被占用的比例", 12)
    s.arrow(425, 190, 470, 190)
    s.rect(475, 50, 425, 290, C["white"])
    s.text(688, 72, "一个 workgroup = 1 个 wave = 64 个 lane", 14, bold=True)
    for k in range(64):
        x = 495 + (k % 16) * 24
        y = 90 + (k // 16) * 30
        s.box(x, y, 20, 22, str(k), C["blue"], size=9)
    s.text(688, 228, "64 个 lane 同时执行同一条指令（SIMD），各自有自己的寄存器", 13)
    s.text(688, 254, "这个 kernel：一个 token 交给一个 wave", 13, bold=True, color=C["orange2"])
    s.text(688, 278, "132 行 → 132 个 wave，256 个 CU 一次就能全部装下", 13)
    s.text(688, 302, "→ kernel 用时 ≈ 启动开销 + 一个 wave 从头到尾的时间", 13, color=C["red2"], bold=True)
    s.save("fig_gpu_hierarchy.svg")


def fig_wave_topk():
    s = Svg(940, 370)
    s.text(470, 28, "一个 wave 怎么选 top-6：每个 lane 管 6 个专家，每轮选出全 wave 最大的一个", 18, bold=True)
    lanes = [0, 1, 2, 3, "…", 63]
    x0 = 40
    for r, l in enumerate(lanes):
        y = 60 + r * 40
        s.box(x0, y, 80, 32, f"lane {l}", C["blue"], size=13)
        if l == "…":
            continue
        for i in range(6):
            e = l * 6 + i
            hl = (l == 2 and i == 5)
            s.box(x0 + 90 + i * 62, y, 58, 32, f"{e}", C["orange"] if hl else C["white"], C["orange2"] if hl else None,
                  size=12, bold=hl)
    s.text(x0 + 275, 316, "格子里是专家编号；lane l 负责专家 6l … 6l+5（bias 也按这个布局读进寄存器）", 12)
    s.text(x0 + 275, 336, "第 k 轮：① lane 内比出最大的（下标 bi） ② 跨 lane 比出全 wave 最大的 lane（win）", 12)
    s.text(x0 + 275, 356, "③ readlane：从 lane win 把「专家编号、权重……」读出来广播 ④ 存进 lane k ⑤ 把它划掉，进入下一轮", 12)
    s.arrow(510, 148, 600, 148, C["orange2"], 2.5)
    s.text(556, 138, "readlane", 13, color=C["orange2"], bold=True)
    s.box(605, 110, 300, 76, "本轮赢家：lane 2 的第 5 个 = 专家 17\nscore+bias 最大", C["orange"], C["orange2"], size=13)
    s.arrow(755, 186, 755, 226, C["orange2"], 2)
    s.box(605, 228, 300, 60, "结果放进 lane k（第 k 轮放 lane k）\n6 轮后：lane 0..5 各拿一个专家", C["yellow"], size=13)
    s.save("fig_wave_topk.svg")


def fig_latency():
    s = Svg(940, 380)
    s.text(470, 28, "访存延迟：独立的读可以「一起在路上」，有依赖的读只能「排队等」", 18, bold=True)
    s.text(470, 54, "（示意图，长度不代表实测时间）", 12, color="#607d8b")

    def bar(x, y, w, label, fill, stroke=None):
        s.box(x, y, w, 30, label, fill, stroke, size=12)

    s.text(30, 92, "独立的 3 次读：", 14, anchor="start", bold=True, color=C["green2"])
    for i, lab in enumerate(("读 partials", "读 bias", "读 rc[6 个]")):
        bar(170 + i * 12, 74 + i * 34, 300, lab + "（在路上）", C["green"])
    s.text(700, 112, "三次同时发出，\n总共只等 ≈ 一次往返", 13, color=C["green2"])
    s.text(30, 222, "有依赖的 2 次读：", 14, anchor="start", bold=True, color=C["red2"])
    bar(170, 204, 300, "读 rc[17]（在路上）", C["red"], C["red2"])
    bar(470, 204, 60, "取模", C["grey"])
    bar(530, 238, 300, "读 map[17][slot]（在路上）", C["red"], C["red2"])
    s.arrow(500, 234, 530, 252, C["red2"])
    s.text(470, 300, "第二次读的地址要用第一次读回来的数算出来，只能等第一次回来才能发出 → 等两次往返", 13, color=C["red2"])
    s.text(470, 330, "类比：网购时一次下单 3 件，3 件同时在路上；如果要等第 1 件到货才知道第 2 件买什么，就得等两轮快递", 13)
    s.text(470, 356, "GPU 上：buffer_load 发出后不阻塞，到用结果的地方才由 s_waitcnt 等待", 12, color="#607d8b")
    s.save("fig_latency.svg")


def fig_chain_before_after():
    s = Svg(960, 400)
    s.text(480, 28, "top-k 之后的关键路径：改前要等两次访存，改后只等一次", 18, bold=True)
    s.text(480, 52, "（示意图，长度不代表实测时间；实测改后每层少约 0.1 us）", 12, color="#607d8b")
    y1, y2 = 110, 270
    s.text(20, y1 - 14, "改前 d9bb8c7", 15, anchor="start", bold=True, color=C["red2"])
    s.box(20, y1, 180, 40, "入口：读 partials、bias", C["blue"], size=12)
    s.box(200, y1, 200, 40, "6 轮 argmax 选出专家", C["grey"], size=12)
    s.box(400, y1, 140, 40, "读 rc[id]（等）", C["red"], C["red2"], size=12)
    s.box(540, y1, 110, 40, "64 位取模", C["purple"], size=12)
    s.box(650, y1, 160, 40, "读 map + record（等）", C["red"], C["red2"], size=12)
    s.box(810, y1, 120, 40, "atomic、写出", C["grey"], size=12)
    s.text(20, y2 - 14, "改后 687afaa", 15, anchor="start", bold=True, color=C["green2"])
    s.box(20, y2, 180, 40, "入口：partials、bias、\nrc[6]、record（同时）", C["green"], C["green2"], size=11)
    s.box(200, y2, 220, 40, "6 轮 argmax（每轮多取一个 rc）", C["grey"], size=12)
    s.box(330, y2 + 46, 160, 34, "读 map（与最后一轮重叠）", C["yellow"], size=11)
    s.box(420, y2, 90, 40, "等 map", C["red"], C["red2"], size=12)
    s.box(510, y2, 120, 40, "atomic、写出", C["grey"], size=12)
    s.line(630, y2 + 20, 930, y2 + 20, C["green2"], 2, "6,4")
    s.text(780, y2 + 12, "省下的时间", 13, color=C["green2"], bold=True)
    s.text(480, 380, "A 去掉「读 rc[id]」这次往返；B 把取模变成 32 位；C 把 record 的读提前到入口", 13, bold=True)
    s.save("fig_chain_before_after.svg")


def fig_preload():
    s = Svg(940, 400)
    s.text(470, 28, "优化 A：副本数和 bias 一样「先全读进来，选中时再挑」", 18, bold=True)
    s.text(220, 64, "入口：lane 2 读进自己的 6 个 bias 和 6 个副本数", 14, bold=True)
    for i in range(6):
        e = 12 + i
        hl = i == 5
        s.box(40 + i * 62, 80, 58, 30, f"专家{e}", C["grey"], size=11)
        s.box(40 + i * 62, 112, 58, 28, f"b={0.1 * (i + 1):.1f}", C["orange"] if hl else C["white"], size=11)
        s.box(40 + i * 62, 142, 58, 28, f"rc={3 if e == 17 else (2 if e == 15 else 1)}",
              C["orange"] if hl else C["green"], size=11, bold=hl)
    s.text(10, 130, "bias", 12, anchor="start")
    s.text(10, 160, "rc", 12, anchor="start", color=C["green2"], bold=True)
    s.text(235, 194, "rc 表是 int64：6 个 × 8 字节 = 48 字节\n→ 3 次 16 字节的向量读，只用每个的低 32 位", 12)
    s.arrow(430, 140, 500, 140, C["orange2"], 2.2)
    s.box(505, 70, 410, 140, "第 k 轮选中 lane 2 的第 bi=5 个：\n① lane 内：bsel = bias[bi]，rsel = rc[bi]\n② readlane(rsel, win=2) → 3\n③ 存进 lane k：out_rc = 3\n（和取权重 w 是同一套动作）",
          C["orange"], C["orange2"], size=13)
    s.box(40, 240, 410, 120, "改前：选完以后才去显存查\nrc = load(replica_count[out_id])\n→ 地址依赖 out_id，只能等 top-k 结束", C["red"],
          C["red2"], size=13)
    s.box(505, 240, 410, 120, "改后：top-k 结束时 rc 已经在寄存器里\n只剩 load(map[out_id][slot]) 一次访存\n代价：每轮多 ~7 条指令、VGPR 63 → 68", C["green"],
          C["green2"], size=13)
    s.save("fig_preload.svg")


def fig_division():
    s = Svg(940, 360)
    s.text(470, 28, "优化 B：64 位取模 vs 32 位取模（GPU 没有整数除法指令）", 18, bold=True)
    s.box(30, 60, 260, 60, "改前：(int64) hash % (int64) rc", C["purple"], size=14, bold=True)
    s.arrow(160, 120, 160, 150)
    s.box(30, 150, 260, 50, "检查 rc 的高 32 位是否为 0\n（编译器自动插入的分支）", C["yellow"], size=12)
    s.arrow(100, 200, 70, 250, C["red2"])
    s.arrow(220, 200, 250, 250, C["green2"])
    s.box(10, 250, 150, 60, "64 位慢路径\n~110 条指令", C["red"], C["red2"], size=12, dash="6,4")
    s.box(180, 250, 150, 60, "32 位快路径\n~18 条指令", C["green"], C["green2"], size=12)
    s.text(85, 330, "rc < 2³¹，永远不走（被跳过）", 11, color=C["red2"])
    s.text(255, 330, "实际执行的路径", 11, color=C["green2"])
    s.box(400, 60, 510, 60, "改后：uint32 remainder(hash, rc)", C["green"], C["green2"], size=14, bold=True)
    s.text(655, 150, "为什么可以：hash = (t × 2654435769) mod 2³² < 2³²，且 0 < rc < 2³¹", 13)
    s.text(655, 175, "→ 32 位无符号数装得下，结果和 64 位完全一样", 13)
    s.text(655, 210, "为什么必须「无符号」：t=3 时 hash = 3,668,340,011（最高位是 1）", 13, color=C["red2"])
    s.text(655, 235, "当成有符号数是 −626,627,285，有符号取模得 −2（错）；无符号取模得 2（对）", 13, color=C["red2"])
    s.text(655, 275, "收益：去掉了分支判断、符号扩展和 64 位寄存器搬运", 13, bold=True)
    s.text(655, 300, "那 110 条指令本来就没执行，所以这一项的收益比看上去小", 13, color=C["orange2"])
    s.save("fig_division.svg")


def fig_atomic():
    s = Svg(940, 380)
    s.text(470, 28, "atomic：很多 wave 同时给同一个计数器 +1，只能排队一个一个加", 18, bold=True)
    for i in range(6):
        s.box(30, 60 + i * 46, 120, 36, f"wave（token {i * 37 + 3}）", C["blue"], size=12)
        s.arrow(150, 78 + i * 46, 360, 190, C["blue2"], 1.4)
    s.box(360, 160, 200, 60, "expert_load[slot 20]\n+= 1", C["orange"], C["orange2"], size=14, bold=True)
    s.text(460, 245, "这些 +1 在 L2 缓存里对同一地址串行执行", 13, color=C["red2"])
    s.box(600, 70, 320, 130, "为什么不能普通地「读-加-写」？\n两个 wave 同时读到 5，各自加 1 写回 6，\n就少计了一次。atomic 保证「读-加-写」\n不被打断，代价是同一地址要排队。",
          C["yellow"], size=12)
    s.box(600, 220, 320, 130, "行数越多，排队越长：\n132 行：792 次 +1，分到 392 个 slot\n1024 行：6144 次 +1，平均每个 slot ~16 次\ndraft 层 1024 行：3072 次，只有 136 个 slot\n→ 平均每个 slot ~23 次，更挤",
          C["red"], C["red2"], size=12)
    s.text(300, 360, "record 打开时才计数；kernel 要等所有 atomic 写完才算结束", 13)
    s.save("fig_atomic.svg")


def fig_cost_split():
    """Measured, 687afaa, top-6, us/layer: record off = mapping chain, record on - off = load atomics."""
    s = Svg(900, 380)
    s.text(450, 28, "改后每层 EPLB 开销拆成两部分（实测，top-6，us/层）", 18, bold=True)
    data = [("132 行", 0.32, 0.75), ("198 行", 0.44, 1.06), ("1024 行", 0.47, 4.73)]
    base, scale = 320, 52
    s.line(120, base, 820, base)
    for k in range(0, 6):
        y = base - k * scale
        s.line(115, y, 820, y, "#e0e0e0", 1)
        s.text(105, y + 5, str(k), 12, anchor="end")
    for i, (lab, off, on) in enumerate(data):
        x = 190 + i * 220
        s.rect(x, base - off * scale, 90, off * scale, C["blue"], C["blue2"], rx=0)
        s.rect(x, base - on * scale, 90, (on - off) * scale, C["red"], C["red2"], rx=0)
        s.text(x + 45, base + 20, lab, 13)
        s.text(x + 130, base - on * scale + 6, f"合计 {on:.2f}", 12, anchor="start", bold=True)
        s.text(x + 130, base - on * scale + 24, f"atomic {on - off:.2f}", 12, anchor="start", color=C["red2"])
        s.text(x + 130, base - on * scale + 42, f"映射 {off:.2f}", 12, anchor="start", color=C["blue2"])
    s.rect(130, 46, 16, 14, C["blue"], C["blue2"], rx=0)
    s.text(152, 58, "映射链（= record 关的开销）", 12, anchor="start")
    s.rect(130, 66, 16, 14, C["red"], C["red2"], rx=0)
    s.text(152, 78, "atomic 计数（= record 开 − record 关）", 12, anchor="start")
    s.text(450, 360, "本次三处优化只缩短了蓝色部分；红色的 atomic 基本没变（改前 0.41 / 0.61 / 4.10，差别在噪声内）", 13, color=C["dark"])
    s.save("fig_cost_split.svg")


if __name__ == "__main__":
    fig_moe_router()
    fig_ep_eplb()
    fig_mapping()
    fig_gpu_hierarchy()
    fig_wave_topk()
    fig_latency()
    fig_chain_before_after()
    fig_preload()
    fig_division()
    fig_atomic()
    fig_cost_split()
