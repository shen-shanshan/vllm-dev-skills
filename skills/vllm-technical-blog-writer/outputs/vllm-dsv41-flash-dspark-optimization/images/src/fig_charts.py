"""perf-microbench.svg and perf-profile-buckets.svg, in the same draw.io palette."""
from pathlib import Path

from drawio import Fig

OUT = Path(__file__).resolve().parents[1]
BEFORE = ("#f5f5f5", "#666666")
AFTER = ("#a20025", "#6f0000")


def legend(f, x, y):
    f.rect(x, y, 20, 14, None, fill=BEFORE[0], stroke=BEFORE[1])
    f.text(x + 28, y + 7, "优化前", cls=None, anchor="start")
    f.rect(x + 100, y, 20, 14, None, fill=AFTER[0], stroke=AFTER[1])
    f.text(x + 128, y + 7, "优化后", cls=None, anchor="start")


def microbench():
    # (label, condition, before us, after us), all MI355X
    rows = [("A：draft MoE 单层", "8 卡，每卡 160 token", 227.4, 96.5),
            ("B：一个 SWA group 的元数据", "132 行", 16.0, 5.3),
            ("C：3 层上下文 KV 插入", "130 行", 39.8, 8.4),
            ("D：最后一层 post-mix", "160 行", 41.44, 4.36)]
    f = Fig(860, 380)
    f.panel_title(430, 30, "单项微基准：每项单独计时（graph replay，耗时以优化前为 100%）")
    legend(f, 330, 55)
    full = 420
    for i, (name, cond, b, a) in enumerate(rows):
        y = 100 + i * 66
        f.text(250, y + 10, name, cls=None, anchor="end", bold=True)
        f.text(250, y + 32, cond, cls=None, anchor="end")
        f.rect(270, y, full, 20, None, fill=BEFORE[0], stroke=BEFORE[1])
        w = round(full * a / b)
        f.rect(270, y + 24, w, 20, None, fill=AFTER[0], stroke=AFTER[1])
        f.text(270 + full + 12, y + 10, f"{b:.1f} μs", cls=None, anchor="start")
        f.text(270 + w + 12, y + 34, f"{a:.1f} μs（{b / a:.1f}×）", cls=None, anchor="start", fill="#a20025")
    f.save(OUT / "perf-microbench.svg")


def profile_buckets():
    groups = [("A", "draft MoE", 607.3, 307.8), ("B", "draft 元数据", 156.6, 83.4),
              ("B", "target 元数据", 238.0, 135.2), ("C", "上下文 KV", 160.7, 95.9),
              ("D", "draft 末尾", 50.4, 17.6)]
    f = Fig(1000, 420)
    f.panel_title(500, 30, "合入后各部分每个 Decode Step 的耗时（μs，DEP8 c512，Torch Profiler）")
    legend(f, 400, 55)
    x0, y0, h = 120, 340, 240  # axis origin and plot height for 650 us
    scale = h / 650
    f.edge([(x0, y0), (940, y0)], "e-plain")
    f.edge([(x0, y0), (x0, y0 - h - 10)], "e-plain")
    for t in (0, 200, 400, 600):
        yy = y0 - t * scale
        f.edge([(x0 - 5, yy), (x0, yy)], "e-plain")
        f.text(x0 - 10, yy, str(t), cls=None, anchor="end")
    for i, (tag, name, b, a) in enumerate(groups):
        gx = 170 + i * 155
        for j, (v, col) in enumerate(((b, BEFORE), (a, AFTER))):
            bh = v * scale
            f.rect(gx + j * 50, y0 - bh, 44, bh, None, fill=col[0], stroke=col[1])
            f.text(gx + j * 50 + 22, y0 - bh - 10, f"{v:.0f}", fill="#a20025" if j else None)
        f.text(gx + 47, y0 + 20, f"{tag}：{name}")
        f.text(gx + 47, y0 + 40, f"{(a - b) / b * 100:+.0f}%", fill="#a20025")
    f.save(OUT / "perf-profile-buckets.svg")


if __name__ == "__main__":
    microbench()
    profile_buckets()
