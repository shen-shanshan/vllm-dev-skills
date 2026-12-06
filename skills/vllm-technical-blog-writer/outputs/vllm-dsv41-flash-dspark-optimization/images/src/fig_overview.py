"""dspark-principle.svg and draft-step-overview.svg."""
from pathlib import Path

from drawio import Fig

OUT = Path(__file__).resolve().parents[1]


def tokens(f, x, y, colors, size=20, gap=10):
    for i, (fill, stroke) in enumerate(colors):
        f.rect(x + i * (size + gap), y, size, size, None, fill=fill, stroke=stroke)


def dspark_principle():
    f = Fig(1000, 520)
    # target model
    f.container(20, 40, 220, 270, "Target 模型（40 层）")
    f.node(40, 70, 180, 40, "第 0 ~ 36 层", "n-model", white=True)
    for i, y in enumerate((140, 190, 240)):
        f.node(40, y, 180, 40, f"第 {37 + i} 层", "n-model", white=True)
    # aux hidden bus
    for y in (160, 210, 260):
        f.edge([(220, y), (260, y)], "e-plain")
    f.edge([(260, 160), (260, 260)], "e-plain")
    f.edge([(260, 210), (290, 210)], "e-req")
    # projection column
    f.node(290, 185, 180, 50, "拼接 aux hidden\n[T, 3 × 5120]", None, fill="url(#g-yellow)", stroke="#d6b656")
    f.edge([(380, 235), (380, 260)], "e-req")
    f.node(290, 260, 180, 50, "main_proj + main_norm\n15360 → 5120", "n-key", white=True)
    f.edge([(380, 310), (380, 340)], "e-req")
    f.node(290, 340, 180, 40, "main_x  [T, 5120]", None, fill="url(#g-red)", stroke="#b85450")
    f.edge([(380, 380), (380, 410)], "e-req")
    f.node(290, 410, 180, 50, "每层 wkv → 写入该层\nSWA KV Cache", "n-cyan")
    f.text(380, 478, "（上下文 KV 预计算）")

    # draft model
    f.container(510, 40, 470, 460, "DSpark Draft（3 层，每步一次前向）")
    tokens(f, 585, 75, [("#fff2cc", "#d6b656")] + [("#f5f5f5", "#666666")] * 4)
    f.text(660, 112, "anchor + 4 个 noise token")
    f.edge([(660, 125), (660, 140)], "e-req")
    f.node(570, 140, 180, 40, "embedding", "n-gray")
    f.edge([(660, 180), (660, 210)], "e-req")
    f.node(570, 210, 180, 50, "Draft 层 × 3\n非因果 SWA + MoE", "n-model", white=True)
    f.edge([(660, 260), (660, 290)], "e-req")
    f.node(570, 290, 180, 40, "mHC 收拢 + norm", "n-gray")
    f.edge([(660, 330), (660, 360)], "e-req")
    f.node(570, 360, 180, 40, "draft lm_head", "n-gray")
    f.edge([(750, 380), (790, 380)], "e-resp")
    f.node(790, 355, 170, 50, "Markov head\n顺序采样 5 步", "n-key", white=True)
    f.edge([(875, 405), (875, 440)], "e-resp")
    tokens(f, 800, 440, [("#e1d5e7", "#9673a6")] * 5)
    f.text(875, 478, "5 个 draft token")
    # context KV feeds the draft attention
    f.edge([(470, 435), (540, 435), (540, 235), (570, 235)], "e", "attention 读取", 476, 421)
    f.save(OUT / "dspark-principle.svg")


def draft_step_overview():
    f = Fig(1000, 400)
    # row 1: target verify
    f.container(20, 30, 960, 120, "Target verify（一次处理每个请求的 1 + 5 个 token）")
    f.node(40, 75, 200, 50, "target 元数据构建（eager）\n238 μs", "n-orange")
    f.tag(232, 75, "B")
    f.rect(280, 60, 400, 70, None, fill="none", stroke="#666666", dash=True)
    f.text(290, 70, "CUDA Graph", cls=None, anchor="start", size=12)
    f.node(300, 80, 360, 40, "40 层 decoder（14131 μs）", "n-model", white=True)
    f.node(720, 75, 240, 50, "lm_head + 拒绝采样（eager）", "n-gray")
    f.edge([(240, 100), (300, 100)], "e-req")
    f.edge([(660, 100), (720, 100)], "e-req")
    f.edge([(840, 125), (840, 190)], "e-req")
    # row 2: dspark draft
    f.container(20, 190, 960, 190, "DSpark draft（生成下一轮的 5 个 draft token）")
    f.node(40, 240, 160, 60, "draft 元数据构建\n（eager，3 个 group）\n157 μs", "n-orange")
    f.tag(192, 240, "B")
    f.rect(230, 220, 740, 130, None, fill="none", stroke="#666666", dash=True)
    f.text(240, 232, "CUDA Graph", cls=None, anchor="start")
    f.node(250, 250, 150, 60, "上下文 KV\n3 层 wkv + 插入\n161 μs", "n-cyan")
    f.tag(392, 250, "C")
    f.node(430, 250, 170, 60, "3 层 draft decoder\nattention + MoE\nMoE 607 μs", "n-model", white=True)
    f.tag(592, 250, "A")
    f.node(630, 250, 150, 60, "末尾 post-mix\n+ 收拢 + norm\n50 μs", "n-cyan")
    f.tag(772, 250, "D")
    f.node(810, 250, 140, 60, "draft lm_head\n+ Markov 采样", "n-gray")
    for x1, x2 in ((200, 250), (400, 430), (600, 630), (780, 810)):
        f.edge([(x1, 280), (x2, 280)], "e-req")
    f.text(500, 365, "draft 合计约 1711 μs / 每个 decode step（整步 GPU 工作量约 16425 μs）")
    f.save(OUT / "draft-step-overview.svg")


if __name__ == "__main__":
    dspark_principle()
    draft_step_overview()
