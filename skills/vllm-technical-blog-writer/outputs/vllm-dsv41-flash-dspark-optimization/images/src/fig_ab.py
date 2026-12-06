"""a-persistent-kernel.svg and b-ragged-two-launch.svg."""
from pathlib import Path

from drawio import Fig

OUT = Path(__file__).resolve().parents[1]


def a_persistent():
    f = Fig(1000, 600)
    # left panel: staged path
    f.panel_title(245, 30, "原来：4 个 kernel（MegaMoE compact 路径）")
    f.rect(20, 50, 450, 530, "panel", rx=40)
    steps = [("prepare", "路由整理 + dispatch"), ("stage1", "GEMM1 + SwiGLU"),
             ("stage2", "GEMM2 × 路由权重"), ("combine", "送回 token 所在卡并求和")]
    y = 90
    for i, (name, what) in enumerate(steps):
        f.text(70, y + 25, f"launch {i + 1}", cls=None, anchor="start")
        f.node(150, y, 260, 50, f"{name}\n{what}", "n-key", white=True)
        if i < 3:
            f.edge([(280, y + 50), (280, y + 120)], "e-req")
            f.rect(110, y + 70, 340, 30, None, fill="#ffffff", stroke="#666666", dash=True)
            f.text(280, y + 85, "kernel 边界：等最慢的 workgroup / rank")
        y += 120
    f.text(245, 555, "每次 launch 的固定开销 × 4，阶段之间不能重叠")

    # right panel: persistent kernel
    f.panel_title(745, 30, "现在：1 个持久化 kernel（fused EP8）")
    f.rect(520, 50, 460, 530, "panel", rx=40)
    f.text(750, 80, "一次 launch，256 个 workgroup 从头活到尾")
    f.node(590, 100, 320, 50, "① dispatch：量化成 MXFP8\n经 xGMI 写到专家所在的卡", "n-key", white=True)
    f.edge([(750, 150), (750, 170)], "e-req")
    f.node(620, 170, 260, 30, "等 8 张卡的到达标志", "n-cream", rx=6)
    f.edge([(750, 200), (750, 230)], "e-req")
    f.container(560, 230, 380, 120, "② 循环从原子计数队列领任务", dash=True)
    f.node(580, 280, 140, 50, "GEMM1 tile\n+ SwiGLU + 量化", "n-key", white=True)
    f.node(780, 280, 140, 50, "GEMM2 tile\n× 路由权重", "n-key", white=True)
    f.edge([(720, 305), (780, 305)], "e")
    f.text(750, 290, "行块就绪")
    f.edge([(845, 350), (845, 380)], "e-resp")
    f.node(620, 380, 300, 50, "③ GEMM2 结果经 xGMI 直接写回\ntoken 所在卡的收件箱", "n-out", white=True)
    f.edge([(770, 430), (770, 460)], "e-resp")
    f.node(640, 460, 260, 30, "等 8 张卡的完成计数", "n-cream", rx=6)
    f.edge([(770, 490), (770, 520)], "e-resp")
    f.node(620, 520, 300, 40, "④ combine：3 个 slot 固定顺序求和", "n-out", white=True)
    f.save(OUT / "a-persistent-kernel.svg")


def cells(f, x, y, vals, fill_ok="#ffe6cc", stroke_ok="#d79b00", size=40):
    for i, v in enumerate(vals):
        bad = v == "-1"
        f.rect(x + i * size, y, size, size, None, fill="#f5f5f5" if bad else fill_ok,
               stroke="#666666" if bad else stroke_ok)
        f.text(x + i * size + size / 2, y + size / 2, v, cls="c", fill="#999999" if bad else None)


def b_ragged():
    f = Fig(1000, 600)
    # dense form
    f.panel_title(220, 30, "稠密形式（窗口宽 4，−1 = 无效）")
    rows = [["10", "11", "20", "21"], ["36", "37", "38", "-1"], ["-1", "-1", "-1", "-1"]]
    lens = ["4", "3", "0"]
    names = ["token 0", "token 1", "补齐 token"]
    for r, (vals, ln, nm) in enumerate(zip(rows, lens, names)):
        y = 60 + r * 40
        f.text(110, y + 20, nm, cls=None, anchor="end")
        cells(f, 120, y, vals)
        f.rect(300, y, 40, 40, None, fill="#dae8fc", stroke="#6c8ebf")
        f.text(320, y + 20, ln)
    f.text(320, 200, "lens")
    f.text(200, 200, "indices [3, 4]")
    # arrow to ragged
    f.add('<polygon points="380,110 420,110 420,98 450,120 420,142 420,130 380,130" class="step-arrow"/>')
    f.text(415, 165, "去掉 −1")
    # ragged form
    f.panel_title(740, 30, "ragged（CSR）形式")
    f.text(500, 80, "indices", cls=None, anchor="end")
    cells(f, 510, 60, ["10", "11", "20", "21", "36", "37", "38"])
    f.text(500, 140, "indptr", cls=None, anchor="end")
    cells(f, 510, 120, ["0", "4", "7", "7"], fill_ok="#dae8fc", stroke_ok="#6c8ebf")
    f.text(740, 185, "第 r 行 = indices[indptr[r] : indptr[r + 1]]")

    # two launches
    f.panel_title(250, 240, "launch 1：_decode_swa_meta_kernel")
    f.rect(20, 260, 460, 300, "panel", rx=40)
    f.node(60, 300, 180, 50, "program 0\n（token 0、1）", "n-key", white=True)
    f.node(260, 300, 180, 50, "program 1\n（token 2）", "n-key", white=True)
    f.node(60, 390, 380, 50, "各自独立：写 is_valid、稠密 indices、lens\n并数出本行有效项个数", "n-cream", rx=6)
    f.edge([(150, 350), (150, 390)], "e")
    f.edge([(350, 350), (350, 390)], "e")
    f.edge([(250, 440), (250, 470)], "e")
    f.text(130, 490, "counts", cls=None, anchor="end")
    cells(f, 140, 470, ["4", "3", "0"], fill_ok="#d5e8d4", stroke_ok="#82b366")

    f.edge([(480, 410), (520, 410)], "e-req")
    f.text(500, 590, "两次 launch 之间的 kernel 边界 = 「所有 counts 都写好了」的全局同步")

    f.panel_title(750, 240, "launch 2：_decode_swa_ragged_kernel")
    f.rect(520, 260, 460, 300, "panel", rx=40)
    f.node(560, 300, 180, 50, "program 0\noffset = 0", "n-key", white=True)
    f.node(760, 300, 180, 50, "program 1\noffset = 4 + 3 = 7", "n-key", white=True)
    f.node(560, 390, 180, 70, "indptr[1..2] = 4, 7\n写 indices[0:7]", "n-cream", rx=6)
    f.node(760, 390, 180, 70, "indptr[3] = 7\n（本行没有有效项）", "n-cream", rx=6)
    f.edge([(650, 350), (650, 390)], "e")
    f.edge([(850, 350), (850, 390)], "e")
    f.text(750, 500, "每个 program 自己把前面所有行的 counts 加一遍")
    f.text(750, 525, "program 之间不需要互相等待")
    f.save(OUT / "b-ragged-two-launch.svg")


if __name__ == "__main__":
    a_persistent()
    b_ragged()
