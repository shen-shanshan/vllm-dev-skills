"""c-context-kv.svg and d-post-mix.svg."""
from pathlib import Path

from drawio import Fig

OUT = Path(__file__).resolve().parents[1]


def c_context_kv():
    f = Fig(1000, 560)
    # before
    f.panel_title(245, 30, "优化前：每个 draft 层各算一遍（× 3）")
    f.rect(20, 50, 450, 490, "panel", rx=40)
    f.node(150, 70, 190, 40, "main_x  [n, 5120]", None, fill="url(#g-red)", stroke="#b85450")
    f.edge([(245, 110), (245, 140)], "e-req")
    f.container(50, 140, 390, 380, "draft 层 i（i = 0, 1, 2）", "box-inner")
    f.node(130, 170, 230, 50, "fused_wqa_wkv GEMM\n5120 → 1280 + 512", "n-key", white=True)
    f.edge([(190, 220), (190, 250), (130, 250), (130, 270)], "e")
    f.edge([(300, 220), (300, 250), (350, 250), (350, 270)], "e-req")
    f.node(70, 270, 120, 40, "q 1280：丢弃", "n-gray")
    f.node(270, 270, 150, 40, "kv 512 → kv_norm", "n-orange")
    f.node(70, 340, 150, 50, "dummy q（全 0）\n[n, 64, 512]", "n-red")
    f.edge([(145, 390), (145, 420), (230, 420), (230, 430)], "e")
    f.edge([(345, 310), (345, 420), (260, 420), (260, 430)], "e-req")
    f.node(120, 430, 250, 40, "Q+KV 融合 RoPE + 量化 + 插入", "n-key", white=True)
    f.edge([(245, 470), (245, 490)], "e-req")
    f.node(140, 490, 210, 24, "第 i 层 SWA KV Cache", "n-cyan")

    # after
    f.panel_title(745, 30, "优化后：一次 GEMM 算出 3 层的 KV")
    f.rect(520, 50, 460, 490, "panel", rx=40)
    f.node(655, 70, 190, 40, "main_x  [n, 5120]", None, fill="url(#g-red)", stroke="#b85450")
    f.edge([(750, 110), (750, 140)], "e-req")
    f.node(610, 140, 280, 50, "context_wkv_proj（一个 GEMM）\n5120 → 3 × 512", "n-key", white=True)
    f.edge([(750, 190), (750, 220)], "e-req")
    f.node(640, 220, 220, 40, "view + unbind → 3 份 kv", "n-orange")
    f.edge([(750, 260), (750, 290)], "e-req")
    f.container(560, 290, 380, 220, "draft 层 i（i = 0, 1, 2）", "box-inner")
    f.node(660, 320, 180, 40, "kv_norm", "n-orange")
    f.edge([(750, 360), (750, 390)], "e-req")
    f.node(610, 390, 280, 50, "只插入 KV：RoPE + 量化 + 插入\nfused_deepseek_v4_kv_rope_insert", "n-key", white=True)
    f.edge([(750, 440), (750, 470)], "e-req")
    f.node(645, 470, 210, 24, "第 i 层 SWA KV Cache", "n-cyan")
    f.save(OUT / "c-context-kv.svg")


def bar(f, x, y, w, label, fill, stroke, h=24):
    f.rect(x, y, w, h, None, fill=fill, stroke=stroke)
    f.text(x + w / 2, y + h / 2, label)


def d_post_mix():
    f = Fig(1000, 640)
    # what post-mix computes
    f.panel_title(500, 30, "post-mix 在算什么（每个 token，hc_mult = 4）")
    f.rect(20, 50, 960, 250, "panel", rx=40)
    for i in range(4):
        bar(f, 60, 80 + i * 34, 220, f"residual[{i}]  [5120]", "#d5e8d4", "#82b366")
    bar(f, 60, 230, 220, "x（最后一层的输出）[5120]", "#fff2cc", "#d6b656")
    # residual and x into the formula
    for i in range(4):
        f.edge([(280, 92 + i * 34), (310, 92 + i * 34)], "e-plain")
    f.edge([(310, 92), (310, 194)], "e-plain")
    f.edge([(310, 180), (520, 180)], "e-req")
    f.edge([(280, 242), (480, 242), (480, 205), (520, 205)], "e-req")
    # coefficients above the formula
    f.text(550, 115, "comb_res_mix [4, 4]", cls=None, anchor="end")
    for r in range(4):
        for c in range(4):
            f.rect(560 + c * 20, 75 + r * 20, 20, 20, None, fill="#e1d5e7", stroke="#9673a6")
    f.edge([(600, 155), (600, 160)], "e")
    f.text(720, 100, "post_mix [4]")
    for c in range(4):
        f.rect(680 + c * 20, 115, 20, 20, None, fill="#e1d5e7", stroke="#9673a6")
    f.edge([(720, 135), (720, 160)], "e")
    f.node(520, 160, 230, 60, "out[j] = Σᵢ comb[i][j] · residual[i]\n+ post[j] · x", "n-key", white=True)
    # formula into the 4 outputs
    f.edge([(750, 190), (770, 190)], "e-plain")
    f.edge([(770, 92), (770, 194)], "e-plain")
    for i in range(4):
        f.edge([(770, 92 + i * 34), (790, 92 + i * 34)], "e-resp")
        bar(f, 790, 80 + i * 34, 170, f"out[{i}]  [5120]", "#dae8fc", "#6c8ebf")
    # one column h
    f.rect(262, 76, 8, 182, None, fill="none", stroke="#cc0000")
    f.rect(942, 76, 8, 132, None, fill="none", stroke="#cc0000")
    f.text(500, 275, "同一个位置 h：读 4 个 residual + 1 个 x，算出 4 个 out，和其他位置无关", fill="#cc0000")

    # before / after
    f.panel_title(245, 330, "优化前：mhc_post_torch，6 个 kernel")
    f.rect(20, 350, 450, 270, "panel", rx=40)
    ops = ["① residual 转 fp32（拷贝）", "② x 转 fp32（拷贝）", "③ einsum：K = 4 的 fp32 GEMM",
           "④ post · x（乘）", "⑤ 两项相加", "⑥ 转回 bf16（拷贝）"]
    for i, s in enumerate(ops):
        f.node(60, 370 + i * 38, 240, 30, s, "n-key", white=True)
        f.edge([(300, 385 + i * 38), (340, 385 + i * 38)], "e")
    f.rect(340, 370, 100, 220, None, fill="#f5f5f5", stroke="#666666")
    f.text(390, 465, "显存")
    f.text(390, 490, "fp32 中间结果")
    f.text(390, 510, "来回读写")

    f.panel_title(745, 330, "优化后：MHCPostOp（AITER mhc_post），1 个 kernel")
    f.rect(520, 350, 460, 270, "panel", rx=40)
    f.node(600, 390, 300, 30, "读 bf16：4 个 residual + x", "n-red")
    f.edge([(750, 420), (750, 450)], "e-req")
    f.node(600, 450, 300, 40, "寄存器里用 fp32 算 4 个 out", "n-key", white=True)
    f.edge([(750, 490), (750, 520)], "e-resp")
    f.node(600, 520, 300, 30, "写 bf16：4 个 out", "n-blue")
    f.text(750, 580, "每个输入、输出在显存里只读写一次")
    f.save(OUT / "d-post-mix.svg")


if __name__ == "__main__":
    c_context_kv()
    d_post_mix()
