"""Reference charts for the amd-kernels post, from published measurements.

    python3 src/plot_reference.py

kernel-shape.png: per-operator graph-replay latency on one MI355X, from the amd-kernels READMEs at
  Inferact/amd-kernels ce97074 (sparse_mla_decode_fp8kv_h64_d512_rot64, mxfp8_n1792_k5120).
dev-agentx-points.png: AgentX operating points of the earlier DEP8 development stack, from the
  description of vllm-project/vllm#69097 (one 3600 s run per point).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
import blog_plot as bp  # noqa: E402

OUT = os.path.join(HERE, "..", "assets", "figures", "2026-12-10-amd-kernels-vllm-mi355x")

# Sparse MLA decode + inverse RoPE + MXFP8 output: AITER Triton sparse_mla_fwd + cast/quant vs FlyDSL.
MLA_T = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768]
MLA_STOCK = [17.2, 18.7, 18.9, 20.7, 21.1, 21.5, 27.3, 28.3, 45.5, 53.6, 77.9]
MLA_AKR = [13.8, 14.3, 14.5, 14.6, 15.4, 15.7, 22.6, 24.1, 41.2, 45.0, 66.7]
# Fused wq_a + wkv MXFP8 GEMM (N 1792, K 5120): vLLM Triton quantizer + AITER 0.1.29 block-scaled GEMM vs FlyDSL.
GEMM_M = [16, 32, 64, 128, 192, 256, 384, 512, 768]
GEMM_STOCK = [7.01, 7.55, 8.73, 10.82, 12.57, 14.04, 15.88, 19.68, 20.71]
GEMM_AKR = [5.78, 6.85, 8.02, 9.97, 11.73, 13.17, 15.53, 18.23, 22.53]

# vllm-project/vllm#69097, AgentX, 8x MI355X, DEP8: concurrency, output tok/s/GPU, P90 interactivity, P90 TTFT (s).
DEV = [(256, 1414.6, 194.8, 3.66), (512, 2578.6, 96.0, 5.09), (1024, 3780.9, 29.4, 5.71)]


def kernel_shape():
    fig, axes = bp.figure(ncols=2, width=12, height=4.6)
    panels = [
        (axes[0], "Sparse MLA decode + MXFP8 output", MLA_T, MLA_AKR, MLA_STOCK,
         "AITER Triton sparse MLA + cast / quant", (64, "64 rows: 20.7 → 14.6 µs")),
        (axes[1], "Fused wq_a + wkv projection (MXFP8)", GEMM_M, GEMM_AKR, GEMM_STOCK,
         "Triton quantizer + AITER block-scaled GEMM", (768, "768 rows: stock path wins\n20.7 vs 22.5 µs")),
    ]
    for ax, title, x, akr, stock, stock_label, (at, note) in panels:
        ax.plot(x, akr, **bp.series(0), label="amd-kernels FlyDSL")
        ax.plot(x, stock, **bp.series(1), label="stock path")
        ax.set_xscale("log", base=2)
        ticks = [16, 32, 64, 128, 256, 512, 768]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        i = x.index(at)
        y = min(akr[i], stock[i]) if at == 768 else max(akr[i], stock[i])
        if at == 768:
            ax.annotate(note, xy=(at, y), xytext=(300, 4), textcoords="data", ha="left", fontsize=11,
                        color=bp.TEXT, arrowprops=dict(arrowstyle="-", color=bp.MUTED, lw=1))
            continue
        ax.annotate(note, xy=(at, y), xytext=(-12, 28), textcoords="offset points", ha="right", fontsize=11,
                    color=bp.TEXT, arrowprops=dict(arrowstyle="-", color=bp.MUTED, lw=1))
        ax.text(0.02, 0.97, f"stock: {stock_label}", transform=ax.transAxes, fontsize=10, color=bp.MUTED,
                va="top")
    bp.finish(fig, axes, xlabel="Token rows per call", ylabel="Latency (µs)")
    bp.save(fig, os.path.join(OUT, "kernel-shape.png"))


def dev_points():
    fig, ax = bp.figure(width=8, height=4.4)
    xs = [d[2] for d in DEV]
    ys = [d[1] for d in DEV]
    ax.plot(xs, ys, **bp.series(0, dashed=True))
    for c, y, x, ttft in DEV:
        off = {256: (0, -26), 512: (-10, -26), 1024: (12, 2)}[c]
        ax.annotate(f"c{c} · P90 TTFT {ttft:.2f} s", (x, y), xytext=off, textcoords="offset points",
                    fontsize=11, color=bp.TEXT, ha={256: "center", 512: "right", 1024: "left"}[c])
    ax.set_xlim(0, 230)
    ax.set_ylim(0, 4400)
    ax.yaxis.set_major_formatter(bp.plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    bp.finish(fig, ax, xlabel="P90 interactivity (tokens/s/user)", ylabel="Output tokens/s/GPU",
              title="DeepSeek-V4.1-Flash · AgentX · 8× MI355X · #69097 development stack",
              legend=None)
    bp.save(fig, os.path.join(OUT, "dev-agentx-points.png"))


if __name__ == "__main__":
    kernel_shape()
    dev_points()
    print(OUT)
