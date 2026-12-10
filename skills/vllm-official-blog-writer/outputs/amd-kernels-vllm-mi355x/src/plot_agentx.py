"""AgentX charts for the amd-kernels post: throughput per GPU vs. P90 interactivity,
amd_kernels routes on vs. off, one panel per model.

    python3 src/plot_agentx.py            # reads src/agentx_onoff.csv

Writes assets/figures/2026-12-10-amd-kernels-vllm-mi355x/agentx-onoff.png once every
row of the CSV has both numbers; until then it lists the missing points.
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
import blog_plot as bp  # noqa: E402

CSV = os.path.join(HERE, "agentx_onoff.csv")
OUT = os.path.join(HERE, "..", "assets", "figures", "2026-12-10-amd-kernels-vllm-mi355x", "agentx-onoff.png")
MODELS = [("DeepSeek-V4.1-Flash", "DEP8 · 8× MI355X"), ("Kimi-K3.1-Pro", "TP8/DCP8 · 8× MI355X"),
          ("MiniMax-M3.1-Flash", "TP4 · 4× MI355X")]


def main():
    rows = list(csv.DictReader(line for line in open(CSV) if not line.startswith("#")))
    missing = [r for r in rows if not r["p90_interactivity"] or not r["total_tput_per_gpu"]]
    if missing:
        print(f"{len(missing)} point(s) still empty, e.g. {missing[0]['model']} c{missing[0]['conc']} "
              f"routes {missing[0]['routes']}; no chart written")
        return 1
    fig, axes = bp.figure(ncols=3, width=15)
    for ax, (model, setup) in zip(axes, MODELS):
        for i, routes in enumerate(("on", "off")):
            pts = sorted((float(r["p90_interactivity"]), float(r["total_tput_per_gpu"]), r["conc"])
                         for r in rows if r["model"] == model and r["routes"] == routes)
            label = "amd_kernels routes on" if routes == "on" else "stock kernels (routes off)"
            ax.plot([p[0] for p in pts], [p[1] for p in pts], **bp.series(i), label=label)
            if routes == "on":
                for x, y, c in pts:
                    ax.annotate(f"c{c}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=10,
                                color=bp.MUTED)
        ax.set_title(f"{model} · {setup}")
    bp.finish(fig, axes, xlabel="P90 interactivity (tokens/s/user)", ylabel="Total tokens/s/GPU")
    bp.save(fig, OUT)
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
