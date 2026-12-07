"""Matplotlib style for vLLM official blog charts.

Usage from a chart script (kept in outputs/<slug>/src/):

    import sys; sys.path.insert(0, "<skill-dir>/scripts")
    import blog_plot as bp

    fig, ax = bp.figure()                      # or bp.figure(ncols=2)
    ax.plot(conc, new, **bp.series(0), label="vLLM v0.34.0")
    ax.plot(conc, old, **bp.series(1), label="vLLM v0.33.0")
    bp.baseline(ax, 1.0, "no speculation")
    bp.end_label(ax, conc[-1], new[-1], "1.18×")
    bp.finish(fig, ax, xlabel="Concurrent requests", ylabel="Output throughput (tokens/s)",
              title="Qwen2.5-7B · 1× H100")
    bp.save(fig, "outputs/<slug>/assets/figures/<stem>/throughput.png")

Run `python3 blog_plot.py --demo out.png` to render a sample chart.
Requires matplotlib (`pip install matplotlib` or `uv run --with matplotlib`).
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#16324b"
MUTED = "#52677a"
GRID = "#dde4ea"
# Series order: the subject of the post first (vLLM / new), then the baseline.
COLORS = ["#1685d6", "#e8673a", "#17a673", "#fdb515", "#71849a", "#8e5bd6"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

STYLE = {
    "font.family": "DejaVu Sans",  # bundled with matplotlib, renders the same everywhere
    "font.size": 13,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 15,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlecolor": TEXT,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linewidth": 2.4,
    "lines.markersize": 7,
}


def figure(ncols=1, nrows=1, width=None, height=4.4, **kw):
    """Create a figure with the blog style; 11 in wide by default (2200 px at dpi 200)."""
    plt.rcParams.update(STYLE)
    width = width or (11 if ncols > 1 else 9)
    return plt.subplots(nrows, ncols, figsize=(width, height * nrows), **kw)


def series(i, dashed=False):
    """Line kwargs for the i-th series: color, marker, white marker edge."""
    return dict(
        color=COLORS[i % len(COLORS)],
        marker=MARKERS[i % len(MARKERS)],
        markeredgecolor="white",
        markeredgewidth=1.2,
        linestyle="--" if dashed else "-",
    )


def bar_colors(n):
    return [COLORS[i % len(COLORS)] for i in range(n)]


def baseline(ax, y, label=None):
    """Dashed reference line (e.g. 1.0× = no speculation) with a small label."""
    ax.axhline(y, color="#8a9aa9", linestyle="--", linewidth=1.0, zorder=1)
    if label:
        ax.annotate(label, xy=(0.02, y), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", fontsize=11,
                    color=MUTED, va="bottom")


def end_label(ax, x, y, text, color=TEXT):
    """Value label to the right of the last point of a series."""
    ax.annotate(text, xy=(x, y), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=12, color=color)


def finish(fig, axes, xlabel=None, ylabel=None, title=None, legend="bottom"):
    """Labels, a shared legend below the plot (or 'best' inside), tight layout."""
    axs = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for ax in axs:
        if xlabel:
            ax.set_xlabel(xlabel)
    if ylabel:
        axs[0].set_ylabel(ylabel)
    if title and len(axs) == 1:
        axs[0].set_title(title, pad=12)
    handles, labels = axs[0].get_legend_handles_labels()
    if legend == "bottom" and handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        if handles:
            axs[0].legend(loc="best")
        fig.tight_layout()


def save(fig, path, dpi=200):
    """Save PNG (for the post and the social image); also an SVG when path ends in .svg."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _demo(path):
    conc = [1, 8, 32, 64]
    fig, axes = figure(ncols=2)
    for ax, title, a, b in [
        (axes[0], "Model A · 1× GPU", [1.40, 1.47, 1.30, 1.18], [1.35, 1.29, 1.22, 1.05]),
        (axes[1], "Model B · 1× GPU", [1.58, 1.59, 1.37, 1.21], [1.43, 1.37, 1.19, 1.01]),
    ]:
        ax.plot(conc, a, **series(0), label="New implementation")
        ax.plot(conc, b, **series(1), label="Previous implementation")
        baseline(ax, 1.0, "baseline")
        end_label(ax, conc[-1], a[-1], f"{a[-1]:.2f}×")
        end_label(ax, conc[-1], b[-1], f"{b[-1]:.2f}×")
        ax.set_xscale("log", base=2)
        ax.set_xticks(conc, [str(c) for c in conc])
        ax.set_title(title)
    finish(fig, axes, xlabel="Concurrent requests", ylabel="Speedup vs baseline")
    save(fig, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", metavar="OUT_PNG", help="render a sample chart")
    args = p.parse_args()
    if args.demo:
        _demo(args.demo)
        print(args.demo)
