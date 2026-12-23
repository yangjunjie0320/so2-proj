"""Figure style of the manuscript, following the figures of arXiv:2601.16379.

Computer Modern through LaTeX, closed frame with outward ticks, thin dashed grid in both
directions, frameless legend above the panels, panel labels inside the frame. Figures are
drawn larger than printed: WIDE for \\textwidth and NARROW for \\columnwidth.
"""
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDE, NARROW = 8.17, 4.92
# One color per channel in every figure; all series use circles.
CHANNELS = [("Total", "black"), (r"$(0,0)$", "blue"), (r"$(1,1)$", "red"), (r"$(0,1)+(1,0)$", "green")]


def setup():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 12, "axes.labelsize": 12, "legend.fontsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.linewidth": 0.8, "lines.linewidth": 1.5, "lines.marker": "o", "lines.markersize": 4,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#b0b0b0", "grid.linestyle": "--",
        "grid.linewidth": 0.5, "grid.alpha": 0.7,
        "legend.frameon": False, "legend.handlelength": 2.2, "legend.columnspacing": 2.2})


def label(ax, text):
    ax.text(0.04, 0.955, text, transform=ax.transAxes, ha="left", va="top")


def legend_above(fig, ax, ncols, **kw):
    """Horizontal legend above the panels, aligned with the left edge of the first one."""
    fig.canvas.draw()
    box = ax.get_position()
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=ncols, borderaxespad=0,
               bbox_to_anchor=(box.x0, box.y1 + 0.12 / fig.get_figheight()), **kw)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.05)
