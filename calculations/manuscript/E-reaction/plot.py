"""Channels of B1 of the reacting C-C bonds along the Diels-Alder IRC."""
import json
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED = "#191919", "#666666"
SERIES = [("total", INK, "-"), (r"$(0,0)$", "#257de0", "-"), (r"$(1,1)$", "#f47230", "-"),
          (r"$(0,1)+(1,0)$", "#00b894", "-")]
MARK = ["o", "s", "^", "D"]
PANELS = [("forming-CH2", r"(a) forming, C1–C$_\beta$"), ("diene-56", "(b) diene, C1–C2"),
          ("diene-45", "(c) diene, C2–C3"), ("forming-CHCN", r"(d) forming, C4–C$_\alpha$"),
          ("diene-34", "(e) diene, C3–C4"), ("dienophile", r"(f) dienophile, C$_\alpha$–C$_\beta$")]


def load():
    rows = sorted((r for p in HERE.glob("irc-*.json") for r in json.loads(p.read_text())), key=lambda r: r["s"])
    if [r["index"] for r in rows] != list(range(0, 91, 2)):
        raise ValueError(f"incomplete path: {[r['index'] for r in rows]}")
    return rows


def channels(M):
    M = np.array(M)
    return M.sum(), M[0, 0], M[1, 1], M[0, 1] + M[1, 0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    rows = load()
    s = np.array([r["s"] for r in rows])
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix",
                         "font.family": "STIXGeneral", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, (bond, title) in zip(axes.flat, PANELS):
        data = np.array([channels(r["bonds"][bond]["b1"]) for r in rows])
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.axvline(0, color=MUTED, lw=0.6, ls=":")
        for k, (label, color, style) in enumerate(SERIES):
            ax.plot(s, data[:, k], color=color, ls=style, marker=MARK[k], ms=3, markevery=(1, 4), lw=1.2, label=label)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(r"reaction coordinate (amu$^{1/2}$ bohr)", fontsize=8)
    fig.supylabel(r"$B^{(1)}_{AB}$", fontsize=8)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"diels-alder.{ext}", dpi=220)
    for name, i in (("reactants", 0), ("TS", int(np.argmin(np.abs(s)))), ("product", -1)):
        for bond, _ in PANELS:
            logging.info("%-9s %-13s total %.3f ss %.3f pp %.3f cross %.3f", name, bond,
                         *channels(rows[i]["bonds"][bond]["b1"]))

    def reach(y, value):
        k = np.where(np.diff(np.sign(y - value)))[0][0]
        return s[k] + (value - y[k]) * (s[k + 1] - s[k]) / (y[k + 1] - y[k])
    for bond, _ in PANELS:
        _, ss, pp, cross = np.array([channels(r["bonds"][bond]["b1"]) for r in rows]).T
        if bond.startswith("forming"):
            logging.info("%s: ss reaches half of its final value at s = %.2f", bond, reach(ss, ss[-1] / 2))
        else:
            logging.info("%s: pp completes half of its change at s = %.2f", bond, reach(pp, (pp[0] + pp[-1]) / 2))
        logging.info("%s: largest cross channel %.3f", bond, cross.max())
