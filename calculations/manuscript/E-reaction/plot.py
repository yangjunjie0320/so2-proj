"""Channels of B1 of the reacting C-C bonds along the Diels-Alder IRC."""
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plotstyle import CHANNELS, WIDE, label, legend_above, plt, save, setup  # noqa: E402

PANELS = [("forming-CH2", r"(a) C1--C$_\beta$"), ("diene-56", "(b) C1--C2"),
          ("diene-45", "(c) C2--C3"), ("forming-CHCN", r"(d) C4--C$_\alpha$"),
          ("diene-34", "(e) C3--C4"), ("dienophile", r"(f) C$_\alpha$--C$_\beta$")]


def load():
    rows = sorted((r for p in HERE.glob("irc-*.json") for r in json.loads(p.read_text())), key=lambda r: r["s"])
    if [r["index"] for r in rows] != list(range(0, 91, 2)):
        raise ValueError(f"incomplete path: {[r['index'] for r in rows]}")
    return rows


def channels(M):
    M = np.array(M)
    return M.sum(), M[0, 0], M[1, 1], M[0, 1] + M[1, 0]


if __name__ == "__main__":
    setup()
    rows = load()
    s = np.array([r["s"] for r in rows])
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 4.5), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.07))
    for ax, (bond, title) in zip(axes.flat, PANELS):
        data = np.array([channels(r["bonds"][bond]["b1"]) for r in rows])
        ax.axvline(0, color="black", lw=1, ls=":", marker="")
        for k, (name, color) in enumerate(CHANNELS):
            ax.plot(s, data[:, k], color=color, markevery=(1, 4), label=name, clip_on=False, zorder=3)
        label(ax, title)
        ax.set(xlim=(s[0], s[-1]), ylim=(-0.25, 2.5))
    for ax in axes[-1]:
        ax.set_xlabel(r"$s$ (amu$^{1/2}\,$bohr)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$B^{(1)}_{AB}$")
    legend_above(fig, axes[0, 0], 4)
    save(fig, HERE / "diels-alder")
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
