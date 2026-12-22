"""Channels of B1 and B2 along the ethylene torsion, CASSCF(12,12)/cc-pVDZ."""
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
SERIES = [("total", INK, "o"), (r"$(0,0)$", "#257de0", "s"), (r"$(1,1)$", "#f47230", "^"),
          (r"$(0,1)+(1,0)$", "#00b894", "D")]


def channels(M):
    M = np.array(M)
    return M.sum(), M[0, 0], M[1, 1], M[0, 1] + M[1, 0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    rows = json.loads((HERE / "ethylene-cas12-forward.json").read_text())
    angle = [r["angle"] for r in rows]
    if angle != list(range(0, 91, 5)):
        raise ValueError(f"incomplete scan: {angle}")
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix",
                         "font.family": "STIXGeneral", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ("b1", "b2"), (r"(a) one-electron, $B^{(1)}_{AB}$", r"(b) two-electron, $B^{(2)}_{AB}$")):
        data = np.array([channels(r[key]) for r in rows])
        ax.axhline(0, color=MUTED, lw=0.5)
        for k, (label, color, marker) in enumerate(SERIES):
            ax.plot(angle, data[:, k], color=color, marker=marker, ms=3.5, lw=1.2, label=label)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set_xlabel("torsion angle (degrees)")
        ax.set_xticks(range(0, 91, 15))
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("bond order")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"ethylene-torsion.{ext}", dpi=220)
    r = rows[-1]
    logging.info("90 deg: B1 %s; B2 %s", np.round(channels(r["b1"]), 4), np.round(channels(r["b2"]), 4))
