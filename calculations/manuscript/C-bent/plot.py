"""Cross channel of B1 against the bending angle of acetylene, with the cyclooctyne triple bond."""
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

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    rows = json.loads((HERE / "bend-acetylene.json").read_text())
    angle = np.array([r["bend"] for r in rows])
    M = np.array([r["b1"] for r in rows])
    cross = (M[:, 0, 1] + M[:, 1, 0]) / 2
    slope = cross[1] / np.sin(np.deg2rad(angle[1])) ** 2
    fine = np.linspace(0, 40, 200)
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix",
                         "font.family": "STIXGeneral", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.3, 2.4), layout="constrained")
    ax.plot(fine, slope * np.sin(np.deg2rad(fine)) ** 2, color=MUTED, lw=1, ls="--",
            label=r"$\propto\sin^2\beta$, fixed at $5^\circ$")
    ax.plot(angle, cross, color="#257de0", marker="o", ms=4, lw=0, label="bent acetylene")
    path = HERE / "b1-cyclooctyne-cc-pvtz.json"
    if path.exists():
        d = json.loads(path.read_text())
        B = np.array(next(b["b1"] for b in d["bonds"] if (b["A"], b["B"]) == (4, 5)))
        bend = 180 - (155.07 + 153.09) / 2
        ax.plot([bend], [(B[0, 1] + B[1, 0]) / 2], color="#f47230", marker="D", ms=5, lw=0, label="cyclooctyne")
    ax.set(xlabel=r"bending angle $\beta$ (degrees)", ylabel=r"$B^{(1)}_{AB}(0,1)$", xlim=(-1, 41), ylim=(-0.002, None))
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"bend.{ext}", dpi=220)
    logging.info("cross %s\nreference %s", cross.round(4), (slope * np.sin(np.deg2rad(angle)) ** 2).round(4))
