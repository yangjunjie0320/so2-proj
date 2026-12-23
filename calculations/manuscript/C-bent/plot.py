"""Cross channel of B1 against the bending angle of acetylene, with the cyclooctyne triple bond."""
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plotstyle import NARROW, legend_above, plt, save, setup  # noqa: E402

if __name__ == "__main__":
    setup()
    rows = json.loads((HERE / "bend-acetylene.json").read_text())
    angle = np.array([r["bend"] for r in rows])
    M = np.array([r["b1"] for r in rows])
    cross = (M[:, 0, 1] + M[:, 1, 0]) / 2
    slope = cross[1] / np.sin(np.deg2rad(angle[1])) ** 2
    d = json.loads((HERE / "b1-cyclooctyne-cc-pvtz.json").read_text())
    B = np.array(next(b["b1"] for b in d["bonds"] if (b["A"], b["B"]) == (4, 5)))
    bend = 180 - (155.07 + 153.09) / 2

    fig, ax = plt.subplots(figsize=(NARROW, 3.4))
    fine = np.linspace(0, 42, 200)
    ax.plot(angle, cross, color="blue", ls="", ms=6, alpha=0.5, label="Acetylene")
    ax.plot(fine, slope * np.sin(np.deg2rad(fine)) ** 2, color="blue", marker="", label=r"$\propto\sin^2\beta$")
    ax.plot([bend], [(B[0, 1] + B[1, 0]) / 2], color="red", marker="^", ms=8, ls="", label="Cyclooctyne")
    ax.set(xlabel=r"$\beta$ (degrees)", ylabel=r"$B^{(1)}_{AB}(0,1)$", xlim=(-1, 42), ylim=(-0.002, 0.07))
    legend_above(fig, ax, 3, handletextpad=0.4, columnspacing=1.1, handlelength=1.6)
    save(fig, HERE / "bend")
    logging.info("cross %s\nreference %s", cross.round(4), (slope * np.sin(np.deg2rad(angle)) ** 2).round(4))
