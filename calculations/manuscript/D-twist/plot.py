"""Channels of B1 and B2 along the ethylene torsion, CASSCF(12,12)/cc-pVDZ."""
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plotstyle import CHANNELS, WIDE, label, legend_above, plt, save, setup  # noqa: E402


def channels(M):
    M = np.array(M)
    return M.sum(), M[0, 0], M[1, 1], M[0, 1] + M[1, 0]


if __name__ == "__main__":
    setup()
    rows = json.loads((HERE / "ethylene-cas12-forward.json").read_text())
    angle = [r["angle"] for r in rows]
    if angle != list(range(0, 91, 5)):
        raise ValueError(f"incomplete scan: {angle}")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, key, title in zip(axes, ("b1", "b2"), (r"(a) $B^{(1)}_{AB}$", r"(b) $B^{(2)}_{AB}$")):
        data = np.array([channels(r[key]) for r in rows])
        for k, (name, color) in enumerate(CHANNELS):
            ax.plot(angle, data[:, k], color=color, label=name, clip_on=False, zorder=3)
        label(ax, title)
        ax.set(xlabel="Torsion angle (degrees)", xlim=(0, 90), ylim=(-0.5, 2.5), xticks=range(0, 91, 15))
    axes[0].set_ylabel("Bond order")
    legend_above(fig, axes[0], 4)
    save(fig, HERE / "ethylene-torsion")
    r = rows[-1]
    logging.info("90 deg: B1 %s; B2 %s", np.round(channels(r["b1"]), 4), np.round(channels(r["b2"]), 4))
