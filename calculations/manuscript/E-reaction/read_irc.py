"""Extract the IRC geometries and energies of a Gaussian log into irc.xyz. python read_irc.py LOG

The reaction coordinate runs from the reactants (negative) through the TS (0) to the product (positive).
"""
import logging
import re
import sys
from pathlib import Path

import numpy as np

SYMBOL = {1: "H", 6: "C", 7: "N"}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    lines = Path(sys.argv[1]).read_text().splitlines()
    points, energy, geometry, s = [], None, None, 0.0
    for i, line in enumerate(lines):
        if "Input orientation:" in line:
            geometry = []
            for row in lines[i + 5:]:
                f = row.split()
                if len(f) != 6:
                    break
                geometry.append((SYMBOL[int(f[1])], *map(float, f[3:])))
        elif "SCF Done" in line:
            energy = float(line.split("=")[1].split()[0])
        elif m := re.search(r"Point Number:\s*(\d+)\s+Path Number:\s*(\d+)", line):
            points.append([int(m[2]), int(m[1]), energy, geometry, 0.0])
        elif "NET REACTION COORDINATE UP TO THIS POINT" in line:
            points[-1][4] = float(line.split("=")[1])
    # Path 1 leads to the reactants, path 2 to the product.
    frames = sorted(((-s if path == 1 else s, e, g) for path, _, e, g, s in points), key=lambda x: x[0])
    table = [list(map(float, r.split())) for r in lines if re.fullmatch(r"\s+\d+\s+-?0\.\d{5}\s+-?\d+\.\d{5}", r)]
    ts = max(e for _, e, _ in frames)
    ours = np.array([(e - ts, s) for s, e, _ in frames])
    theirs = np.array([(e, -s) for _, e, s in table])[::-1]
    assert ours.shape == theirs.shape and np.abs(ours - theirs).max() < 2e-5
    with open(Path(__file__).with_name("irc.xyz"), "w") as f:
        for s, e, g in frames:
            f.write(f"{len(g)}\ns={s:.5f} energy={e:.9f} B3LYP/6-31G* IEFPCM(water)\n")
            f.writelines(f"{a} {x:.6f} {y:.6f} {z:.6f}\n" for a, x, y, z in g)
    logging.info("%d points, s from %.3f to %.3f, TS index %d", len(frames), frames[0][0], frames[-1][0],
                 int(np.argmax([e for _, e, _ in frames])))
