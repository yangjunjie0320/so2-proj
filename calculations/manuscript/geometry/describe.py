"""C-C lengths and C-C-C angles of the optimized structures."""
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
for p in sorted(Path(__file__).parent.glob("*.xyz")):
    rows = [l.split() for l in p.read_text().splitlines()[2:]]
    X = np.array([[float(x) for x in r[1:4]] for r in rows])
    C = [i for i, r in enumerate(rows) if r[0] == "C"]
    near = {i: [j for j in C if j != i and np.linalg.norm(X[i] - X[j]) < 1.7] for i in C}
    bonds = [f"{i}-{j} {np.linalg.norm(X[i] - X[j]):.4f}" for i in C for j in near[i] if i < j]
    angles = []
    for i in C:
        for a, b in [(a, b) for a in near[i] for b in near[i] if a < b]:
            u, v = X[a] - X[i], X[b] - X[i]
            angles.append(f"{a}-{i}-{b} {np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))):.2f}")
    logging.info("%s\n  bonds %s\n  angles %s", p.stem, "; ".join(bonds), "; ".join(angles))
