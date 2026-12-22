"""Cis bending of acetylene at fixed bond lengths, PBE0/cc-pVTZ: B1 channels against the angle."""
import sys
from pathlib import Path

import numpy as np
from pyscf import gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import analyze_occupied, log, read_xyz, rks, save, setup_logging  # noqa: E402

if __name__ == "__main__":
    setup_logging()
    atoms = read_xyz("acetylene")
    X = {s: [np.array(r) for t, r in atoms if t == s] for s in "CH"}
    cc = np.linalg.norm(X["C"][0] - X["C"][1])
    ch = min(np.linalg.norm(h - X["C"][0]) for h in X["H"])
    rows = []
    for bend in range(0, 41, 5):
        t = np.deg2rad(bend)
        mol = gto.M(atom=[("C", (0, 0, -cc / 2)), ("C", (0, 0, cc / 2)),
                          ("H", (ch * np.sin(t), 0, -cc / 2 - ch * np.cos(t))),
                          ("H", (ch * np.sin(t), 0, cc / 2 + ch * np.cos(t)))], basis="cc-pvtz", verbose=3)
        mf = rks(mol).run()
        assert mf.converged
        M = analyze_occupied(mol, mf.mo_coeff[:, mf.mo_occ > 0], [(0, 1)])[0]["b1"]
        log.info("bend %d total %.5f ss %.5f pp %.5f sp %.5f", bend, M.sum(), M[0, 0], M[1, 1], M[0, 1])
        rows.append(dict(bend=bend, energy=mf.e_tot, b1=M))
    save("C-bent", "bend-acetylene", rows)
