"""PBE0 one-electron channels at the optimized geometry: python one_electron.py FOLDER NAME [BASIS]"""
import sys

import numpy as np
from pyscf import gto

from common import analyze, analyze_occupied, log, read_xyz, reflection_odd, rks, save, setup_logging

PLANAR = ("ethylene", "benzene", "butadiene")
SINGLE = ("benzene", "cyclopropane", "cyclobutane", "cyclohexane")  # equivalent C-C bonds

if __name__ == "__main__":
    setup_logging()
    folder, name = sys.argv[1:3]
    basis = sys.argv[3] if len(sys.argv) > 3 else "cc-pvtz"
    mol = gto.M(atom=read_xyz(name), basis=basis, verbose=3)
    mf = rks(mol).run()
    assert mf.converged
    R = mol.atom_coords(unit="Angstrom")
    carbon = [i for i in range(mol.natm) if mol.atom_symbol(i) == "C"]
    pairs = [(i, j) for i in carbon for j in carbon if i < j and np.linalg.norm(R[i] - R[j]) < 1.7]
    if name in SINGLE:
        pairs = pairs[:1]
    if name == "cyclooctyne":  # the triple bond only; all eight bonds take about 40 min
        pairs = [min(pairs, key=lambda p: np.linalg.norm(R[p[0]] - R[p[1]]))]
    dm = mf.make_rdm1()
    data = dict(name=name, method="PBE0", basis=basis, energy=mf.e_tot, nao=mol.nao, bonds=[],
                lengths=[np.linalg.norm(R[i] - R[j]) for i, j in pairs], pairs=pairs)
    C = mf.mo_coeff[:, mf.mo_occ > 0]
    data["bonds"] = analyze_occupied(mol, C, pairs, grids=("GRID", "FINE"))
    data["mulliken"] = analyze(mol, dm, pairs, partition="mulliken")
    if name in PLANAR:
        data["odd"] = [reflection_odd(mol, C, A, B) for A, B in pairs]
        for p, M in zip(pairs, data["odd"]):
            log.info("%s out-of-plane total %.5f pp %.5f", p, M.sum(), M[1, 1])
    save(folder, f"b1-{name}-{basis}", data)
