"""Rigid singlet ethylene torsion, CASSCF(n,n)/cc-pVDZ, B1 and B2.

python ethylene.py NACT {forward|reverse}. The CH2 group on the second carbon is
rotated about C-C from the optimized planar geometry; orbitals follow the scan.
"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FINE, GRID, log, read_xyz, save, setup_logging  # noqa: E402
from so2_proj import BondOrder  # noqa: E402


def planar():
    """Planar geometry in a frame with C-C along z and the plane xz, first CH2 at negative z."""
    atoms = read_xyz("ethylene")
    s = [a[0] for a in atoms]
    X = np.array([a[1] for a in atoms])
    c = [i for i in range(6) if s[i] == "C"]
    X -= X[c].mean(axis=0)
    ez = X[c[1]] / np.linalg.norm(X[c[1]])
    h = next(i for i in range(6) if s[i] == "H")
    ex = X[h] - (X[h] @ ez) * ez
    ex /= np.linalg.norm(ex)
    X = X @ np.array([ex, np.cross(ez, ex), ez]).T
    assert np.abs(X[:, 1]).max() < 1e-3
    X[:, 1] = 0
    return [(s[i], X[i]) for i in c] + [(s[i], X[i]) for i in range(6) if s[i] == "H"]


def molecule(angle):
    t = np.deg2rad(angle)
    atoms = [(s, (r[0] * np.cos(t), r[0] * np.sin(t), r[2]) if s == "H" and r[2] > 0 else tuple(r))
             for s, r in planar()]
    return gto.M(atom=atoms, basis="cc-pvdz", verbose=3, max_memory=20000)


def guess(mf, nact, angle):
    """Active orbitals maximizing the projection onto local MINAO targets."""
    mol = mf.mol
    ref = mol.copy()
    ref.basis = "minao"
    ref.build(False, False)
    t = np.deg2rad(angle)
    at = lambda s: ref.search_ao_label(s)[0]  # noqa: E731
    if nact == 12:
        T = np.eye(ref.nao)[:, [i for i, l in enumerate(ref.ao_labels(fmt=None)) if not (l[1] == "C" and l[2] == "1s")]]
    else:
        T = np.zeros((ref.nao, 4))
        T[at("0 C 2py"), 0] = 1
        T[at("1 C 2px"), 1], T[at("1 C 2py"), 1] = -np.sin(t), np.cos(t)
        for col, (a, sign) in enumerate(((0, 1), (1, -1)), 2):
            T[at(f"{a} C 2s"), col], T[at(f"{a} C 2pz"), col] = np.sqrt(1 / 3), sign * np.sqrt(2 / 3)
        T = T[:, :nact]
    b = gto.intor_cross("int1e_ovlp", mol, ref) @ T
    P = b @ np.linalg.solve(T.T @ ref.intor("int1e_ovlp") @ T, b.T)
    nocc, k = mol.nelectron // 2, nact // 2
    occ, vir = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    occ, vir = occ @ eigh(occ.T @ P @ occ)[1], vir @ eigh(vir.T @ P @ vir)[1]
    return np.column_stack((occ, vir[:, -k:], vir[:, :-k]))


def solve(mf, nact, mo):
    mc = mcscf.CASSCF(mf, nact, nact)
    mc.fcisolver = fci.direct_spin0.FCI(mf.mol)
    mc.fcisolver.conv_tol = 1e-11
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-9, 1e-5, 100
    mc.kernel(mo)
    assert mc.converged
    return mc


if __name__ == "__main__":
    setup_logging()
    nact, direction = int(sys.argv[1]), sys.argv[2]
    angles = np.arange(0, 91, 5)
    rows, previous = [], None
    for angle in angles if direction == "forward" else angles[::-1]:
        t = time.time()
        mol = molecule(angle)
        mf = scf.RHF(mol).run(conv_tol=1e-11, max_cycle=200)
        if not mf.converged:
            mf = mf.newton().run()
        assert mf.converged
        mo = guess(mf, nact, angle)
        if previous is not None:
            mo = mcscf.project_init_guess(mcscf.CASSCF(mf, nact, nact), previous[1], prev_mol=previous[0],
                                          priority="active", use_hf_core=False)
        mc = solve(mf, nact, mo)
        previous = (mol, mc.mo_coeff)
        g1, g2 = mc.fcisolver.make_rdm12(mc.ci, nact, mc.nelecas)
        dm1 = mc.make_rdm1()
        row = dict(angle=int(angle), energy=mc.e_tot, occupations=np.linalg.eigvalsh(g1)[::-1],
                   spin_square=mc.fcisolver.spin_square(mc.ci, nact, mc.nelecas)[0])
        assert abs(row["spin_square"]) < 1e-5
        for label, grid in (("", GRID), ("_fine", FINE)):
            if label and angle not in (0, 45, 90):
                continue
            bo = BondOrder(mol, 0, 1, **grid)
            row["b1" + label] = bo.one_body(dm1)
            row["b2" + label] = bo.two_body(g2, coeff=mc.mo_coeff[:, mc.ncore:mc.ncore + nact], dm1=dm1,
                                            completion="cas")
            assert abs(bo.analyze()["sum_error"]) < 1e-8
        b1, b2 = row["b1"], row["b2"]
        log.info("%3d E %.8f occ %s B1 %.4f ss %.4f pp %.4f | B2 %.4f ss %.4f pp %.4f sp %.4f (%.0f s)", angle,
                 mc.e_tot, row["occupations"].round(3), b1.sum(), b1[0, 0], b1[1, 1], b2.sum(), b2[0, 0], b2[1, 1],
                 b2[0, 1], time.time() - t)
        rows.append(row)
        save("D-twist", f"ethylene-cas{nact}-{direction}", rows)
