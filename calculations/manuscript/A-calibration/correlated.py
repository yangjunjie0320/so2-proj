"""Correlated B1 and B2, cc-pVDZ: python correlated.py NAME {ccsd|fci|casscf} [R for h2]"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import cc, fci, gto, mcscf, scf
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FINE, GRID, log, read_xyz, save, setup_logging  # noqa: E402
from so2_proj import BondOrder  # noqa: E402


def valence_guess(mf, ncore, nact_occ, nact_vir):
    """Virtual active orbitals with maximal overlap with the MINAO valence space."""
    mol = mf.mol
    ref = mol.copy()
    ref.basis = "minao"
    ref.build(False, False)
    keep = [i for i, l in enumerate(ref.ao_labels(fmt=None)) if not (l[1] != "H" and l[2] == "1s")]
    b = gto.intor_cross("int1e_ovlp", mol, ref)[:, keep]
    P = b @ np.linalg.solve(ref.intor("int1e_ovlp")[np.ix_(keep, keep)], b.T)
    nocc = mol.nelectron // 2
    assert nocc - nact_occ == ncore
    vir = mf.mo_coeff[:, nocc:]
    w, v = eigh(vir.T @ P @ vir)
    log.info("valence projection of the virtual orbitals: active %s next %.3f", w[-nact_vir:], w[-nact_vir - 1])
    vir = vir @ v[:, ::-1]
    return np.column_stack((mf.mo_coeff[:, :nocc], vir))


def channels(mol, dm1, dm2, coeff, completion, pairs):
    out = []
    for A, B in pairs:
        for label, grid in (("GRID", GRID), ("FINE", FINE)):
            bo = BondOrder(mol, A, B, **grid)
            b1 = bo.one_body(dm1)
            b2 = bo.two_body(dm2, coeff=coeff, dm1=dm1, completion=completion)
            r = bo.analyze()
            assert abs(r["sum_error"]) < 1e-8
            log.info("%d-%d %s B1 %.5f B2 %.5f\nB1\n%s\nB2\n%s", A, B, label, b1.sum(), b2.sum(), b1, b2)
            out.append(dict(A=A, B=B, grid=label, b1=b1, b2=b2))
    return out


if __name__ == "__main__":
    setup_logging()
    name, method = sys.argv[1:3]
    tag = name
    if name == "h2":
        R = float(sys.argv[3])
        tag = f"h2-{R:.2f}"
        mol = gto.M(atom=f"H 0 0 {-R / 2}; H 0 0 {R / 2}", basis="cc-pvdz", verbose=3)
        pairs = [(0, 1)]
    else:
        mol = gto.M(atom=read_xyz(name), basis="cc-pvdz", verbose=3, max_memory=30000)
        X = mol.atom_coords(unit="Angstrom")
        pairs = [(i, j) for i in range(mol.natm) for j in range(i) if mol.atom_symbol(i) == mol.atom_symbol(j) == "C"
                 and np.linalg.norm(X[i] - X[j]) < 1.7]
        pairs = [tuple(sorted(p)) for p in pairs][:1 if name == "benzene" else None]
    t = time.time()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    extra = {}
    if method == "ccsd":
        mycc = cc.CCSD(mf).set(conv_tol=1e-9, conv_tol_normt=1e-7).run()
        mycc.solve_lambda()
        assert mycc.converged and mycc.converged_lambda
        g1, dm2 = mycc.make_rdm1(), mycc.make_rdm2()
        coeff, energy, completion = mf.mo_coeff, mycc.e_tot, "full"
    elif method == "fci":
        n = mol.nao
        h = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
        from pyscf import ao2mo
        solver = fci.direct_spin0.FCI(mol)
        solver.conv_tol = 1e-13
        energy, ci = solver.kernel(h, ao2mo.kernel(mol, mf.mo_coeff), n, mol.nelectron, ecore=mol.energy_nuc())
        g1, dm2 = solver.make_rdm12(ci, n, mol.nelectron)
        coeff, completion = mf.mo_coeff, "full"
    else:
        nact = {"acetylene": 10, "ethylene": 12}[name]
        mc = mcscf.CASSCF(mf, nact, nact)
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-9, 1e-5, 100
        mc.kernel(valence_guess(mf, 2, nact // 2, nact // 2))
        assert mc.converged
        g1, dm2 = mc.fcisolver.make_rdm12(mc.ci, nact, mc.nelecas)
        coeff, energy, completion = mc.mo_coeff[:, 2:2 + nact], mc.e_tot, "cas"
        extra["spin_square"] = mc.fcisolver.spin_square(mc.ci, nact, mc.nelecas)[0]
    occ = np.linalg.eigvalsh(g1)[::-1]
    log.info("%s %s E %.8f; occupations max %.8f min %.3e; solver time %.0f s", tag, method, energy,
             occ[0], occ[-1], time.time() - t)
    dm1 = mc.make_rdm1() if method == "casscf" else coeff @ g1 @ coeff.T
    dm1 = (dm1 + dm1.T) / 2
    save("A-calibration", f"{method}-{tag}", dict(
        name=tag, method=method, basis="cc-pvdz", energy=energy, occupations=occ, **extra,
        bonds=channels(mol, dm1, dm2, coeff, completion, pairs)))
