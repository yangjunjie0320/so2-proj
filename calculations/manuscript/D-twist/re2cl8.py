"""Re2Cl8(2-), def2-TZVP with the Re ECP. python re2cl8.py {opt|dft ANGLE|cas {forward|reverse} [POINTS]}

The CASSCF scan resumes from its JSON and the orbitals of the last angle."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf
from scipy.linalg import eigh
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FINE, GRID, ROOT, analyze_occupied, log, rks, save, setup_logging  # noqa: E402
from so2_proj import BondOrder  # noqa: E402

BASIS = "def2-tzvp"


def molecule(rr, rc, angle, twist):
    a = np.deg2rad(angle)
    atoms = [("Re", (0, 0, -rr / 2)), ("Re", (0, 0, rr / 2))]
    for s in (-1, 1):
        for k in range(4):
            p = np.pi / 2 * k + (np.deg2rad(twist) if s > 0 else 0)
            atoms.append(("Cl", (rc * np.sin(a) * np.cos(p), rc * np.sin(a) * np.sin(p), s * (rr / 2 - rc * np.cos(a)))))
    return gto.M(atom=atoms, basis=BASIS, ecp={"Re": BASIS}, charge=-2, verbose=3, max_memory=60000)


def geometry():
    return json.loads((ROOT / "D-twist" / "re2cl8-geometry.json").read_text())["parameters"]


def active_guess(mf, twist):
    """Four occupied and four virtual orbitals with maximal Re 5d(z2, xz, yz, xy) weight.

    On the second Re the xy function follows its ligands, which are rotated by twist (degrees).
    """
    mol = mf.mol
    S = mol.intor("int1e_ovlp")
    ref = mol.copy()
    ref.basis, ref.ecp = {"Re": "def2-svp", "Cl": "def2-svp"}, {"Re": "def2-svp"}
    ref.build(False, False)
    del S
    nocc = mol.nelectron // 2
    # Atomic 5d functions: d eigenvectors of the spherically averaged Re block of the density.
    L = mol.search_ao_label("Re.*5d")
    full = mol.search_ao_label("Re.*d")
    log.info("Re d functions %d, labelled 5d %d", len(full), len(L))
    targets = []
    dm, s = mf.make_rdm1(), mol.intor("int1e_ovlp")
    labels = mol.ao_labels(fmt=None)
    for atom in (0, 1):
        for m in ("z^2", "xz", "yz", "xy"):
            idx = [i for i in full if labels[i][0] == atom and labels[i][3] == m]
            ss = s[np.ix_(idx, idx)]
            p = (s @ dm @ s)[np.ix_(idx, idx)]
            w, v = eigh(p, ss)
            t = np.zeros(mol.nao)
            t[idx] = v[:, -1]
            if m == "xy" and atom == 1:
                # xy in the rotated frame: cos(2t) xy - sin(2t) (x2-y2); same radial part.
                partner = [i for i in full if labels[i][0] == atom and labels[i][3] == "x2-y2"]
                angle = 2 * np.deg2rad(twist)
                t[idx] = np.cos(angle) * v[:, -1]
                t[partner] = -np.sin(angle) * v[:, -1]
            targets.append(t)
    T = np.array(targets).T
    b = s @ T
    P = b @ np.linalg.solve(T.T @ s @ T, b.T)
    occ, vir = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    wo, vo = eigh(occ.T @ P @ occ)
    wv, vv = eigh(vir.T @ P @ vir)
    log.info("target weights occupied %s virtual %s", wo[-6:], wv[-6:])
    occ, vir = occ @ vo, vir @ vv
    return np.column_stack((occ, vir[:, -4:], vir[:, :-4]))


if __name__ == "__main__":
    setup_logging()
    task = sys.argv[1]
    if task == "opt":
        dm = None

        def energy(x):
            global dm
            mf = rks(molecule(*x, 0.0))
            mf.kernel(dm0=dm)
            assert mf.converged
            dm = mf.make_rdm1()
            log.info("x %s E %.8f", x, mf.e_tot)
            return mf.e_tot
        r = minimize(lambda y: energy(np.array([2.22, 2.34, 104.0]) + y * [0.05, 0.05, 2.0]) * 1e3, np.zeros(3),
                     method="BFGS", options=dict(gtol=2e-2, eps=0.05))
        x = np.array([2.22, 2.34, 104.0]) + r.x * [0.05, 0.05, 2.0]
        save("D-twist", "re2cl8-geometry", dict(parameters=x, energy=r.fun / 1e3, message=str(r.message),
                                               note="Re-Re, Re-Cl (Angstrom), Re-Re-Cl (deg); eclipsed D4h"))
    elif task == "dft":
        mol = molecule(*geometry(), float(sys.argv[2]))
        mf = rks(mol).run()
        assert mf.converged
        save("D-twist", f"re2cl8-pbe0-{float(sys.argv[2]):g}", dict(
            energy=mf.e_tot, bonds=analyze_occupied(mol, mf.mo_coeff[:, mf.mo_occ > 0], [(0, 1)], grids=("GRID", "FINE"))))
    else:
        angles = np.arange(0, 45.1, 7.5)
        direction = sys.argv[2]
        name = f"re2cl8-cas-{direction}"
        path, orbitals = ROOT / "D-twist" / f"{name}.json", ROOT / "D-twist" / f"{name}.npy"
        rows, previous = [], None
        if path.exists() and orbitals.exists():
            rows = json.loads(path.read_text())
            previous = (molecule(*geometry(), rows[-1]["angle"]), np.load(orbitals))
        todo = list(angles if direction == "forward" else angles[::-1])[len(rows):]
        for twist in todo[:int(sys.argv[3]) if len(sys.argv) > 3 else None]:
            t = time.time()
            mol = molecule(*geometry(), twist)
            from pyscf import scf
            mf = scf.RHF(mol).density_fit()
            mf.conv_tol = 1e-9
            mf.max_cycle = 200
            mf.kernel()
            if not mf.converged:
                mf = mf.newton().run()
            log.info("RHF converged %s E %.8f", mf.converged, mf.e_tot)
            if previous is None:
                mo = active_guess(mf, twist)
            else:
                mo = mcscf.project_init_guess(mcscf.CASSCF(mf, 8, 8), previous[1], prev_mol=previous[0],
                                              priority="active", use_hf_core=False)
            mc = mcscf.CASSCF(mf, 8, 8)
            mc.fcisolver = fci.direct_spin0.FCI(mol)
            mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-8, 1e-4, 150
            mc.verbose = 4
            mc.kernel(mo)
            assert mc.converged
            log.info("CASSCF converged after %.0f s", time.time() - t)
            previous = (mol, mc.mo_coeff)
            act = mc.mo_coeff[:, mc.ncore:mc.ncore + 8]
            g1, g2 = mc.fcisolver.make_rdm12(mc.ci, 8, mc.nelecas)
            w, v = np.linalg.eigh(g1)
            s = mol.intor("int1e_ovlp")
            natural = act @ v[:, ::-1]
            lab = mol.ao_labels(fmt=None)
            weight = {m: [float(sum((natural[i, k] * (s @ natural)[i, k]) for i in range(mol.nao)
                                    if lab[i][1] == "Re" and "d" in lab[i][2] and lab[i][3] == m)) for k in range(8)]
                      for m in ("z^2", "xz", "yz", "xy", "x2-y2")}
            log.info("occupations %s\n%s", w[::-1], {k: np.round(x, 2).tolist() for k, x in weight.items()})
            dm1 = mc.make_rdm1()
            row = dict(angle=float(twist), energy=mc.e_tot, occupations=w[::-1], re_d_weights=weight,
                       spin_square=mc.fcisolver.spin_square(mc.ci, 8, mc.nelecas)[0])
            for label, grid in (("", GRID), ("_fine", FINE)):
                if label and twist not in (0, 45):
                    continue
                bo = BondOrder(mol, 0, 1, **grid)
                row["b1" + label] = bo.one_body(dm1)
                row["b2" + label] = bo.two_body(g2, coeff=act, dm1=dm1, completion="cas")
                assert abs(bo.analyze()["sum_error"]) < 1e-8
            log.info("%.1f E %.8f\nB1\n%s\nB2\n%s (%.0f s)", twist, mc.e_tot, row["b1"], row["b2"], time.time() - t)
            rows.append(row)
            np.save(orbitals, mc.mo_coeff)
            save("D-twist", name, rows)
