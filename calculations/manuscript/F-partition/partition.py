"""Channels of C-C bonds for several atomic partitions: python partition.py NAME {pbe0|hf|ccsd|casscf} BASIS [FINE]

Becke (with and without the atomic-size adjustment) and Hirshfeld weights are integrated on
the cylindrical grid. Mulliken and Loewdin weights use analytic rotated AO overlaps,
S(theta) = <mu|R(theta)|nu>, Fourier transformed in theta:
  Mulliken  W^A(l) = D_A S(l)
  Loewdin   w_A = sum_{i in A} |chi_i><chi_i|, chi = phi S^(-1/2);  W^A(l) = S^(1/2) D_A S^(-1/2) S(l)
"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import cc, fci, gto, lo, mcscf, scf
from pyscf.scf import atom_hf
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FINE, GRID, log, read_xyz, rks, save, setup_logging  # noqa: E402
from so2_proj.becke import becke_weights  # noqa: E402
from so2_proj.bondorder import channel_matrices  # noqa: E402
from so2_proj.grid import CylinderGrid, channel_components  # noqa: E402
from so2_proj.pyscf import atomic_numbers  # noqa: E402

LMAX, NANGLE = 3, 64
# One symmetry-unique C-C bond per molecule, as in Tables I and III.
PAIR = dict(cyclooctyne=(4, 5), butyne=(1, 2))


def log_atomic_densities(mol):
    """log of the spherically averaged Hartree-Fock density of each neutral free atom."""
    r = np.linspace(0, 45, 9001)
    out = {}
    for symbol, (_, _, C, occ) in atom_hf.get_atm_nrhf(mol).items():
        atom = gto.M(atom=[(symbol, (0, 0, 0))], basis={symbol: mol._basis[symbol]}, verbose=0,
                     spin=gto.charge(symbol) % 2)
        ao = atom.eval_gto("GTOval_sph", np.outer(r, [0.36, 0.48, 0.8]))
        rho = np.einsum("gi,i,gi->g", ao @ C, occ, ao @ C)
        number = 4 * np.pi * np.trapezoid(rho * r * r, r)
        log.info("free atom %s: %.5f electrons", symbol, number)
        assert abs(number - gto.charge(symbol)) < 1e-2
        keep = rho > 1e-280
        assert keep[np.searchsorted(r, 20)]
        out[symbol] = CubicSpline(r[keep], np.log(rho[keep]))
    return out


def hirshfeld_weights(mol, splines, pts):
    d = np.linalg.norm(pts[None] - mol.atom_coords()[:, None], axis=2)
    v = np.array([splines[mol.atom_symbol(i)](d[i]) for i in range(mol.natm)])
    w = np.exp(v - v.max(axis=0))
    return w / w.sum(axis=0)


def realspace(mol, C, A, B, grid):
    """Channel weights in the orbitals C for the three real-space partitions."""
    splines, Z, R = log_atomic_densities(mol), atomic_numbers(mol), mol.atom_coords()
    rules = dict(becke=lambda p: becke_weights(R, Z, p), becke_unadjusted=lambda p: becke_weights(R, Z, p, adjust=False),
                 hirshfeld=lambda p: hirshfeld_weights(mol, splines, p))
    n = C.shape[1]
    W = {k: np.zeros((2, LMAX + 2, n, n)) for k in rules}
    for pts, w, shape in CylinderGrid.build(R, A, B, **{k: v for k, v in grid.items() if k != "lmax"}).slabs(4):
        psi = mol.eval_gto("GTOval_sph", pts) @ C
        comps = channel_components(psi, shape, LMAX)
        for k, rule in rules.items():
            at = rule(pts)
            for e, X in enumerate((A, B)):
                left = ((w * at[X])[:, None] * psi).T
                for m, comp in enumerate(comps):
                    W[k][e, m] += left @ comp
    return W


def shell_rotations(mol, R):
    """Block matrix D with R chi_nu = sum_k chi_k D_k,nu inside each spherical shell."""
    pts = np.random.default_rng(5).normal(size=(80, 3))
    blocks, D, loc = {}, np.zeros((mol.nao, mol.nao)), mol.ao_loc_nr()
    for b in range(mol.nbas):
        l = mol.bas_angular(b)
        if l not in blocks:
            probe = gto.M(atom="H", basis={"H": [[l, [1.0, 1.0]]]}, spin=1, verbose=0)
            blocks[l] = np.linalg.lstsq(probe.eval_gto("GTOval_sph", pts), probe.eval_gto("GTOval_sph", pts @ R),
                                        rcond=None)[0]
        for k in range(mol.bas_nctr(b)):
            j = slice(loc[b] + k * (2 * l + 1), loc[b] + (k + 1) * (2 * l + 1))
            D[j, j] = blocks[l]
    return D


def ao_channels(mol, A, B, nangle):
    """<mu|Q_l|nu> for l = 0..LMAX and the remainder, about the axis A-B."""
    X = mol.atom_coords()
    axis = (X[B] - X[A]) / np.linalg.norm(X[B] - X[A])
    S = []
    for j in range(nangle):
        R = Rotation.from_rotvec(axis * 2 * np.pi * j / nangle).as_matrix()
        moved = mol.copy()
        moved.verbose = 0
        moved.set_geom_(X[A] + (X - X[A]) @ R.T, unit="B")
        S.append(gto.intor_cross("int1e_ovlp_sph", mol, moved) @ shell_rotations(mol, R))
    assert np.allclose(S[0], mol.intor("int1e_ovlp"), atol=1e-10)
    theta = 2 * np.pi * np.arange(nangle) / nangle
    out = [sum((2 - (m == 0)) * np.cos(m * t) * s for t, s in zip(theta, S)) / nangle for m in range(LMAX + 1)]
    return np.array(out + [S[0] - sum(out)])


def orbital_partitions(mol, C, A, B, nangle=NANGLE):
    Q = ao_channels(mol, A, B, nangle)
    s, u = np.linalg.eigh(mol.intor("int1e_ovlp"))
    half, inv = u * np.sqrt(s) @ u.T, u / np.sqrt(s) @ u.T
    W = dict(mulliken=[], lowdin=[])
    for X in (A, B):
        i0, i1 = mol.aoslice_by_atom()[X, 2:]
        W["mulliken"].append(C[i0:i1].T @ (Q[:, i0:i1] @ C))
        W["lowdin"].append((half @ C)[i0:i1].T @ (inv[i0:i1] @ Q @ C))
    return {k: np.array(v) for k, v in W.items()}


def local_carbon_space(mf, nbond):
    """Order orbitals as (rest, nbond C-C bonding, nbond C-C antibonding, rest) from localized valence orbitals."""
    mol = mf.mol
    ref = mol.copy()
    ref.basis = "minao"
    ref.build(False, False)
    b = gto.intor_cross("int1e_ovlp", mol, ref)
    P = b @ np.linalg.solve(ref.intor("int1e_ovlp"), b.T)
    ncore, nocc = sum(mol.atom_symbol(i) != "H" for i in range(mol.natm)), mol.nelectron // 2
    vir = mf.mo_coeff[:, nocc:]
    w, v = eigh(vir.T @ P @ vir)
    nval = ref.nao - nocc
    log.info("valence projection of the virtual space: smallest kept %.3f, next %.3f", w[-nval], w[-nval - 1])
    hydrogen = np.array([mol.atom_symbol(i) == "H" for i, *_ in mol.ao_labels(fmt=None)])
    S = mol.intor("int1e_ovlp")

    def split(orbs):
        loc = lo.PM(mol, orbs).kernel()
        ph = np.einsum("mi,mn,ni->i", loc[hydrogen], S[hydrogen], loc)
        order = np.argsort(ph)
        log.info("hydrogen population of the localized orbitals %s", ph[order])
        assert ph[order[nbond]] - ph[order[nbond - 1]] > 0.2
        return loc[:, order[:nbond]], loc[:, order[nbond:]]

    bond, rest = split(mf.mo_coeff[:, ncore:nocc])
    anti, vrest = split(vir @ v[:, -nval:])
    return np.column_stack((mf.mo_coeff[:, :ncore], rest, bond, anti, vrest, vir @ v[:, :-nval]))


def state(mol, name, method):
    """Orthonormal orbitals, 1-RDM, and (2-RDM cumulant, slice of its orbitals) if correlated."""
    if method in ("pbe0", "hf"):
        mf = (rks(mol) if method == "pbe0" else scf.RHF(mol).density_fit().set(conv_tol=1e-10)).run()
        assert mf.converged
        C = mf.mo_coeff[:, mf.mo_occ > 0]
        return C, 2 * np.eye(C.shape[1]), None, dict(energy=mf.e_tot)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    assert mf.converged
    if method == "ccsd":
        mycc = cc.CCSD(mf).set(conv_tol=1e-8, conv_tol_normt=1e-6).run()
        mycc.solve_lambda()
        assert mycc.converged and mycc.converged_lambda
        g1 = mycc.make_rdm1()
        info = dict(energy=mycc.e_tot, t1=cc.ccsd.get_t1_diagnostic(mycc.t1), occupations=np.linalg.eigvalsh(g1)[::-1])
        g2 = mycc.make_rdm2() if mol.nao < 125 else None  # the 2-RDM of cyclohexane is too large for this machine
        C, active = mf.mo_coeff, slice(None)
    else:
        nbond = dict(cyclopropane=3, cyclobutane=4, cyclohexane=6)[name]
        mc = mcscf.CASSCF(mf, 2 * nbond, 2 * nbond)
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-9, 1e-5, 100
        mc.kernel(local_carbon_space(mf, nbond))
        assert mc.converged
        ga, g2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
        n = mc.ncore + mc.ncas
        g1 = 2 * np.eye(n)
        active = slice(mc.ncore, n)
        g1[active, active] = ga
        C = mc.mo_coeff[:, :n]
        info = dict(energy=mc.e_tot, occupations=np.linalg.eigvalsh(ga)[::-1],
                    spin_square=mc.fcisolver.spin_square(mc.ci, mc.ncas, mc.nelecas)[0])
    if g2 is not None:
        p = g1[active, active]
        for i in range(len(p)):  # cumulant in place
            g2[i] -= np.einsum("q,rs->qrs", p[i], p) - 0.5 * np.einsum("s,rq->qrs", p[i], p)
    return C, g1, None if g2 is None else (g2, active), info


def pair_channels(cumulant, WA, WB):
    g, active = cumulant
    a, b = (np.ascontiguousarray(W[:, active, active].transpose(0, 2, 1)).reshape(len(W), -1) for W in (WA, WB))
    n2 = a.shape[1]
    return -2 * (a @ g.reshape(n2, n2)) @ b.T


if __name__ == "__main__":
    setup_logging()
    t = time.time()
    name, method, basis = sys.argv[1:4]
    fine = len(sys.argv) > 4
    mol = gto.M(atom=read_xyz(name), basis=basis, verbose=3, max_memory=16000)
    A, B = PAIR.get(name, (0, 1))
    assert mol.atom_symbol(A) == mol.atom_symbol(B) == "C"
    C, P, cumulant, info = state(mol, name, method)
    P = (P + P.T) / 2
    log.info("%s %s/%s E %.8f %s (%.0f s)", name, method, basis, info["energy"],
             {k: np.round(v, 4) for k, v in info.items() if k != "energy"}, time.time() - t)
    W = realspace(mol, C, A, B, FINE if fine else GRID)
    W.update(orbital_partitions(mol, C, A, B, 2 * NANGLE if fine else NANGLE))
    out = {}
    for k, (WA, WB) in W.items():
        b1 = channel_matrices(WA, WB, P)[0]
        out[k] = dict(b1=b1)
        if cumulant is not None:
            out[k]["b2"] = b1 + pair_channels(cumulant, WA, WB)
        for q, M in out[k].items():
            log.info("%-17s %s total %.4f ss %.4f pp %.4f sp %.4f ps %.4f", k, q, M.sum(), M[0, 0], M[1, 1], M[0, 1], M[1, 0])
    # Loewdin total from the density in the orthogonalized AO basis, independent of the rotations
    s, u = np.linalg.eigh(mol.intor("int1e_ovlp"))
    D = (u * np.sqrt(s) @ u.T) @ (C @ P @ C.T) @ (u * np.sqrt(s) @ u.T)
    sl = mol.aoslice_by_atom()
    wiberg = (D[sl[A, 2]:sl[A, 3], sl[B, 2]:sl[B, 3]] ** 2).sum()
    assert abs(wiberg - out["lowdin"]["b1"].sum()) < 1e-8
    save("F-partition", f"{name}-{method}-{basis}{'-fine' if fine else ''}",
         dict(name=name, method=method, basis=basis, A=A, B=B, partitions=out, **info))
    log.info("done in %.0f s", time.time() - t)
