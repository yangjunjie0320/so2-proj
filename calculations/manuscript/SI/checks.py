"""Checks for the Supporting Information: python checks.py {order NAME|aosb|angles|oxygen|signed|h2}"""
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, fci, ao2mo, gto, scf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GRID, log, read_xyz, rks, save, setup_logging  # noqa: E402
from so2_proj import BondOrder  # noqa: E402
from so2_proj.aosb import aosb_channel_weights  # noqa: E402
from so2_proj.becke import becke_weights  # noqa: E402
from so2_proj.grid import CylinderGrid, channel_components  # noqa: E402

METHANOL = [("C", (-0.0467, 0.6646, 0)), ("O", (-0.0467, -0.7580, 0)), ("H", (-1.0868, 0.9759, 0)),
            ("H", (0.4374, 1.0714, 0.8899)), ("H", (0.4374, 1.0714, -0.8899)), ("H", (0.8800, -1.0402, 0))]
B1 = lambda WA, WB: 4 * np.einsum("aij,bji->ab", WA, WB)  # noqa: E731


def occupied(mol):
    mf = rks(mol).run()
    assert mf.converged
    return mf.mo_coeff[:, mf.mo_occ > 0]


def order(name):
    """Operator orderings: w Q, symmetrized, sqrt(w) Q sqrt(w)."""
    mol = gto.M(atom=METHANOL if name == "methanol" else read_xyz(name), basis="cc-pvtz", verbose=3)
    C = occupied(mol)
    n, grid = C.shape[1], CylinderGrid.build(mol.atom_coords(), 0, 1, **{k: v for k, v in GRID.items() if k != "lmax"})
    W = {k: np.zeros((2, 5, n, n)) for k in ("wQ", "sqrt")}
    for pts, w, shape in grid.slabs(8):
        psi, at = mol.eval_gto("GTOval_sph", pts) @ C, becke_weights(mol.atom_coords(), mol.atom_charges(), pts)
        comp = channel_components(psi, shape, 3)
        for e in (0, 1):
            root = channel_components(np.sqrt(at[e])[:, None] * psi, shape, 3)
            for k in range(5):
                W["wQ"][e, k] += ((w * at[e])[:, None] * psi).T @ comp[k]
                W["sqrt"][e, k] += (w[:, None] * root[k]).T @ root[k]
    W["sym"] = (W["wQ"] + W["wQ"].transpose(0, 1, 3, 2)) / 2
    out = {k: B1(*v) for k, v in W.items()}
    for k, M in out.items():
        log.info("%s %s total %.5f\n%s", name, k, M.sum(), M)
    save("SI", f"order-{name}", out)


def rotated_overlap(mol, theta):
    """<mu|R(theta)|nu> about z; R acts on the off-axis positions and on the shell functions."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    moved = mol.copy()
    moved.set_geom_(mol.atom_coords() @ R.T, unit="B")
    cross = gto.intor_cross("int1e_ovlp_cart" if mol.cart else "int1e_ovlp_sph", mol, moved)
    ev = "GTOval_cart" if mol.cart else "GTOval_sph"
    pts = np.random.default_rng(5).normal(size=(60, 3))
    D = np.zeros((mol.nao, mol.nao))
    loc = mol.ao_loc_nr()
    for b in range(mol.nbas):
        l, i0, i1 = mol.bas_angular(b), loc[b], loc[b + 1]
        size = (l + 1) * (l + 2) // 2 if mol.cart else 2 * l + 1
        probe = gto.M(atom="H", basis={"H": [[l, [1.0, 1.0]]]}, cart=mol.cart, spin=1, verbose=0)
        d = np.linalg.lstsq(probe.eval_gto(ev, pts), probe.eval_gto(ev, pts @ R), rcond=None)[0]
        for k in range(mol.bas_nctr(b)):
            j = slice(i0 + k * size, i0 + (k + 1) * size)
            D[j, j] = d
        assert i1 - i0 == size * mol.bas_nctr(b)
    return cross @ D


def aosb():
    """Fourier route for Mulliken weights against row selection; Cartesian d shells."""
    out = {}
    label_m = {"x^2-y2": 2, "xx": 2, "yy": 2, "xy": 2, "xz": 1, "yz": 1, "zz": 0}
    cases = [("N2", "N 0 0 -0.55; N 0 0 0.55", b, c) for b in ("6-31g*", "cc-pvdz") for c in (False, True)]
    cases.append(("ethylene", read_xyz("ethylene"), "cc-pvdz", False))
    for name, atom, basis, cart in cases:
        mol = gto.M(atom=atom, basis=basis, cart=cart, verbose=3)
        X = mol.atom_coords()
        a, b = [i for i in range(mol.natm) if mol.atom_symbol(i) != "H"][:2]
        z = X[b] - X[a]
        z /= np.linalg.norm(z)
        x = np.linalg.svd(z[None])[2][1]
        frame = np.array([x, np.cross(z, x), z])
        mol.set_geom_((X - X[a]) @ frame.T, unit="B")
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        assert mf.converged
        P, L = mf.make_rdm1(), 24
        S = np.array([rotated_overlap(mol, 2 * np.pi * j / L) for j in range(L)])
        assert np.allclose(S[0], mol.intor("int1e_ovlp"), atol=1e-10)
        ft = np.fft.fft(S, axis=0).real / L
        comps = np.array([ft[0]] + [ft[l] + ft[L - l] for l in (1, 2, 3)])
        sl = mol.aoslice_by_atom()
        W = []
        for at in (a, b):
            D = np.zeros(mol.nao)
            D[sl[at, 2]:sl[at, 3]] = 1
            W.append(D[:, None] * comps)
        M = np.einsum("aij,bji->ab", np.einsum("ij,ajk->aik", P, W[0]), np.einsum("ij,ajk->aik", P, W[1]))
        if cart:
            m = np.array([{"s": 0, "p": {"x": 1, "y": 1, "z": 0}.get(l[3], 0)}.get(l[2][-1], label_m.get(l[3], 0))
                          for l in mol.ao_labels(fmt=None)])
            PS = P @ S[0]
            rows = np.zeros((4, 4))
            T = PS * PS.T
            for i in range(sl[a, 2], sl[a, 3]):
                for j in range(sl[b, 2], sl[b, 3]):
                    rows[m[i], m[j]] += T[i, j]
        else:
            rows = BondOrder(mol, a, b, partition="mulliken").one_body(P)[:4, :4]
        key = f"{name}-{basis}-{'cartesian' if cart else 'spherical'}"
        out[key] = dict(fourier=M, rows=rows, max_difference=np.abs(M - rows).max())
        log.info("%s max difference %.2e\nFourier\n%s\nrows\n%s", key, np.abs(M - rows).max(), M, rows)
    save("SI", "aosb", out)


def angles():
    """Aliasing of single entries and exactness of the sum for L sampled angles."""
    out = {}
    for name in ("ethylene", "cyclopropane"):
        mol = gto.M(atom=read_xyz(name), basis="cc-pvtz", verbose=3)
        mf = rks(mol).run()
        for L in (8, 16, 32, 64, 96):
            bo = BondOrder(mol, 0, 1, **dict(GRID, nphi=L))
            M = bo.one_body(mf.make_rdm1())
            out[f"{name}-{L}"] = dict(b1=M, sum_error=bo.analyze()["sum_error"])
            log.info("%s L=%d total %.6f error %.1e ss %.6f pp %.6f sp %.6f", name, L, M.sum(),
                     bo.analyze()["sum_error"], M[0, 0], M[1, 1], M[0, 1])
    save("SI", "angles", out)


def oxygen():
    """Triplet O2, UKS: spin-resolved contraction with Becke and Mulliken weights."""
    mol = gto.M(atom="O 0 0 -0.605; O 0 0 0.605", basis="cc-pvtz", spin=2, verbose=3)
    mf = dft.UKS(mol, xc="pbe0").set(conv_tol=1e-10)
    mf.grids.level = 4
    mf.run()
    assert mf.converged
    from so2_proj.realspace import realspace_channel_weights
    s, u = np.linalg.eigh(mol.intor("int1e_ovlp"))
    X = u / np.sqrt(s) @ u.T
    half = u * np.sqrt(s) @ u.T
    out = dict(spin_square=mf.spin_square()[0])
    Wm = aosb_channel_weights(mol, X, 0, 1, 3)[0]
    Wb = realspace_channel_weights(lambda p: mol.eval_gto("GTOval_sph", p) @ X, mol.atom_coords(),
                                   mol.atom_charges(), 0, 1, cell="full", **GRID)["full"]
    for label, W in (("mulliken", Wm), ("becke", Wb)):
        M = 0
        for D in mf.make_rdm1():
            P = half @ D @ half
            M = M + 2 * np.einsum("aij,bji->ab", np.einsum("ij,ajk->aik", P, W[0]), np.einsum("ij,ajk->aik", P, W[1]))
        out[label] = M
        log.info("O2 %s total %.5f\n%s", label, M.sum(), M)
    save("SI", "oxygen", out)


def signed():
    """Signed channels B(mA, mB) of planar ethylene and the common-rotation harmonics."""
    mol = gto.M(atom=read_xyz("ethylene"), basis="cc-pvtz", verbose=3)
    C = occupied(mol)
    n, ms = C.shape[1], list(range(-4, 5))
    grid = CylinderGrid.build(mol.atom_coords(), 0, 1, **{k: v for k, v in GRID.items() if k != "lmax"})
    W = np.zeros((2, len(ms), n, n), complex)
    for pts, w, shape in grid.slabs(8):
        psi, at = mol.eval_gto("GTOval_sph", pts) @ C, becke_weights(mol.atom_coords(), mol.atom_charges(), pts)
        F = np.fft.fft(psi.reshape(*shape, n), axis=2) / shape[2]
        phase = 2 * np.pi * np.arange(shape[2]) / shape[2]
        for i, m in enumerate(ms):
            comp = (F[:, :, m, None, :] * np.exp(1j * m * phase)[None, None, :, None]).reshape(-1, n)
            for e in (0, 1):
                W[e, i] += ((w * at[e])[:, None] * psi).T @ comp
    M = 4 * np.einsum("aij,bji->ab", W[0], W[1])
    log.info("max imaginary part %.1e\n%s", np.abs(M.imag).max(), M.real)
    harmonic2 = sum(M[i, j].real for i, a in enumerate(ms) for j, b in enumerate(ms) if a + b == 2)
    log.info("harmonic m_A+m_B=2: %.6f", harmonic2)
    save("SI", "signed", dict(m=ms, b1=M.real, harmonic2=harmonic2))


def h2():
    """H2 midplane partition, singlet FCI; reproduces the table of the earlier draft."""
    edges = [0, 1, 2, 4, 8, 18]
    x, w = np.polynomial.legendre.leggauss(28)
    node = np.concatenate([(b - a) / 2 * x + (a + b) / 2 for a, b in zip(edges, edges[1:])])
    weight = np.concatenate([(b - a) / 2 * w for a, b in zip(edges, edges[1:])])
    phi = 2 * np.pi * np.arange(12) / 12
    out = {}
    for basis in ("cc-pvdz", "cc-pvtz"):
        for R in (0.74, 1.50):
            mol = gto.M(atom=f"H 0 0 {-R / 2}; H 0 0 {R / 2}", basis=basis, verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-12)
            n, C = mol.nao, mf.mo_coeff
            solver = fci.direct_spin0.FCI(mol)
            solver.conv_tol = 1e-13
            e, ci = solver.kernel(C.T @ mf.get_hcore() @ C, ao2mo.kernel(mol, C), n, 2)
            g1, g2 = solver.make_rdm12(ci, n, 2)
            W = []
            for sign in (-1, 1):
                Z, Q, F = np.meshgrid(sign * node, node, phi, indexing="ij")
                pts = np.stack([Q * np.cos(F), Q * np.sin(F), Z], axis=-1).reshape(-1, 3)
                ww = (weight[:, None, None] * (weight * node)[None, :, None] * np.full(12, 2 * np.pi / 12)).ravel()
                psi = mol.eval_gto("GTOval_sph", pts) @ C
                comps = channel_components(psi, Z.shape, 2)
                W.append(np.array([(ww[:, None] * psi).T @ c for c in comps]))
            from so2_proj.bondorder import channel_matrices
            b1, b2, *_ = channel_matrices(W[0], W[1], g1, g2)
            out[f"{basis}-{R}"] = dict(b1=b1, b2=b2)
            log.info("%s %.2f B1 %.5f B2 %.5f B2(0,1) %.5f B2(1,1) %.5f", basis, R, b1.sum(), b2.sum(), b2[0, 1], b2[1, 1])
    save("SI", "h2-midplane", out)


if __name__ == "__main__":
    setup_logging()
    globals()[sys.argv[1]](*sys.argv[2:])
