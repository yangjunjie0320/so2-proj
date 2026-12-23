"""Checks for the partition comparison: python checks.py {mulliken|localized}"""
import sys

import numpy as np
from pyscf import cc, fci, ao2mo, gto, lo, scf

from partition import GRID, log, orbital_partitions, pair_channels, read_xyz, realspace, rks, save, setup_logging
from so2_proj import BondOrder
from so2_proj.bondorder import channel_matrices


def mulliken():
    """B2 with Mulliken weights: library route for ethylene, closed formula for minimal-basis H2."""
    mol = gto.M(atom=read_xyz("ethylene"), basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mycc = cc.CCSD(mf).run(conv_tol=1e-8)
    g1, g2 = mycc.make_rdm1(), mycc.make_rdm2()
    ref = BondOrder(mol, 0, 1, partition="mulliken").two_body(g2, coeff=mf.mo_coeff, dm1=mf.mo_coeff @ g1 @ mf.mo_coeff.T)
    W = orbital_partitions(mol, mf.mo_coeff, 0, 1)["mulliken"]
    lam = g2 - np.einsum("pq,rs->pqrs", g1, g1) + 0.5 * np.einsum("ps,rq->pqrs", g1, g1)
    mine = channel_matrices(*W, g1)[0] + pair_channels((lam, slice(None)), *W)
    log.info("ethylene 6-31G CCSD Mulliken B2: library %.6f, this script %.6f, max difference %.1e",
             ref.sum(), mine.sum(), np.abs(ref - mine).max())
    out = dict(ethylene=dict(library=ref, script=mine), h2=[])
    for R in (0.74, 1.5, 3.0):
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {R}", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        C = mf.mo_coeff
        _, ci = fci.direct_spin0.kernel(C.T @ mf.get_hcore() @ C, ao2mo.kernel(mol, C), 2, 2)
        g1, g2 = fci.direct_spin0.make_rdm12(ci, 2, 2)
        s, c = mol.intor("int1e_ovlp")[0, 1], abs(ci[0, 0] * ci[1, 1])
        W = orbital_partitions(mol, C, 0, 1)
        row = dict(R=R, S=s, c1c2=c)
        for k, factor in (("mulliken", (1 + s * s) / (1 - s * s)), ("lowdin", 1.0)):
            row[k] = channel_matrices(*W[k], g1, g2)[1].sum()
            row[k + "_formula"] = 1 - 2 * c * factor
        log.info("H2 STO-3G %s", {k: round(float(v), 6) for k, v in row.items()})
        out["h2"].append(row)
    save("F-partition", "check-mulliken", out)


def localized():
    """Split the Becke and Hirshfeld B1 channels by pairs of Pipek-Mezey orbitals (PBE0/cc-pVTZ)."""
    out = {}
    for name in ("cyclohexane", "cyclobutane", "cyclopropane"):
        mol = gto.M(atom=read_xyz(name), basis="cc-pvtz", verbose=0)
        mf = rks(mol).run()
        ncore, nocc = sum(mol.atom_symbol(i) == "C" for i in range(mol.natm)), mol.nelectron // 2
        L = lo.PM(mol, mf.mo_coeff[:, ncore:nocc]).kernel()
        C = np.column_stack((mf.mo_coeff[:, :ncore], L))
        S, sl = mol.intor("int1e_ovlp"), mol.aoslice_by_atom()
        pop = np.array([np.einsum("mi,mi->i", C[a:b], (S @ C)[a:b]) for a, b in sl[:, 2:]])
        kind = []
        for i in range(C.shape[1]):
            top = set(np.argsort(pop[:, i])[-2:])
            elements = {mol.atom_symbol(a) for a in top}
            kind.append("core" if i < ncore else "CC" if top == {0, 1} else "CH" if elements == {"C", "H"} and top & {0, 1}
                        else "adjacent" if elements == {"C"} and top & {0, 1} else "far")
        kind = np.array(kind)
        log.info("%s orbitals %s", name, {k: int((kind == k).sum()) for k in dict.fromkeys(kind)})
        W = realspace(mol, C, 0, 1, GRID)
        for part in ("becke", "hirshfeld"):
            T = 4 * np.einsum("aij,bji->abij", *W[part], optimize=True)
            rows = {}
            names = ["CC", "adjacent", "CH"]
            for i, a in enumerate(names):
                for b in names[i:]:
                    m = np.ix_(range(5), range(5), kind == a, kind == b)
                    M = T[m].sum(axis=(2, 3))
                    if a != b:
                        M = M + T[np.ix_(range(5), range(5), kind == b, kind == a)].sum(axis=(2, 3))
                    rows[f"{a}*{b}"] = M
            rows["other"] = T.sum(axis=(2, 3)) - sum(rows.values())
            out[f"{name}-{part}"] = rows
            for k, M in rows.items():
                log.info("%s %s %-18s total %.4f ss %.4f pp %.4f sp %.4f", name, part, k, M.sum(), M[0, 0], M[1, 1], M[0, 1])
    save("F-partition", "check-localized", out)


if __name__ == "__main__":
    setup_logging()
    globals()[sys.argv[1]]()
