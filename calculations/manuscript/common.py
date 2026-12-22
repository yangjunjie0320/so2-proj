"""Shared helpers for the manuscript calculations (geometry in Angstrom)."""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from so2_proj import BondOrder
from so2_proj.bondorder import channel_matrices
from so2_proj.pyscf import atomic_numbers
from so2_proj.realspace import realspace_channel_weights

ROOT = Path(__file__).resolve().parent
GRID = dict(nz=160, nrho=80, nphi=64, pad=8.0, lmax=3)
FINE = dict(nz=240, nrho=120, nphi=96, pad=10.0, lmax=3)
log = logging.getLogger("manuscript")


def setup_logging():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(message)s")
    np.set_printoptions(precision=6, suppress=True, linewidth=120)


def read_xyz(name):
    lines = (ROOT / "geometry" / f"{name}.xyz").read_text().splitlines()[2:]
    return [(f[0], tuple(map(float, f[1:4]))) for f in map(str.split, lines) if f]


def write_xyz(name, mol, comment):
    rows = [f"{mol.atom_symbol(i)} {x:.8f} {y:.8f} {z:.8f}"
            for i, (x, y, z) in enumerate(mol.atom_coords(unit="Angstrom"))]
    (ROOT / "geometry" / f"{name}.xyz").write_text("\n".join([str(mol.natm), comment, *rows]) + "\n")


def rks(mol, xc="pbe0", level=4):
    mf = dft.RKS(mol, xc=xc).density_fit()
    mf.grids.level = level
    mf.conv_tol = 1e-10
    return mf


def reflection_odd(mol, C, A, B, grid=GRID):
    """B1 channels from occupied orbitals odd under reflection in the molecular plane."""
    R = mol.atom_coords() - mol.atom_coords().mean(axis=0)
    _, s, vt = np.linalg.svd(R)
    assert s[2] < 1e-3, "the molecule is not planar"
    normal, center = vt[2], mol.atom_coords().mean(axis=0)
    pts = np.random.default_rng(1).normal(size=(4000, 3)) * 2.5 + center
    mirrored = pts - 2 * np.outer((pts - center) @ normal, normal)
    a, b = (mol.eval_gto("GTOval_sph", p) @ C for p in (pts, mirrored))
    parity = np.linalg.lstsq(a, b, rcond=None)[0]
    values, vectors = np.linalg.eigh((parity + parity.T) / 2)
    assert np.allclose(np.abs(values), 1, atol=1e-3), values
    odd = C @ vectors[:, values < 0]
    W = realspace_channel_weights(lambda p: mol.eval_gto("GTOval_sph", p) @ odd, mol.atom_coords(),
                                  atomic_numbers(mol), A, B, cell="full", **grid)["full"]
    return channel_matrices(W[0], W[1], 2 * np.eye(odd.shape[1]))[0]


def save(folder, name, data):
    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x.item() if isinstance(x, np.generic) else x
    path = ROOT / folder / f"{name}.json"
    path.write_text(json.dumps(plain(data), indent=1))
    log.info("wrote %s", path)


def analyze_occupied(mol, C, pairs, grids=("GRID",)):
    """Becke B1 channels of a closed-shell determinant from its occupied orbitals only.

    Same integrals as BondOrder.one_body, without the unoccupied AO directions.
    """
    P, out = 2 * np.eye(C.shape[1]), []
    for A, B in pairs:
        for label in grids:
            t = time.time()
            W = realspace_channel_weights(lambda p: mol.eval_gto("GTOval_sph", p) @ C, mol.atom_coords(),
                                          atomic_numbers(mol), A, B, cell="full",
                                          **dict(GRID=GRID, FINE=FINE)[label])
            M = channel_matrices(*W["full"], P)[0]
            total = channel_matrices(*(w[None] for w in W["full_total"]), P)[0][0, 0]
            assert abs(M.sum() - total) < 1e-8
            error = np.abs(W["overlap"] - np.eye(len(P))).max()
            log.info("%d-%d %s total %.5f ss %.5f pp %.5f sp %.5f/%.5f overlap error %.1e (%.0f s)\n%s", A, B,
                     label, M.sum(), M[0, 0], M[1, 1], M[0, 1], M[1, 0], error, time.time() - t, M)
            out.append(dict(A=A, B=B, grid=label, b1=M, total=total, overlap_error=error))
    return out


def analyze(mol, dm1, pairs, grids=("GRID",), **options):
    """One-electron channel matrices for several bonds; checks the sum rule."""
    out = []
    for A, B in pairs:
        for label in grids:
            t = time.time()
            bo = BondOrder(mol, A, B, **dict(dict(GRID=GRID, FINE=FINE)[label], **options))
            M = bo.one_body(dm1)
            report = bo.analyze()
            assert abs(report["sum_error"]) < 1e-8
            log.info("%d-%d %s total %.5f ss %.5f pp %.5f sp %.5f/%.5f (%.0f s)\n%s", A, B, label,
                     M.sum(), M[0, 0], M[1, 1], M[0, 1], M[1, 0], time.time() - t, M)
            out.append(dict(A=A, B=B, grid=label, b1=M, total=report["total"],
                            overlap_error=report["diagnostics"]["overlap_error"], **options))
    return out
