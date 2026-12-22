"""Ethylene with GTH-PBE pseudopotentials in plane waves or Gaussians.

python plane_wave.py pw XC ECUT_HARTREE BOX_BOHR H_FINE | gto XC BASIS
"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import dft, gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import log, read_xyz, save, setup_logging  # noqa: E402
from so2_proj import BondOrder  # noqa: E402

GRID = dict(nz=160, nrho=80, nphi=32, pad=6.0, lmax=3)

if __name__ == "__main__":
    setup_logging()
    kind, xc = sys.argv[1:3]
    atoms = read_xyz("ethylene")
    pairs = [i for i, a in enumerate(atoms) if a[0] == "C"]
    t = time.time()
    if kind == "gto":
        basis = sys.argv[3]
        mol = gto.M(atom=atoms, basis=basis, pseudo="gth-pbe", verbose=4)
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 5
        mf.run(conv_tol=1e-10)
        assert mf.converged
        bo = BondOrder(mol, *pairs, **GRID)
        M, tag, extra = bo.one_body(mf.make_rdm1()), f"gto-{xc}-{basis}", dict(basis=basis)
    else:
        from pyscf.pbc import gto as pbcgto
        from pyscf.pbc.pwscf import krks
        ecut, box, h = map(float, sys.argv[3:6])
        cell = pbcgto.M(atom=[(s, np.add(r, box / 2 * 0.529177210903)) for s, r in atoms], a=np.eye(3) * box * 0.529177210903,
                        basis="gth-dzvp", pseudo="gth-pbe", verbose=4, precision=1e-8, max_memory=40000)
        mf = krks.PWKRKS(cell, xc=xc, ecut_wf=ecut, ecut_rho=4 * ecut)
        mf.conv_tol, mf.conv_tol_davidson, mf.conv_tol_band = 1e-7, 1e-8, 1e-5
        mf.kernel()
        assert mf.converged
        log.info("SCF %.0f s, mesh %s", time.time() - t, mf.wf_mesh)
        bo = BondOrder(mf, *pairs, h_fine=h, **GRID)
        M, tag = bo.one_body(), f"pw-{xc}-{ecut:g}-{box:g}-{h:g}"
        extra = dict(ecut=ecut, box=box, h_fine=h, mesh=np.asarray(mf.wf_mesh))
    r = bo.analyze()
    log.info("%s E %.7f total %.5f ss %.5f pp %.5f (%.0f s)\n%s", tag, mf.e_tot, M.sum(), M[0, 0], M[1, 1],
             time.time() - t, M)
    save("B-basis", tag, dict(kind=kind, xc=xc, energy=mf.e_tot, b1=M, total=r["total"],
                              diagnostics=r["diagnostics"], **extra))
