"""PBE0/cc-pVTZ optimization: python optimize.py NAME"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.geomopt.geometric_solver import optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import log, rks, setup_logging, write_xyz  # noqa: E402

SMILES = dict(ethane="CC", ethylene="C=C", acetylene="C#C", benzene="c1ccccc1", butadiene="C=CC=C",
              cyclopropane="C1CC1", cyclobutane="C1CCC1", cyclohexane="C1CCCCC1",
              butyne="CC#CC", cyclooctyne="C1CCCC#CCC1")
PLANAR = ("ethylene", "benzene", "butadiene")


def initial(name):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(SMILES[name]))
    ids = AllChem.EmbedMultipleConfs(m, 50, randomSeed=7)
    energies = [e for _, e in AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=5000)]
    best = ids[int(np.argmin(energies))]
    xyz = m.GetConformer(best).GetPositions()
    xyz -= xyz.mean(axis=0)
    if name in PLANAR:
        _, _, vt = np.linalg.svd(xyz)
        xyz = xyz @ vt.T
        log.info("largest out-of-plane distance removed: %.4f", np.abs(xyz[:, 2]).max())
        xyz[:, 2] = 0
    return [(a.GetSymbol(), tuple(x)) for a, x in zip(m.GetAtoms(), xyz)]


if __name__ == "__main__":
    setup_logging()
    name = sys.argv[1]
    t = time.time()
    mol = gto.M(atom=initial(name), basis="cc-pvtz", verbose=3)
    log.info("%s nao %d", name, mol.nao)
    opt = optimize(rks(mol), maxsteps=100, convergence_energy=1e-7, convergence_grms=5e-5,
                   convergence_gmax=1e-4, convergence_drms=4e-4, convergence_dmax=6e-4)
    mf = rks(opt).run()
    assert mf.converged
    write_xyz(name, opt, f"{name} PBE0/cc-pVTZ E={mf.e_tot:.8f}")
    log.info("done %s E %.8f in %.0f s", name, mf.e_tot, time.time() - t)
