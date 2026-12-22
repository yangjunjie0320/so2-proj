"""Ethylene PBE0/cc-pVTZ Becke channels with and without the atomic-size adjustment."""
import sys
from pathlib import Path

from pyscf import gto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import analyze, read_xyz, rks, save, setup_logging  # noqa: E402

if __name__ == "__main__":
    setup_logging()
    mol = gto.M(atom=read_xyz("ethylene"), basis="cc-pvtz", verbose=3)
    mf = rks(mol).run()
    assert mf.converged
    save("SI", "size-adjustment", {str(a): analyze(mol, mf.make_rdm1(), [(0, 1)], becke_adjust=a)[0]
                                   for a in (True, False)})
