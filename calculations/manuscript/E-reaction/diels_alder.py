"""Channels of the reacting C-C bonds of cyclopentadiene + acrylonitrile on the IRC geometries.

B3LYP/6-31G* with Cartesian d functions and IEFPCM water, the level of the IRC.
python diels_alder.py {check irc|fine|gas|pbe0 | FIRST STEP}
"""
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.data.radii import BOHR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, analyze_occupied, log, rks, save, setup_logging  # noqa: E402

# Zero-based: forming (CH2 end, CHCN end), diene double bonds, central diene bond, dienophile.
BONDS = {"forming-CH2": (5, 13), "forming-CHCN": (2, 11), "diene-34": (2, 3), "diene-56": (4, 5),
         "diene-45": (3, 4), "dienophile": (11, 13)}
UFF = {1: 2.886, 6: 3.851, 7: 3.660}


def frames():
    lines = (ROOT / "E-reaction" / "irc.xyz").read_text().splitlines()
    n = int(lines[0])
    for i in range(0, len(lines), n + 2):
        s, e = (float(f.split("=")[1]) for f in lines[i + 1].split()[:2])
        yield s, e, "\n".join(lines[i + 2:i + 2 + n])


def scf(atom, xc="b3lyp", basis="6-31g*", cart=True, water=True):
    mol = gto.M(atom=atom, basis=basis, cart=cart, verbose=3)
    mf = rks(mol, xc)
    if cart:
        mf = mf.undo_df()
    if water:
        mf = mf.PCM()
        mf.with_solvent.method = "IEF-PCM"
        mf.with_solvent.eps = 78.3553
        radii = np.zeros(120)
        for z, x in UFF.items():
            radii[z] = 1.1 * x / 2 / BOHR
        mf.with_solvent.radii_table = radii
    mf.kernel()
    assert mf.converged
    return mf


def channels(mf, grids=("GRID",)):
    return dict(zip(BONDS, analyze_occupied(mf.mol, mf.mo_coeff[:, mf.mo_occ > 0], BONDS.values(), grids)))


if __name__ == "__main__":
    setup_logging()
    path = list(frames())
    if sys.argv[1] == "check":
        name = sys.argv[2]
        s, e, atom = min(path, key=lambda f: abs(f[0]))
        options = dict(irc={}, fine={}, gas=dict(water=False),
                       pbe0=dict(xc="pbe0", basis="cc-pvtz", cart=False, water=False))[name]
        t = time.time()
        mf = scf(atom, **options)
        log.info("%s E %.8f, minus Gaussian %.2e (%.0f s)", name, mf.e_tot, mf.e_tot - e, time.time() - t)
        bonds = channels(mf, ("FINE",) if name == "fine" else ("GRID",))
        save("E-reaction", f"check-{name}", dict(energy=mf.e_tot, bonds=bonds))
        log.info("total time %.0f s", time.time() - t)
    else:
        first, step = map(int, sys.argv[1:3])
        rows = []
        for i in range(first, len(path), step):
            t = time.time()
            s, e, atom = path[i]
            mf = scf(atom)
            log.info("point %d s %.4f E - Gaussian %.2e", i, s, mf.e_tot - e)
            rows.append(dict(index=i, s=s, energy=mf.e_tot, gaussian=e, bonds=channels(mf)))
            save("E-reaction", f"irc-{first}", rows)
            log.info("point %d done (%.0f s)", i, time.time() - t)
