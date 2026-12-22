"""Atomic numbers and plane-wave orbitals in pseudopotential calculations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from so2_proj import BondOrder

GRID = dict(nz=64, nrho=32, nphi=16, pad=4.0)


@pytest.mark.parametrize("kwargs, expected", [
    (dict(atom="Re 0 0 0; Cl 0 0 2.3", basis="def2-svp", ecp={"Re": "def2-svp"}, charge=0), [75, 17]),
    (dict(atom="C 0 0 0; O 0 0 1.13", basis="gth-szv", pseudo="gth-pbe"), [6, 8]),
])
def test_becke_radii_use_the_element_not_the_effective_charge(kwargs, expected):
    mol = gto.M(verbose=0, spin=None, **kwargs)
    assert list(mol.atom_charges()) != expected
    assert list(BondOrder(mol, 0, 1).charges) == expected


def test_plane_wave_orbitals_reproduce_the_gaussian_channels():
    pytest.importorskip("pyscf.pbc.pwscf")
    from pyscf.pbc import gto as pbcgto
    from pyscf.pbc.pwscf import khf, pw_helper

    box, shift = 24.0, 12.0
    atoms = [("C", (0, 0, -1.266)), ("C", (0, 0, 1.266)),
             ("H", (1.74, 0, -2.324)), ("H", (-1.74, 0, -2.324)),
             ("H", (1.74, 0, 2.324)), ("H", (-1.74, 0, 2.324))]
    atoms = [(s, np.add(r, shift)) for s, r in atoms]
    options = dict(atom=atoms, unit="B", basis="gth-szv", pseudo="gth-pbe", verbose=0)
    mol = gto.M(**options)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    reference = BondOrder(mol, 0, 1, **GRID).one_body(mf.make_rdm1())

    cell = pbcgto.M(a=np.eye(3) * box, mesh=[81] * 3, **options)
    pw = khf.PWKRHF(cell)
    nocc = mol.nelectron // 2
    coeff = pw_helper.get_C_ks_G(cell, pw.kpts, [mf.mo_coeff[:, :nocc].astype(complex)], [nocc])[0]
    # Mix the bands with an arbitrary complex unitary, as a degenerate solver may do.
    rng = np.random.default_rng(3)
    unitary, _ = np.linalg.qr(rng.normal(size=(nocc, nocc)) + 1j * rng.normal(size=(nocc, nocc)))
    pw.mo_coeff, pw.mo_occ, pw.converged = [unitary @ coeff], [np.full(nocc, 2.0)], True
    analysis = BondOrder(pw, 0, 1, h_fine=0.12, **GRID)
    assert_allclose(analysis.one_body(), reference, atol=2e-4)
    assert analysis.analyze()["diagnostics"]["reality_error"] < 1e-5
