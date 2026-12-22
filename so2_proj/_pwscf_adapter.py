"""Isolated adapter for Gamma-point pyscf-forge ``pbc.pwscf`` calculations.

The plane-wave coefficients follow the pwscf convention
``psi(r) = sum_G C(G) exp(iG.r) / sqrt(V)`` with ``sum_G |C(G)|**2 = 1``.
With a pseudopotential only the valence pseudo-orbitals exist, so the results
are comparable to Gaussian calculations that use the same pseudopotential.
"""

import logging

import numpy as np
from pyscf import gto
from scipy import ndimage

log = logging.getLogger(__name__)


def geometry(source):
    """Element coordinates (bohr) and atomic numbers of the pwscf cell."""
    cell = source.cell
    charges = np.array([gto.charge(cell.atom_symbol(i)) for i in range(cell.natm)], dtype=int)
    return cell.atom_coords().copy(), charges


def occupied_state(source):
    """Validate the calculation; return (G coefficients, basis, occupations, lengths)."""
    from pyscf.pbc.pwscf import khf, pw_helper

    if not isinstance(source, khf.PWKRHF):
        raise NotImplementedError("Only restricted pwscf calculations are supported")
    if source.mo_coeff is None:
        raise ValueError("Run the pwscf calculation before requesting a bond order")
    if not source.converged:
        raise ValueError("The pwscf calculation is not converged")
    kpts = np.asarray(source.kpts)
    if kpts.shape != (1, 3) or not np.allclose(kpts, 0.0, atol=1e-12):
        raise NotImplementedError("Only a single Gamma point is supported")
    occ = np.asarray(source.mo_occ[0], dtype=float)
    if not np.all(np.isclose(occ, 0.0, atol=1e-8) | np.isclose(occ, 2.0, atol=1e-8)):
        raise NotImplementedError("Only closed-shell occupations of zero or two are supported")
    if not np.isclose(occ.sum(), source.cell.nelectron, atol=1e-8):
        raise ValueError("Occupations do not sum to the electron count of the cell")
    lattice = source.cell.lattice_vectors()
    lengths = np.diag(lattice).copy()
    if not np.allclose(lattice, np.diag(lengths), atol=1e-10) or np.any(lengths <= 0):
        raise NotImplementedError("An axis-aligned orthorhombic cell is required")
    coeff = np.asarray(pw_helper.get_kcomp(source.mo_coeff, 0))[np.flatnonzero(occ > 1.0)]
    return coeff, source.get_basis_kpt(source.kpts[0]), occ[occ > 1.0], lengths


class PWOrbitals:
    """Real orthonormal occupied orbitals evaluated at arbitrary bohr points.

    The Fourier series is evaluated exactly on a fine grid by zero padding and
    then interpolated with cubic splines. Degenerate Gamma-point bands may come
    out as arbitrary complex mixtures. The occupied space is closed under
    conjugation, so its real and imaginary parts span exactly norb real
    orbitals; those replace the bands. This leaves the density unchanged.
    """

    def __init__(self, coeff, basis, mesh, lengths, h_fine):
        self.lengths = np.asarray(lengths, float)
        self.norb = len(coeff)
        mesh = np.asarray(mesh, int)
        # An odd fine grid contains no unpaired Nyquist frequency.
        self.shape = np.maximum(np.ceil(self.lengths / h_fine).astype(int), mesh) // 2 * 2 + 1
        self.spacing = self.lengths / self.shape
        index = np.arange(np.prod(mesh)) if basis is None else np.asarray(basis.indexes, dtype=int)
        freq = [np.fft.fftfreq(n, 1.0 / n).round().astype(int)[i]
                for n, i in zip(mesh, np.unravel_index(index, mesh))]
        target = tuple(f % n for f, n in zip(freq, self.shape))
        scale = np.prod(self.shape) / np.sqrt(np.prod(self.lengths))
        parts = np.empty((2 * self.norb, np.prod(self.shape)))
        for i, c in enumerate(coeff):
            padded = np.zeros(self.shape, complex)
            padded[target] = c
            psi = np.fft.ifftn(padded).ravel() * scale
            parts[2 * i], parts[2 * i + 1] = psi.real, psi.imag
        gram = parts @ parts.T * np.prod(self.spacing)
        values, vectors = np.linalg.eigh(gram)
        kept = slice(self.norb, None)
        self.reality_error = float(max(np.max(np.abs(values[kept] - 1)),
                                       np.max(np.abs(values[:self.norb]))))
        if self.reality_error > 1e-5:
            raise NotImplementedError(
                f"The occupied space is not real (deviation {self.reality_error:.2e}); "
                "converge the bands or use an odd plane-wave mesh")
        real = (vectors[:, kept] / np.sqrt(values[kept])).T @ parts
        self.coefficients = [ndimage.spline_filter(f.reshape(self.shape), order=3, mode="grid-wrap")
                             for f in real]
        log.info("pwscf fine grid %s; spacing %s bohr; %d occupied orbitals; reality error %.1e",
                 self.shape, self.spacing, self.norb, self.reality_error)

    def __call__(self, points):
        points = np.asarray(points, dtype=float)
        if np.any(points < 0) or np.any(points >= self.lengths):
            raise ValueError("Orbital evaluation points lie outside the periodic cell")
        index = (points / self.spacing).T
        return np.stack([ndimage.map_coordinates(c, index, order=3, mode="grid-wrap", prefilter=False)
                         for c in self.coefficients], axis=1)
