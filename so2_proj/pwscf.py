"""One-body channel bond orders for molecules calculated with pyscf-forge pwscf."""

import numpy as np

from .base import BaseBondOrder
from .bondorder import channel_matrices, total_bond_orders
from .realspace import realspace_channel_weights


class BondOrderForPWSCF(BaseBondOrder):
    """Use a converged restricted Gamma-point ``PWKRHF`` or ``PWKRKS`` object.

    The molecule must sit in an orthorhombic vacuum box that contains the whole
    integration cylinder. ``h_fine`` (bohr) sets the interpolation grid.
    Occupied orbitals are those of the pseudopotential calculation.
    """

    def __init__(self, source, A, B, **parameters):
        from ._pwscf_adapter import geometry

        coords, charges = geometry(source)
        super().__init__(source, A, B, coords=coords, charges=charges, **parameters)

    def one_body(self):
        """Return the B1 channel matrix, including the final remainder channel."""
        from ._gpaw_adapter import check_cylinder
        from ._pwscf_adapter import PWOrbitals, geometry, occupied_state

        self._validate_parameters()
        if self.partition != "becke":
            raise NotImplementedError("The pwscf interface supports the Becke partition only")
        self.coords, self.charges = geometry(self.source)
        coeff, basis, occupations, lengths = occupied_state(self.source)
        grid = self._grid_options()
        check_cylinder(self.coords, self.A, self.B, lengths, grid["pad"])
        orbitals = PWOrbitals(coeff, basis, self.source.wf_mesh, lengths, self.h_fine)
        weights = realspace_channel_weights(
            orbitals, self.coords, self.charges, self.A, self.B, lmax=self.lmax,
            becke_k=self.becke_k, becke_adjust=self.becke_adjust, cell=self.cell, **grid)
        density = np.diag(occupations)
        matrix = channel_matrices(*weights[self.cell], density)[0]
        total = total_bond_orders(*weights[self.cell + "_total"], density)[0]
        gram = weights["overlap"]
        diagnostics = dict(
            orbital_basis="plane-wave pseudo-orbitals",
            valence_electrons=float(occupations.sum()),
            overlap_error=float(np.max(np.abs(gram - np.eye(len(gram))))),
            reality_error=orbitals.reality_error,
            fine_grid_shape=orbitals.shape.copy(), fine_grid_spacing=orbitals.spacing.copy(),
            npoints=weights["npoints"])
        return self._record(matrix, total, diagnostics, kind="one_body")

    def two_body(self, *args, **kwargs):
        raise NotImplementedError("The pwscf interface supports one-body bond orders only")
