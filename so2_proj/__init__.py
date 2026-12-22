"""Molecular bond orders resolved by atomic partition and SO(2) channel."""
from .pyscf import BondOrderForPySCF

__all__ = ["BondOrder", "BondOrderForPySCF", "BondOrderForGPAW", "BondOrderForPWSCF"]
__version__ = "0.1.0"


def __getattr__(name):
    if name == "BondOrderForGPAW":
        from .gpaw import BondOrderForGPAW
        return BondOrderForGPAW
    if name == "BondOrderForPWSCF":
        from .pwscf import BondOrderForPWSCF
        return BondOrderForPWSCF
    raise AttributeError(name)


def BondOrder(source, A, B, **parameters):
    """Return a concrete analyzer for a PySCF Mole, a GPAW calculator or a pwscf object.

    Construction never runs electronic structure. Call one_body(dm1) for PySCF,
    one_body() for GPAW and pwscf, or two_body(dm2, coeff=..., dm1=...) for PySCF.
    """
    from pyscf.gto import MoleBase
    if isinstance(source, MoleBase):
        return BondOrderForPySCF(source, A, B, **parameters)
    if any(cls.__module__.startswith("gpaw.") for cls in type(source).__mro__):
        from .gpaw import BondOrderForGPAW
        return BondOrderForGPAW(source, A, B, **parameters)
    if any(cls.__module__.startswith("pyscf.pbc.pwscf.") for cls in type(source).__mro__):
        from .pwscf import BondOrderForPWSCF
        return BondOrderForPWSCF(source, A, B, **parameters)
    raise TypeError("BondOrder expects a PySCF Mole, a completed GPAW calculator or a pwscf object")
