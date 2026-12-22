# Geometries used in the manuscript

Coordinates are in Angstrom; the comment line gives the method and the energy in hartree.

| File | System | Optimization |
|---|---|---|
| `ethane`, `ethylene`, `acetylene`, `benzene`, `butadiene` | calibration and basis-set tests | PBE0/cc-pVTZ |
| `cyclopropane`, `cyclobutane`, `cyclohexane`, `butyne`, `cyclooctyne` | bent bonds | PBE0/cc-pVTZ |
| `re2cl8` | eclipsed Re2Cl8(2-) | PBE0/def2-TZVP with the Re ECP, within D4h |
| `../E-reaction/irc.xyz` | cyclopentadiene + acrylonitrile (endo), 91 points | IRC at B3LYP/6-31G*, IEFPCM water, Gaussian 16 |

In `irc.xyz` the reaction coordinate `s` (amu^1/2 bohr) runs from the reactants (negative)
through the transition state (0) to the product (positive). The path was prepared with the help of Ye Mei.

Not stored as files, because the scripts generate them:

- H2 at 0.74 Angstrom.
- Cis-bent acetylene: `../C-bent/bend.py`, from `acetylene.xyz` at fixed bond lengths.
- Twisted ethylene: `../D-twist/ethylene.py`, by rigid rotation of one CH2 group of `ethylene.xyz`.
