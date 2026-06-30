"""Nonadiabatic (surface-hopping) molecular dynamics for gqteaMD.

This package implements Tully's fewest-switches surface hopping (FSSH),
J. Chem. Phys. 93, 1061 (1990), following the design choices of the Newton-X
platform (Barbatti et al., J. Chem. Theory Comput. 2022, 18, 6851): a pluggable
electronic-amplitude propagator (overlap-based local diabatization or explicit
nonadiabatic-coupling vectors), pluggable decoherence corrections (SDM/ODC), and
configurable velocity rescaling after a hop.
"""
