"""Unit conversion constants used by gqteaMD."""

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM

# Converts F[eV/angstrom] / m[amu] into acceleration[angstrom/fs^2].
EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2 = 0.009648533212331

BOLTZMANN_EV_PER_K = 8.617333262145e-5

# Reduced Planck constant in electronvolt-femtoseconds, used to propagate the
# electronic wavefunction amplitudes during surface-hopping dynamics.
HBAR_EV_FS = 0.6582119569509065
