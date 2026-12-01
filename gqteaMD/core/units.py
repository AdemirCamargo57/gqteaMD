"""Unit conversion constants used by gqteaMD."""

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM

# Converts F[eV/angstrom] / m[amu] into acceleration[angstrom/fs^2].
EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2 = 0.009648533212331

BOLTZMANN_EV_PER_K = 8.617333262145e-5

# Coulomb constant e^2 / (4 pi eps0) in eV angstrom per elementary charge squared
COULOMB_EV_ANGSTROM_PER_E2 = 14.3996454784255

# Pressure: 1 eV/angstrom^3 = 160.2176634 GPa = 1.602176634e6 bar
EV_PER_ANGSTROM3_TO_BAR = 1.602176634e6

# Density: 1 amu/angstrom^3 = 1.66053906660 g/cm^3
AMU_PER_ANGSTROM3_TO_G_PER_CM3 = 1.66053906660
