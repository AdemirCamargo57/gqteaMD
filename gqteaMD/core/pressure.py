"""The instantaneous molecular pressure from the virial, and the density."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from gqteaMD.core.molecules import Molecules
from gqteaMD.core.state import State, System
from gqteaMD.core.units import (
    AMU_PER_ANGSTROM3_TO_G_PER_CM3,
    EV_PER_ANGSTROM3_TO_BAR,
    EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2,
)


def require_virial(provider: object, purpose: str) -> None:
    """Refuse a force provider without a virial (only classical and UFF have one), before any force call."""
    if getattr(provider, "molecule_bonds", None) is None:
        raise ValueError(f"{purpose} needs a force provider that computes the virial (classical or uff)")


class PressureCalculator:
    """P = (2 K_com + tr W_mol) / (3 V), the molecular pressure.

    Molecules are the connected pieces of the provider's bonds and the bond constraints.
    W_mol = W - sum_i (x_i - R_mol(i)) (x) F_i, with x_i the positions with every molecule in one
    piece and R_mol its center of mass, leaves out every force within a molecule (bonded terms,
    pair terms within a molecule, and the constraint forces, which are not in F); K_com is the
    kinetic energy of the molecules' centers of mass. Its average is the pressure; for atoms
    (no bonds) it is the usual atomic pressure.
    """

    def __init__(self, system: System, bonds: Iterable[tuple[int, int]] = ()):
        """Find the molecules from the bonds plus the constraints of the system."""
        pairs = [tuple(bond) for bond in bonds] + [constraint.pair for constraint in system.constraints]
        self.molecules = Molecules(system.natoms, pairs)

    @classmethod
    def for_provider(cls, system: System, provider: object, purpose: str) -> "PressureCalculator":
        """A calculator whose molecules come from the provider's bonds (call after its first force call)."""
        require_virial(provider, purpose)
        return cls(system, provider.molecule_bonds())

    def pressure(self, system: System, state: State) -> float:
        """The instantaneous molecular pressure in eV/angstrom^3."""
        if state.virial is None:
            raise ValueError("The state has no virial: the force provider does not compute one")
        molecules = self.molecules
        local = molecules.local_positions(system.cell, state.positions, check=True)
        offsets = local - molecules.centers(system.masses, local)[molecules.index]
        molecular_virial = float(np.trace(state.virial)) - float(np.sum(offsets * state.forces))
        center_velocities = molecules.center_velocities(system.masses, state.velocities)
        twice_kinetic = float(
            np.sum(molecules.masses(system.masses)[:, None] * center_velocities**2)
            / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
        )
        return (twice_kinetic + molecular_virial) / (3.0 * system.cell.volume)

    def pressure_bar(self, system: System, state: State) -> float:
        """The instantaneous molecular pressure in bar."""
        return self.pressure(system, state) * EV_PER_ANGSTROM3_TO_BAR


def density_g_cm3(system: System) -> float:
    """Mass density of the box in g/cm^3."""
    return float(np.sum(system.masses)) / system.cell.volume * AMU_PER_ANGSTROM3_TO_G_PER_CM3
