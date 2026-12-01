"""System and state snapshots used by the MD engine."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint
from gqteaMD.core.units import (
    BOLTZMANN_EV_PER_K,
    EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2,
)


@dataclass(frozen=True)
class System:
    """Immutable atom labels, masses, cell and bond constraints shared by an MD run."""

    symbols: list[str]
    masses: np.ndarray
    cell: Cell
    constraints: tuple[BondConstraint, ...] = field(default=())

    def __post_init__(self) -> None:
        """Normalize and validate the mass array and the constraints."""
        masses = np.asarray(self.masses, dtype=float)
        if masses.shape != (len(self.symbols),):
            raise ValueError("Mass array shape must be (natoms,)")
        if np.any(masses <= 0):
            raise ValueError("All atomic masses must be positive")
        object.__setattr__(self, "masses", masses)
        constraints = tuple(self.constraints)
        pairs = [c.pair for c in constraints]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Two constraints name the same pair of atoms")
        for constraint in constraints:
            if max(constraint.pair) >= len(self.symbols):
                raise ValueError(
                    f"Constraint {constraint.atom_i}-{constraint.atom_j} names an atom beyond the "
                    f"{len(self.symbols)} atoms (indices start at 0)"
                )
        if constraints and 3 * len(self.symbols) - 3 - len(constraints) <= 0:
            raise ValueError("The constraints leave no degree of freedom to move")
        object.__setattr__(self, "constraints", constraints)

    @property
    def natoms(self) -> int:
        """Return the number of atoms in the system."""
        return len(self.symbols)

    @property
    def degrees_of_freedom(self) -> int:
        """Kinetic degrees of freedom: 3N - 3 (centre-of-mass motion removed) minus one per constraint."""
        return max(3 * self.natoms - 3 - len(self.constraints), 0)


@dataclass(frozen=True)
class State:
    """Mutable-in-time MD quantities stored as an immutable snapshot."""

    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray
    energy: float | None = None
    total_energy: float | None = None
    step: int = 0
    time_fs: float = 0.0
    image_flags: np.ndarray | None = None
    virial: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Normalize array fields and create missing image flags."""
        positions = np.asarray(self.positions, dtype=float)
        velocities = np.asarray(self.velocities, dtype=float)
        forces = np.asarray(self.forces, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("Positions must have shape (natoms, 3)")
        if velocities.shape != positions.shape:
            raise ValueError("Velocities must have the same shape as positions")
        if forces.shape != positions.shape:
            raise ValueError("Forces must have the same shape as positions")
        image_flags = self.image_flags
        if image_flags is None:
            image_flags = np.zeros_like(positions, dtype=int)
        else:
            image_flags = np.asarray(image_flags, dtype=int)
            if image_flags.shape != positions.shape:
                raise ValueError("Image flags must have the same shape as positions")

        virial = self.virial
        if virial is not None:
            virial = np.asarray(virial, dtype=float)
            if virial.shape != (3, 3):
                raise ValueError("Virial must have shape (3, 3)")

        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "velocities", velocities)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "image_flags", image_flags)
        object.__setattr__(self, "virial", virial)

    def with_updates(self, **changes: object) -> "State":
        """Return a copy of this state with selected fields replaced."""
        return replace(self, **changes)

    def unwrapped_positions(self, cell: Cell) -> np.ndarray:
        """Reconstruct continuous coordinates from wrapped positions and images."""
        return self.positions + self.image_flags * cell.lengths

    def kinetic_energy(self, masses: np.ndarray) -> float:
        """Compute kinetic energy in electronvolts from velocities and masses."""
        return float(
            0.5
            * np.sum(masses[:, None] * self.velocities**2)
            / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
        )

    def temperature(self, masses: np.ndarray, degrees_of_freedom: int | None = None) -> float:
        """Estimate instantaneous temperature from the kinetic energy.

        The kinetic degrees of freedom exclude the three center-of-mass
        translations (``3N - 3``), matching the convention used by common MD
        codes and by gqteaMD's Maxwell-Boltzmann velocity initialization. With
        bond constraints, pass ``System.degrees_of_freedom`` (``3N - 3`` minus one
        per constraint). For a single atom there are no internal degrees of
        freedom, so the temperature is reported as zero.
        """
        dof = 3 * len(masses) - 3 if degrees_of_freedom is None else int(degrees_of_freedom)
        if dof <= 0:
            return 0.0
        return 2.0 * self.kinetic_energy(masses) / (dof * BOLTZMANN_EV_PER_K)
