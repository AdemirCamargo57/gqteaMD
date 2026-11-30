"""Bond-length constraints, kept by SHAKE and RATTLE in velocity-Verlet dynamics.

A constraint fixes the distance between two atoms. RATTLE (Andersen, J. Comput. Phys. 52
(1983) 24) extends velocity Verlet with two corrections per step:

* after the positions are advanced, SHAKE iterations move each constrained pair along its bond
  of the previous step until every bond has its length again, and correct the half-step
  velocities by the same displacement divided by the time step;
* after the second half-kick, the velocity component along each constrained bond is removed.

Both corrections are internal pair forces: they conserve the total momentum and do no work, so
total energy is conserved as in unconstrained dynamics. Each constraint removes one degree of
freedom, which the temperature and the thermostat must count (System.degrees_of_freedom).

The usual use is to constrain every bond to hydrogen: the X-H stretches are the fastest motions,
so freezing them allows a time step of about 1 fs instead of 0.5 fs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.covalent_radii import COVALENT_RADII_ANGSTROM

DEFAULT_TOLERANCE = 1.0e-8  # relative bond-length error, and velocity error in 1/fs
DEFAULT_MAX_ITERATIONS = 1000


@dataclass(frozen=True)
class BondConstraint:
    """A fixed distance, in angstrom, between atoms ``atom_i`` and ``atom_j`` (0-based)."""

    atom_i: int
    atom_j: int
    length_angstrom: float

    def __post_init__(self) -> None:
        """Validate the indices and the length."""
        if int(self.atom_i) != self.atom_i or int(self.atom_j) != self.atom_j:
            raise ValueError("Constraint atom indices must be integers")
        if self.atom_i < 0 or self.atom_j < 0:
            raise ValueError("Constraint atom indices must be zero or greater")
        if self.atom_i == self.atom_j:
            raise ValueError(f"A constraint needs two different atoms, got {self.atom_i} twice")
        if not self.length_angstrom > 0.0:
            raise ValueError("A constraint length must be positive")

    @property
    def pair(self) -> tuple[int, int]:
        """The two atom indices, smaller first."""
        return (min(self.atom_i, self.atom_j), max(self.atom_i, self.atom_j))


def detect_h_bond_constraints(
    symbols: list[str], cell: Cell, positions: np.ndarray, bond_detection_scale: float = 1.2
) -> list[BondConstraint]:
    """Constrain every bond to hydrogen found in a geometry, at its length in that geometry.

    Two atoms are bonded when their distance is at most ``bond_detection_scale`` times the sum of
    their covalent radii (core/covalent_radii.py); a bond counts when at least one atom is H.
    """
    if bond_detection_scale <= 0.0:
        raise ValueError("bond_detection_scale must be positive")
    positions = np.asarray(positions, dtype=float)
    for symbol in set(symbols):
        if symbol not in COVALENT_RADII_ANGSTROM:
            raise ValueError(f"No covalent radius for element {symbol!r}")
    constraints: list[BondConstraint] = []
    for i, j in combinations(range(len(symbols)), 2):
        if "H" not in (symbols[i], symbols[j]):
            continue
        distance = float(np.linalg.norm(cell.minimum_image_displacement(positions[i] - positions[j])))
        threshold = bond_detection_scale * (COVALENT_RADII_ANGSTROM[symbols[i]] + COVALENT_RADII_ANGSTROM[symbols[j]])
        if 0.1 < distance <= threshold:
            constraints.append(BondConstraint(i, j, distance))
    return constraints


def bond_length(cell: Cell, positions: np.ndarray, atom_i: int, atom_j: int) -> float:
    """The minimum-image distance between two atoms."""
    return float(np.linalg.norm(cell.minimum_image_displacement(positions[atom_i] - positions[atom_j])))


class Rattle:
    """SHAKE position and RATTLE velocity corrections for a set of bond constraints."""

    def __init__(
        self,
        constraints: tuple[BondConstraint, ...] | list[BondConstraint],
        tolerance: float = DEFAULT_TOLERANCE,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ):
        """Store the constraints and the convergence settings."""
        if tolerance <= 0.0:
            raise ValueError("The constraint tolerance must be positive")
        if max_iterations < 1:
            raise ValueError("The constraint max_iterations must be 1 or greater")
        self.constraints = tuple(constraints)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

    def apply_positions(
        self,
        cell: Cell,
        masses: np.ndarray,
        reference_positions: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        timestep_fs: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """SHAKE: restore every bond length, moving the pairs along their reference bonds.

        ``reference_positions`` are the positions of the previous step (where the constraints
        held); the half-step ``velocities`` receive the same correction divided by the time
        step. Returns new arrays; the inputs are not changed.
        """
        positions = np.array(positions, dtype=float, copy=True)
        velocities = np.array(velocities, dtype=float, copy=True)
        inverse_masses = 1.0 / np.asarray(masses, dtype=float)
        references = [
            cell.minimum_image_displacement(reference_positions[c.atom_i] - reference_positions[c.atom_j])
            for c in self.constraints
        ]
        for _iteration in range(self.max_iterations):
            converged = True
            for constraint, reference in zip(self.constraints, references):
                i, j, length = constraint.atom_i, constraint.atom_j, constraint.length_angstrom
                bond = cell.minimum_image_displacement(positions[i] - positions[j])
                mismatch = length * length - float(np.dot(bond, bond))
                if abs(mismatch) <= 2.0 * self.tolerance * length * length:
                    continue
                converged = False
                weight = inverse_masses[i] + inverse_masses[j]
                projection = float(np.dot(reference, bond))
                if projection <= 1.0e-6 * length * length:
                    raise RuntimeError(
                        f"SHAKE failed: the bond {i}-{j} turned by about 90 degrees in one step. "
                        "Reduce the time step."
                    )
                g = mismatch / (2.0 * weight * projection)
                positions[i] += g * inverse_masses[i] * reference
                positions[j] -= g * inverse_masses[j] * reference
                velocities[i] += g * inverse_masses[i] * reference / timestep_fs
                velocities[j] -= g * inverse_masses[j] * reference / timestep_fs
            if converged:
                return positions, velocities
        raise RuntimeError(
            f"SHAKE did not converge in {self.max_iterations} iterations (tolerance {self.tolerance:g}). "
            "Reduce the time step, or check that the constraints are compatible with each other."
        )

    def apply_velocities(self, cell: Cell, masses: np.ndarray, positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """RATTLE: remove the velocity component along every constrained bond.

        Returns a new array; the input is not changed.
        """
        velocities = np.array(velocities, dtype=float, copy=True)
        inverse_masses = 1.0 / np.asarray(masses, dtype=float)
        bonds = [
            cell.minimum_image_displacement(positions[c.atom_i] - positions[c.atom_j]) for c in self.constraints
        ]
        for _iteration in range(self.max_iterations):
            converged = True
            for constraint, bond in zip(self.constraints, bonds):
                i, j = constraint.atom_i, constraint.atom_j
                bond_squared = float(np.dot(bond, bond))
                rate = float(np.dot(bond, velocities[i] - velocities[j])) / bond_squared
                if abs(rate) <= self.tolerance:
                    continue
                converged = False
                k = rate / (inverse_masses[i] + inverse_masses[j])
                velocities[i] -= k * inverse_masses[i] * bond
                velocities[j] += k * inverse_masses[j] * bond
            if converged:
                return velocities
        raise RuntimeError(
            f"RATTLE did not converge in {self.max_iterations} iterations (tolerance {self.tolerance:g}): "
            "check that the constraints are compatible with each other."
        )

    def satisfy(self, cell: Cell, masses: np.ndarray, positions: np.ndarray, velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bring a starting geometry onto the constraints, then remove bond velocities.

        For a start whose bond lengths differ from the constraint lengths (explicit lengths),
        the positions are moved along their own bonds; the velocities only lose their bond
        components.
        """
        positions, _ = self.apply_positions(cell, masses, positions, positions, np.zeros_like(positions), 1.0)
        return positions, self.apply_velocities(cell, masses, positions, velocities)

    def max_length_error(self, cell: Cell, positions: np.ndarray) -> float:
        """The largest relative bond-length error, for diagnostics and tests."""
        if not self.constraints:
            return 0.0
        return max(
            abs(bond_length(cell, positions, c.atom_i, c.atom_j) - c.length_angstrom) / c.length_angstrom
            for c in self.constraints
        )
