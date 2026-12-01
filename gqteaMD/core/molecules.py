"""Molecules: the connected pieces of a bond graph, rebuilt in one piece across periodic box faces."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np

from gqteaMD.core.cell import Cell


class Molecules:
    """Atoms grouped into molecules by bonds; an atom without bonds is its own molecule.

    Molecules are numbered in the order of their lowest atom index. ``local_positions`` places each
    molecule in one piece: from its lowest-index atom it follows the bonds breadth-first, putting
    each atom at the minimum-image vector from the atom it was reached from.
    """

    def __init__(self, natoms: int, bonds: Iterable[tuple[int, int]]):
        """Find the molecules and the breadth-first order that rebuilds them."""
        self.natoms = int(natoms)
        neighbors: list[list[int]] = [[] for _ in range(self.natoms)]
        self.bonds: list[tuple[int, int]] = []
        for atom_a, atom_b in bonds:
            atom_a, atom_b = int(atom_a), int(atom_b)
            if atom_a == atom_b or not (0 <= atom_a < self.natoms and 0 <= atom_b < self.natoms):
                raise ValueError(f"Invalid bond {atom_a}-{atom_b} for {self.natoms} atoms")
            neighbors[atom_a].append(atom_b)
            neighbors[atom_b].append(atom_a)
            self.bonds.append((min(atom_a, atom_b), max(atom_a, atom_b)))

        index = np.full(self.natoms, -1, dtype=np.intp)
        parent = np.full(self.natoms, -1, dtype=np.intp)
        depth = np.zeros(self.natoms, dtype=np.intp)
        count = 0
        for root in range(self.natoms):
            if index[root] >= 0:
                continue
            index[root] = count
            queue = deque([root])
            while queue:
                atom = queue.popleft()
                for other in neighbors[atom]:
                    if index[other] < 0:
                        index[other] = count
                        parent[other] = atom
                        depth[other] = depth[atom] + 1
                        queue.append(other)
            count += 1
        self.index = index
        self.count = count
        # (children, parents) per breadth-first level: each level is placed from the one before
        self._levels = [
            (np.nonzero(depth == level)[0], parent[depth == level]) for level in range(1, int(depth.max(initial=0)) + 1)
        ]

    def local_positions(self, cell: Cell, positions: np.ndarray, check: bool = False) -> np.ndarray:
        """Positions with every molecule in one piece (its first atom stays where it is).

        With ``check``, refuse a molecule bonded to its own periodic image or at least half a
        cell length wide along a periodic axis: the minimum-image convention cannot follow it,
        so intramolecular pair vectors would not match the unwrapped coordinates.
        """
        positions = np.asarray(positions, dtype=float)
        local = positions.copy()
        for children, parents in self._levels:
            local[children] = local[parents] + cell.minimum_image_displacement(positions[children] - positions[parents])
        if check:
            self._check(cell, positions, local)
        return local

    def _check(self, cell: Cell, positions: np.ndarray, local: np.ndarray) -> None:
        if self.bonds:
            atom_a, atom_b = np.array(self.bonds).T
            mismatch = (local[atom_a] - local[atom_b]) - cell.minimum_image_displacement(positions[atom_a] - positions[atom_b])
            if np.any(np.abs(mismatch) > 1.0e-6):
                raise ValueError(
                    "A molecule is bonded to its own periodic image (a chain or ring through the box): "
                    "its pressure is undefined"
                )
        lengths = cell.lengths
        for axis in range(3):
            if not cell.periodic[axis]:
                continue
            low = np.full(self.count, np.inf)
            high = np.full(self.count, -np.inf)
            np.minimum.at(low, self.index, local[:, axis])
            np.maximum.at(high, self.index, local[:, axis])
            width = high - low
            worst = int(np.argmax(width))
            if width[worst] >= 0.5 * lengths[axis]:
                raise ValueError(
                    f"Molecule {worst} spans {width[worst]:.2f} angstrom along {'xyz'[axis]}, at least half the "
                    f"cell length {lengths[axis]:g} angstrom: the minimum-image convention cannot follow it. "
                    "Use a larger cell."
                )

    def masses(self, masses: np.ndarray) -> np.ndarray:
        """Total mass of each molecule."""
        return np.bincount(self.index, weights=np.asarray(masses, dtype=float), minlength=self.count)

    def centers(self, masses: np.ndarray, local: np.ndarray) -> np.ndarray:
        """Centers of mass, from positions with every molecule in one piece."""
        return self._mass_weighted_mean(masses, local)

    def center_velocities(self, masses: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """Center-of-mass velocity of each molecule."""
        return self._mass_weighted_mean(masses, velocities)

    def _mass_weighted_mean(self, masses: np.ndarray, values: np.ndarray) -> np.ndarray:
        masses = np.asarray(masses, dtype=float)
        sums = np.stack(
            [np.bincount(self.index, weights=masses * values[:, k], minlength=self.count) for k in range(3)], axis=1
        )
        return sums / self.masses(masses)[:, None]
