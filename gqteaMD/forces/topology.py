"""Bond graphs: bond detection from covalent radii and the angles, torsions and inversions a bond list implies (shared by the UFF and classical providers)."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.forces.uff_parameters import COVALENT_RADII


def normalize_pair(atom_i: int, atom_j: int) -> tuple[int, int]:
    """Return a deterministic unordered atom pair."""
    return (atom_i, atom_j) if atom_i <= atom_j else (atom_j, atom_i)


def validate_atom_index(atom: int, natoms: int, interaction: str, label: str = "UFF") -> None:
    """Validate an atom index used by a topology interaction."""
    if atom < 0 or atom >= natoms:
        raise ValueError(f"{label} {interaction} atom index {atom} is out of range for {natoms} atoms")


def neighbors_by_atom(natoms: int, bonds: list[tuple[int, int]], label: str = "UFF") -> list[set[int]]:
    """Return bonded-neighbor sets for each atom."""
    neighbors = [set() for _ in range(natoms)]
    for atom_i, atom_j in bonds:
        validate_atom_index(atom_i, natoms, "bond", label)
        validate_atom_index(atom_j, natoms, "bond", label)
        if atom_i == atom_j:
            raise ValueError(f"{label} bond cannot connect an atom to itself")
        neighbors[atom_i].add(atom_j)
        neighbors[atom_j].add(atom_i)
    return neighbors


def detect_bonds(
    system: System, state: State, bond_detection_scale: float = 1.2, label: str = "UFF"
) -> list[tuple[int, int]]:
    """Detect covalent bonds from element radii and current distances."""
    bonds: list[tuple[int, int]] = []
    for atom_i, atom_j in combinations(range(system.natoms), 2):
        symbol_i = system.symbols[atom_i]
        symbol_j = system.symbols[atom_j]
        if symbol_i not in COVALENT_RADII or symbol_j not in COVALENT_RADII:
            raise ValueError(f"{label} has no bond-detection radius for {symbol_i}-{symbol_j}")

        displacement = system.cell.minimum_image_displacement(state.positions[atom_i] - state.positions[atom_j])
        distance = float(np.linalg.norm(displacement))
        threshold = bond_detection_scale * (COVALENT_RADII[symbol_i] + COVALENT_RADII[symbol_j])
        if 0.1 < distance <= threshold:
            bonds.append((atom_i, atom_j))
    return bonds


def generate_angles(natoms: int, bonds: list[tuple[int, int]], label: str = "UFF") -> list[tuple[int, int, int]]:
    """Generate all unique bonded angles from the bond graph."""
    neighbors = neighbors_by_atom(natoms, bonds, label)

    angles: list[tuple[int, int, int]] = []
    for center, center_neighbors in enumerate(neighbors):
        for atom_i, atom_k in combinations(sorted(center_neighbors), 2):
            angles.append((atom_i, center, atom_k))
    return angles


def generate_torsions(
    natoms: int, bonds: list[tuple[int, int]], label: str = "UFF"
) -> list[tuple[int, int, int, int]]:
    """Generate unique torsions from the bond graph."""
    neighbors = neighbors_by_atom(natoms, bonds, label)
    torsions: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for atom_j, atom_k in sorted(normalize_pair(atom_i, atom_j) for atom_i, atom_j in bonds):
        for atom_i in sorted(neighbors[atom_j] - {atom_k}):
            for atom_l in sorted(neighbors[atom_k] - {atom_j}):
                if len({atom_i, atom_j, atom_k, atom_l}) != 4:
                    continue
                torsion = (atom_i, atom_j, atom_k, atom_l)
                reverse = (atom_l, atom_k, atom_j, atom_i)
                canonical = min(torsion, reverse)
                if canonical in seen:
                    continue
                seen.add(canonical)
                torsions.append(torsion)
    return torsions


def generate_inversions(
    natoms: int, bonds: list[tuple[int, int]], label: str = "UFF"
) -> list[tuple[int, int, int, int]]:
    """Generate inversion centers as center-neighbor-neighbor-neighbor tuples."""
    neighbors = neighbors_by_atom(natoms, bonds, label)
    inversions: list[tuple[int, int, int, int]] = []
    for center, center_neighbors in enumerate(neighbors):
        if len(center_neighbors) != 3:
            continue
        atom_i, atom_j, atom_k = sorted(center_neighbors)
        inversions.append((center, atom_i, atom_j, atom_k))
    return inversions
