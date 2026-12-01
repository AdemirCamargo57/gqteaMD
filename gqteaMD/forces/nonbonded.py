"""The nonbonded pair pipeline shared by the classical and UFF providers.

Candidate pairs (i < j, from a neighbor list or all pairs) get two scales: one for Lennard-Jones
and one for Coulomb, 0 for an excluded pair, the 1-4 scale for a 1-4 pair, else 1. A pair that
neither term counts is dropped before the zero-distance check; then the pairs beyond the cutoff
are dropped (the cutoff is inclusive)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.forces.pair_kernels import coulomb_dsf, coulomb_plain, pair_displacements, reduce_pairs
from gqteaMD.forces.topology import normalize_pair

NONBONDED_EXCLUSION_POLICIES = {"none", "exclude_12", "exclude_12_13"}
COULOMB_METHODS = {"plain", "dsf"}


@dataclass(frozen=True)
class NonbondedPairs:
    """Pairs within the cutoff that count for LJ or Coulomb: indices (i < j), minimum-image
    d = r_i - r_j, and the scale of each pair for each term (0 where that term skips it)."""

    i: np.ndarray
    j: np.ndarray
    d: np.ndarray
    lj_scale: np.ndarray
    coulomb_scale: np.ndarray


def pair_keys(pairs: Iterable[tuple[int, int]], natoms: int) -> np.ndarray:
    """Sorted int64 keys a * natoms + b (a < b) of unordered atom pairs."""
    return np.array(sorted({a * natoms + b for a, b in (normalize_pair(p, q) for p, q in pairs)}), dtype=np.int64)


def excluded_pairs(policy: str, bonds, angles) -> set[tuple[int, int]]:
    """The pairs a nonbonded_exclusions policy removes: 1-2 (bonds) and, for exclude_12_13, 1-3 (angle ends)."""
    if policy not in NONBONDED_EXCLUSION_POLICIES:
        raise ValueError(f"nonbonded_exclusions must be one of {sorted(NONBONDED_EXCLUSION_POLICIES)}")
    excluded: set[tuple[int, int]] = set()
    if policy in {"exclude_12", "exclude_12_13"}:
        excluded |= {normalize_pair(a, b) for a, b in bonds}
    if policy == "exclude_12_13":
        excluded |= {normalize_pair(a, c) for a, _b, c in angles}
    return excluded


def one_four_pairs(torsions) -> set[tuple[int, int]]:
    """The end atoms of every torsion i-j-k-l: the 1-4 pairs."""
    return {normalize_pair(a, d) for a, _b, _c, d in torsions}


def select_pairs(
    cell: Cell,
    positions: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    *,
    excluded_keys: np.ndarray,
    one_four_keys: np.ndarray,
    lj_14_scale: float,
    coulomb_14_scale: float,
    electrostatics: bool,
    cutoff: float | None,
    label: str,
    lj_atoms: np.ndarray | None = None,
) -> NonbondedPairs:
    """The candidate pairs that LJ or Coulomb counts within the cutoff, with both scales.

    ``lj_atoms`` (per-atom bool) removes LJ from pairs with an atom that has no LJ parameters.
    A coincident pair that LJ counts names LJ in the error, else Coulomb.
    """
    natoms = len(positions)
    keys = i.astype(np.int64) * natoms + j
    excluded = np.isin(keys, excluded_keys)
    one_four = np.isin(keys, one_four_keys)

    def scales(one_four_scale: float) -> np.ndarray:
        return np.where(excluded, 0.0, np.where(one_four, one_four_scale, 1.0))

    lj_scale = scales(lj_14_scale)
    if lj_atoms is not None:
        lj_scale = np.where(lj_atoms[i] & lj_atoms[j], lj_scale, 0.0)
    coulomb_scale = scales(coulomb_14_scale) if electrostatics else np.zeros(i.size)
    keep = (lj_scale != 0.0) | (coulomb_scale != 0.0)
    i, j, lj_scale, coulomb_scale = i[keep], j[keep], lj_scale[keep], coulomb_scale[keep]
    d = pair_displacements(cell, positions, i, j)
    distance2 = np.einsum("pk,pk->p", d, d)
    coincident = distance2 == 0.0
    if np.any(coincident & (lj_scale != 0.0)):
        raise ValueError(f"{label} Lennard-Jones pair has zero atom-atom distance")
    if np.any(coincident & (coulomb_scale != 0.0)):
        raise ValueError(f"{label} Coulomb pair has zero atom-atom distance")
    if cutoff is not None:
        inside = distance2 <= cutoff**2
        i, j, d, lj_scale, coulomb_scale = i[inside], j[inside], d[inside], lj_scale[inside], coulomb_scale[inside]
    return NonbondedPairs(i, j, d, lj_scale, coulomb_scale)


def coulomb_energy(
    natoms: int, pairs: NonbondedPairs, charges: np.ndarray, method: str, alpha: float, cutoff: float | None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Coulomb energy, forces and virial of the pairs (plain 1/r or damped shifted force)."""
    use = pairs.coulomb_scale != 0.0
    i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.coulomb_scale[use]
    charge_products = scale * charges[i] * charges[j]
    if method == "dsf":
        assert cutoff is not None  # the providers check this when they are built
        pair_energy, pair_force = coulomb_dsf(d, charge_products, alpha, cutoff)
    else:
        pair_energy, pair_force = coulomb_plain(d, charge_products)
    return reduce_pairs(natoms, i, j, d, pair_energy, pair_force)
