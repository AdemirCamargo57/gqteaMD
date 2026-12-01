"""Vectorized bonded terms over arrays of terms: energy, forces and virial.

Every vector is the minimum-image one, so a molecule split across a box face is handled. The
virial of a term is sum_a (x_a - x_ref) (x) F_a over its atoms (its forces sum to zero, so the
reference atom does not matter); summed over the terms it is the bonded part of the virial
(same convention as pair_kernels.reduce_pairs: sum d (x) f)."""

from __future__ import annotations

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.forces.pair_kernels import reduce_pairs

MINIMUM_SIN_ANGLE = 1.0e-8


def _scatter(natoms: int, atoms: np.ndarray, term_forces: np.ndarray) -> np.ndarray:
    """Sum per-term forces (m, 3) onto their atoms."""
    forces = np.zeros((natoms, 3))
    for axis in range(3):
        forces[:, axis] = np.bincount(atoms, term_forces[:, axis], natoms)
    return forces


def harmonic_bonds(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, r0: np.ndarray,
    label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum 1/2 k (r - r0)^2 over the bonds (i, j)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    d = cell.minimum_image_displacement(positions[i] - positions[j])
    distance = np.sqrt(np.einsum("pk,pk->p", d, d))
    if np.any(distance == 0.0):
        raise ValueError(f"{label} bond has zero atom-atom distance")
    extension = distance - r0
    energy = 0.5 * k * extension * extension
    force = (-k * extension / distance)[:, None] * d
    return reduce_pairs(natoms, i, j, d, energy, force)


def harmonic_angles(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray,
    k_const: np.ndarray, theta0: np.ndarray, label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum 1/2 k (theta - theta0)^2 over the angles i-j-k (j the center)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    u = cell.minimum_image_displacement(positions[i] - positions[j])
    v = cell.minimum_image_displacement(positions[k] - positions[j])
    norm_u = np.sqrt(np.einsum("pk,pk->p", u, u))
    norm_v = np.sqrt(np.einsum("pk,pk->p", v, v))
    if np.any(norm_u == 0.0) or np.any(norm_v == 0.0):
        raise ValueError(f"{label} angle has zero atom-atom distance")
    cosine = np.clip(np.einsum("pk,pk->p", u, v) / (norm_u * norm_v), -1.0, 1.0)
    theta = np.arccos(cosine)
    sine = np.maximum(np.sqrt(np.maximum(1.0 - cosine * cosine, 0.0)), MINIMUM_SIN_ANGLE)
    delta = theta - theta0
    energy = 0.5 * k_const * delta * delta
    prefactor = (k_const * delta / sine)[:, None]
    force_i = prefactor * (v / (norm_u * norm_v)[:, None] - cosine[:, None] * u / (norm_u * norm_u)[:, None])
    force_k = prefactor * (u / (norm_u * norm_v)[:, None] - cosine[:, None] * v / (norm_v * norm_v)[:, None])
    force_j = -force_i - force_k
    forces = _scatter(natoms, i, force_i) + _scatter(natoms, j, force_j) + _scatter(natoms, k, force_k)
    virial = u.T @ force_i + v.T @ force_k
    return float(np.sum(energy)), forces, virial
