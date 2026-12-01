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
    cross = np.cross(u, v)
    sine_raw = np.sqrt(np.einsum("pk,pk->p", cross, cross)) / (norm_u * norm_v)
    cosine = np.einsum("pk,pk->p", u, v) / (norm_u * norm_v)
    theta = np.arctan2(sine_raw, cosine)
    sine = np.maximum(sine_raw, MINIMUM_SIN_ANGLE)
    delta = theta - theta0
    energy = 0.5 * k_const * delta * delta
    prefactor = (k_const * delta / sine)[:, None]
    force_i = prefactor * (v / (norm_u * norm_v)[:, None] - cosine[:, None] * u / (norm_u * norm_u)[:, None])
    force_k = prefactor * (u / (norm_u * norm_v)[:, None] - cosine[:, None] * v / (norm_v * norm_v)[:, None])
    force_j = -force_i - force_k
    forces = _scatter(natoms, i, force_i) + _scatter(natoms, j, force_j) + _scatter(natoms, k, force_k)
    virial = u.T @ force_i + v.T @ force_k
    return float(np.sum(energy)), forces, virial


def dihedral_angles(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, l: np.ndarray,
    label: str = "Classical",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dihedral angles phi of i-j-k-l (trans = pi) and dphi/dr for the four atoms.

    Minimum-image chain: i and k relative to j, l relative to k. The gradient is the closed form
    of Blondel and Karplus (J. Comput. Chem. 17, 1132, 1996): with F = r_i - r_j, G = r_j - r_k,
    H = r_l - r_k, A = F x G, B = H x G, dphi/dr_i = -|G|/A^2 A, dphi/dr_l = |G|/B^2 B, and the
    central atoms take the rest (no net force, no torque). phi is computed exactly as UFF's
    _dihedral_rad does. Where three atoms are (nearly) collinear the gradient is undefined: it is
    zero there and valid is False (UFF then skips the force, as before).
    """
    m = len(i)
    if m == 0:
        return np.zeros(0), np.zeros((0, 4, 3)), np.zeros(0, dtype=bool)
    p_j = positions[j]
    p_i = p_j + cell.minimum_image_displacement(positions[i] - p_j)
    p_k = p_j + cell.minimum_image_displacement(positions[k] - p_j)
    p_l = p_k + cell.minimum_image_displacement(positions[l] - p_k)
    f, g, h = p_i - p_j, p_j - p_k, p_l - p_k
    g_norm = np.sqrt(np.einsum("pk,pk->p", g, g))
    if np.any(g_norm == 0.0):
        raise ValueError(f"{label} dihedral has zero central-bond distance")
    b1_unit = -g / g_norm[:, None]
    v = f - np.einsum("pk,pk->p", f, b1_unit)[:, None] * b1_unit
    w = h - np.einsum("pk,pk->p", h, b1_unit)[:, None] * b1_unit
    x = np.einsum("pk,pk->p", v, w)
    y = np.einsum("pk,pk->p", np.cross(b1_unit, v), w)
    a, b = np.cross(f, g), np.cross(h, g)
    a2, b2 = np.einsum("pk,pk->p", a, a), np.einsum("pk,pk->p", b, b)
    valid = (a2 >= 1.0e-20) & (b2 >= 1.0e-20)
    phi = np.arctan2(y, x)  # atan2(0, 0) = 0 where v or w vanishes: UFF's _dihedral_rad exactly
    gradient = np.zeros((m, 4, 3))
    safe_a2, safe_b2 = np.where(valid, a2, 1.0), np.where(valid, b2, 1.0)
    grad_i = -(g_norm / safe_a2)[:, None] * a
    grad_l = (g_norm / safe_b2)[:, None] * b
    fg = (np.einsum("pk,pk->p", f, g) / (safe_a2 * g_norm))[:, None]
    hg = (np.einsum("pk,pk->p", h, g) / (safe_b2 * g_norm))[:, None]
    gradient[:, 0] = grad_i
    gradient[:, 1] = -grad_i + fg * a - hg * b
    gradient[:, 2] = -grad_l - fg * a + hg * b
    gradient[:, 3] = grad_l
    gradient[~valid] = 0.0
    return phi, gradient, valid


def periodic_torsions(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, l: np.ndarray,
    k_const: np.ndarray, n: np.ndarray, phase: np.ndarray, label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum k [1 + cos(n phi - phase)] over torsion terms (one row per term)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    phi, gradient, _valid = dihedral_angles(cell, positions, i, j, k, l, label)
    argument = n * phi - phase
    energy = k_const * (1.0 + np.cos(argument))
    d_energy = -k_const * n * np.sin(argument)  # dE/dphi
    term_forces = -d_energy[:, None, None] * gradient  # (m, 4, 3)
    forces = np.zeros((natoms, 3))
    for slot, atoms in enumerate((i, j, k, l)):
        forces += _scatter(natoms, atoms, term_forces[:, slot])
    p_j = positions[j]
    r_ji = cell.minimum_image_displacement(positions[i] - p_j)
    r_jk = cell.minimum_image_displacement(positions[k] - p_j)
    r_jl = r_jk + cell.minimum_image_displacement(positions[l] - positions[k])
    virial = r_ji.T @ term_forces[:, 0] + r_jk.T @ term_forces[:, 2] + r_jl.T @ term_forces[:, 3]
    return float(np.sum(energy)), forces, virial
