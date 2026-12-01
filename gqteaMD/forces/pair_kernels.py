"""Vectorized pair interactions over arrays of atom pairs.

Each kernel takes the minimum-image vectors d = r_i - r_j of the pairs (shape (n, 3)) and per-pair
parameters, and returns the per-pair energies (n,) and the force on atom i of every pair (n, 3);
the force on atom j is the opposite. ``reduce_pairs`` sums them into the total energy, per-atom
forces and the virial tensor sum d (x) f (the quantity the pressure needs, Stage C).

Kernels do not guard r = 0: callers remove (or refuse) zero-distance pairs first; the providers
raise a clear error for coincident atoms.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfc

from gqteaMD.core.cell import Cell
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2


def pair_displacements(cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Minimum-image vectors r_i - r_j for the pairs (i, j)."""
    return cell.minimum_image_displacement(positions[i] - positions[j])


def reduce_pairs(
    natoms: int,
    i: np.ndarray,
    j: np.ndarray,
    d: np.ndarray,
    pair_energy: np.ndarray,
    pair_force: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Total energy, per-atom forces (f on i, -f on j) and the virial sum_p d_p (x) f_p."""
    forces = np.zeros((natoms, 3))
    for axis in range(3):
        forces[:, axis] = np.bincount(i, pair_force[:, axis], natoms) - np.bincount(j, pair_force[:, axis], natoms)
    virial = np.asarray(d, dtype=float).T @ np.asarray(pair_force, dtype=float)
    return float(np.sum(pair_energy)), forces, virial


def _distance2(d: np.ndarray) -> np.ndarray:
    return np.einsum("pk,pk->p", d, d)


def lennard_jones_12_6(d: np.ndarray, epsilon: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4 eps [(sigma/r)^12 - (sigma/r)^6] per pair, and the force on atom i."""
    inverse_r2 = 1.0 / _distance2(d)
    sigma6 = (sigma * sigma * inverse_r2) ** 3
    sigma12 = sigma6 * sigma6
    energy = 4.0 * epsilon * (sigma12 - sigma6)
    force = (24.0 * epsilon * (2.0 * sigma12 - sigma6) * inverse_r2)[:, None] * d
    return energy, force


def uff_lennard_jones(
    d: np.ndarray, x: np.ndarray, depth: np.ndarray, shift_cutoff: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """UFF's D [(x/r)^12 - 2 (x/r)^6] per pair (optionally shifted to zero at shift_cutoff)."""
    distance = np.sqrt(_distance2(d))
    ratio6 = (x / distance) ** 6
    energy = depth * (ratio6 * ratio6 - 2.0 * ratio6)
    if shift_cutoff is not None:
        cutoff_ratio6 = (x / shift_cutoff) ** 6
        energy = energy - depth * (cutoff_ratio6 * cutoff_ratio6 - 2.0 * cutoff_ratio6)
    force = (12.0 * depth * (x**12 / distance**14 - x**6 / distance**8))[:, None] * d
    return energy, force


def coulomb_plain(d: np.ndarray, charge_products: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """k q_i q_j / r per pair, and the force on atom i."""
    distance2 = _distance2(d)
    distance = np.sqrt(distance2)
    prefactor = COULOMB_EV_ANGSTROM_PER_E2 * charge_products
    return prefactor / distance, (prefactor / (distance2 * distance))[:, None] * d


def coulomb_dsf(
    d: np.ndarray, charge_products: np.ndarray, alpha: float, cutoff: float
) -> tuple[np.ndarray, np.ndarray]:
    """Damped shifted-force Coulomb (Fennell and Gezelter, J. Chem. Phys. 124, 234104, 2006).

    E(r) = k q_i q_j [erfc(a r)/r - erfc(a R_c)/R_c + C (r - R_c)] for r <= R_c, with
    C = erfc(a R_c)/R_c^2 + (2a/sqrt(pi)) exp(-a^2 R_c^2)/R_c, so that energy and force are
    zero at the cutoff. The caller passes only pairs within the cutoff. alpha = 0 gives the
    shifted-force Coulomb potential.
    """
    distance2 = _distance2(d)
    distance = np.sqrt(distance2)
    gaussian_factor = 2.0 * alpha / np.sqrt(np.pi)
    shift_force = erfc(alpha * cutoff) / cutoff**2 + gaussian_factor * np.exp(-((alpha * cutoff) ** 2)) / cutoff
    prefactor = COULOMB_EV_ANGSTROM_PER_E2 * charge_products
    energy = prefactor * (erfc(alpha * distance) / distance - erfc(alpha * cutoff) / cutoff + shift_force * (distance - cutoff))
    radial = prefactor * (
        erfc(alpha * distance) / distance2 + gaussian_factor * np.exp(-((alpha * distance) ** 2)) / distance - shift_force
    )
    return energy, (radial / distance)[:, None] * d
