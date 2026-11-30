"""Initial velocity generation for molecular dynamics."""

from __future__ import annotations

import numpy as np

from gqteaMD.core.constraints import Rattle
from gqteaMD.core.units import (
    BOLTZMANN_EV_PER_K,
    EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2,
)


def remove_center_of_mass_velocity(masses: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Return velocities with the mass-weighted center-of-mass drift removed."""
    masses = np.asarray(masses, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0 or velocities.size == 0:
        return velocities
    com_velocity = np.sum(masses[:, None] * velocities, axis=0) / total_mass
    return velocities - com_velocity


def _temperature(masses: np.ndarray, velocities: np.ndarray, degrees_of_freedom: int | None = None) -> float:
    """Return the instantaneous temperature using the ``3N - 3`` convention (or the given count).

    This mirrors :meth:`gqteaMD.core.state.State.temperature` so that velocities
    rescaled here report the requested temperature in the MD log.
    """
    masses = np.asarray(masses, dtype=float)
    dof = 3 * masses.shape[0] - 3 if degrees_of_freedom is None else int(degrees_of_freedom)
    if dof <= 0:
        return 0.0
    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2) / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
    return float(2.0 * kinetic / (dof * BOLTZMANN_EV_PER_K))


def maxwell_boltzmann_velocities(
    masses: np.ndarray,
    temperature_K: float,
    *,
    seed: int | None = None,
    remove_com: bool = True,
    rescale: bool = True,
) -> np.ndarray:
    """Sample Maxwell-Boltzmann velocities in angstrom/fs for a target temperature.

    Each Cartesian velocity component is drawn from a normal distribution with
    standard deviation ``sqrt(kB * T * C / m)``, where ``C`` is the gqteaMD
    energy/mass unit conversion. When ``remove_com`` is true the net
    center-of-mass drift is removed, and when ``rescale`` is true the velocities
    are scaled so the instantaneous temperature matches ``temperature_K`` exactly.

    Pass ``seed`` for reproducible velocities.
    """
    masses = np.asarray(masses, dtype=float)
    natoms = masses.shape[0]
    if temperature_K < 0.0:
        raise ValueError("temperature_K must be non-negative")
    if natoms == 0 or temperature_K == 0.0:
        return np.zeros((natoms, 3), dtype=float)

    rng = np.random.default_rng(seed)
    sigma = np.sqrt(BOLTZMANN_EV_PER_K * temperature_K * EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2 / masses)
    velocities = rng.standard_normal((natoms, 3)) * sigma[:, None]

    if remove_com:
        velocities = remove_center_of_mass_velocity(masses, velocities)

    if rescale:
        current = _temperature(masses, velocities)
        if current > 0.0:
            velocities = velocities * np.sqrt(temperature_K / current)

    return velocities


def initial_velocities(
    system,
    positions: np.ndarray,
    temperature_K: float,
    *,
    seed: int | None = None,
    remove_com: bool = True,
) -> np.ndarray:
    """Maxwell-Boltzmann velocities for a system, consistent with its bond constraints.

    The velocities are drawn, the centre-of-mass drift is removed (``remove_com``), the component
    along every constrained bond is removed (RATTLE), and the result is rescaled to
    ``temperature_K`` over ``system.degrees_of_freedom``. Without constraints this gives exactly
    :func:`maxwell_boltzmann_velocities`.
    """
    velocities = maxwell_boltzmann_velocities(
        system.masses, temperature_K, seed=seed, remove_com=remove_com, rescale=False
    )
    if system.constraints:
        velocities = Rattle(system.constraints).apply_velocities(system.cell, system.masses, positions, velocities)
    dof = system.degrees_of_freedom
    if dof <= 0 or temperature_K == 0.0:
        return velocities
    current = _temperature(system.masses, velocities, dof)
    return velocities * np.sqrt(temperature_K / current) if current > 0.0 else velocities
