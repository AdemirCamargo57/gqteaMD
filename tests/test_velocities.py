"""Tests for Maxwell-Boltzmann velocity initialization and temperature."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import (
    maxwell_boltzmann_velocities,
    remove_center_of_mass_velocity,
)


MASSES = np.array([15.999, 1.008, 1.008])


def test_maxwell_boltzmann_matches_target_temperature():
    """Rescaled velocities should report the requested temperature."""
    velocities = maxwell_boltzmann_velocities(MASSES, 300.0, seed=7)
    state = State(
        positions=np.zeros((3, 3)),
        velocities=velocities,
        forces=np.zeros((3, 3)),
    )
    assert state.temperature(MASSES) == 300.0 or abs(state.temperature(MASSES) - 300.0) < 1e-6


def test_maxwell_boltzmann_removes_center_of_mass_drift():
    """The generated velocities should carry no net momentum."""
    velocities = maxwell_boltzmann_velocities(MASSES, 500.0, seed=3)
    momentum = np.sum(MASSES[:, None] * velocities, axis=0)
    np.testing.assert_allclose(momentum, np.zeros(3), atol=1e-10)


def test_maxwell_boltzmann_is_reproducible_with_seed():
    """The same seed should produce identical velocities."""
    first = maxwell_boltzmann_velocities(MASSES, 300.0, seed=42)
    second = maxwell_boltzmann_velocities(MASSES, 300.0, seed=42)
    np.testing.assert_array_equal(first, second)


def test_zero_temperature_returns_zero_velocities():
    """A zero target temperature should produce zero velocities."""
    velocities = maxwell_boltzmann_velocities(MASSES, 0.0, seed=1)
    np.testing.assert_array_equal(velocities, np.zeros((3, 3)))


def test_remove_center_of_mass_velocity_cancels_momentum():
    """Removing center-of-mass velocity should zero the total momentum."""
    velocities = np.array([[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [0.5, -0.5, 0.3]])
    corrected = remove_center_of_mass_velocity(MASSES, velocities)
    momentum = np.sum(MASSES[:, None] * corrected, axis=0)
    np.testing.assert_allclose(momentum, np.zeros(3), atol=1e-10)


def test_temperature_uses_3n_minus_3_degrees_of_freedom():
    """Temperature should use 3N - 3 degrees of freedom."""
    system = System(["H", "H"], np.array([1.0, 1.0]), Cell(10.0, 10.0, 10.0))
    velocities = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    state = State(positions=np.zeros((2, 3)), velocities=velocities, forces=np.zeros((2, 3)))
    kinetic = state.kinetic_energy(system.masses)
    dof = 3 * system.natoms - 3
    expected = 2.0 * kinetic / (dof * 8.617333262145e-5)
    assert abs(state.temperature(system.masses) - expected) < 1e-9


def test_single_atom_temperature_is_zero():
    """A single atom has no internal degrees of freedom, so temperature is zero."""
    state = State(
        positions=np.zeros((1, 3)),
        velocities=np.array([[1.0, 2.0, 3.0]]),
        forces=np.zeros((1, 3)),
    )
    assert state.temperature(np.array([1.0])) == 0.0
