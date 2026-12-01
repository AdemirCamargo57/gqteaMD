"""Tests for the velocity Verlet integrator."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator


def test_velocity_verlet_advances_state():
    """One integration step should advance time, step, positions, and forces."""
    system = System(["H"], np.array([1.0]), Cell(10.0, 10.0, 10.0))
    state = State(
        positions=np.array([[1.0, 0.0, 0.0]]),
        velocities=np.array([[0.0, 0.0, 0.0]]),
        forces=np.array([[-1.0, 0.0, 0.0]]),
        energy=0.5,
    )
    provider = HarmonicForceProvider(k_ev_per_angstrom2=1.0)
    next_state = VelocityVerletIntegrator(0.1).step(system, state, provider)
    assert next_state.step == 1
    assert next_state.time_fs == 0.1
    assert next_state.positions.shape == (1, 3)
    assert next_state.forces.shape == (1, 3)


class _VirialProvider:
    """Zero forces, and a fixed virial, to see it travel."""

    def compute(self, system, state):
        from gqteaMD.forces.base import ForceResult

        return ForceResult(energy=0.0, forces=np.zeros_like(state.positions), virial=np.diag([1.0, 2.0, 3.0]))


def test_the_integrator_carries_the_providers_virial():
    from gqteaMD.core.cell import Cell
    from gqteaMD.core.state import State, System

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    state = State(np.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    updated = VelocityVerletIntegrator(0.5).step(system, state, _VirialProvider())
    np.testing.assert_array_equal(updated.virial, np.diag([1.0, 2.0, 3.0]))


def test_state_virial_is_optional_and_checked():
    from gqteaMD.core.state import State

    plain = State(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    assert plain.virial is None
    with pytest.raises(ValueError, match=r"Virial must have shape \(3, 3\)"):
        State(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), virial=np.zeros(3))
