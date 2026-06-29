"""Energy-conservation and force/energy-consistency regression tests."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import maxwell_boltzmann_velocities
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator


def test_velocity_verlet_conserves_energy_for_harmonic_potential():
    """Velocity Verlet should conserve total energy for a smooth harmonic potential."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    positions = np.array([[10.0, 10.0, 10.0], [10.9, 10.0, 10.0], [9.7, 10.6, 10.0]])
    velocities = maxwell_boltzmann_velocities(system.masses, 300.0, seed=11)
    provider = HarmonicForceProvider(k_ev_per_angstrom2=0.5)

    initial = provider.compute(system, State(positions, velocities, np.zeros_like(positions)))
    state = State(positions, velocities, initial.forces, energy=initial.energy)
    state = state.with_updates(total_energy=state.kinetic_energy(system.masses) + initial.energy)

    integrator = VelocityVerletIntegrator(0.1)
    totals = []
    for _ in range(1000):
        state = integrator.step(system, state, provider)
        totals.append(state.total_energy)

    totals = np.array(totals)
    reference = abs(totals.mean())
    drift = totals.max() - totals.min()
    assert drift / reference < 1e-3


def test_uff_forces_match_finite_difference_of_energy():
    """Analytic UFF forces should match the finite-difference gradient of its energy."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(30.0, 30.0, 30.0))
    positions = np.array(
        [
            [15.0, 15.0, 15.0],
            [15.9572, 15.0, 15.0],
            [14.7596, 14.9266, 15.0],
        ]
    )
    provider = UFFForceProvider()

    def energy_at(coords: np.ndarray) -> float:
        state = State(coords, np.zeros_like(coords), np.zeros_like(coords))
        return provider.compute(system, state).energy

    analytic = provider.compute(system, State(positions, np.zeros_like(positions), np.zeros_like(positions))).forces

    step = 1.0e-5
    numerical = np.zeros_like(positions)
    for atom in range(system.natoms):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = -(energy_at(plus) - energy_at(minus)) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=1e-4, rtol=1e-4)
