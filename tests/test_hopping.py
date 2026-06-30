"""Tests for the fewest-switches surface-hopping driver."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.nonadiabatic.amplitudes import LocalDiabatizationPropagator, NACVectorPropagator
from gqteaMD.nonadiabatic.base import ElectronicResult
from gqteaMD.nonadiabatic.hopping import SurfaceHopper
from gqteaMD.nonadiabatic.models import TullyModelProvider
from gqteaMD.simulation.engine import Simulation

ELECTRON_MASS_AMU = 5.48579909065e-4
TULLY_MASS_AMU = 2000.0 * ELECTRON_MASS_AMU


def _model_system() -> System:
    """Single Tully particle in a large non-periodic box."""
    return System(["X"], np.array([TULLY_MASS_AMU]), Cell(400.0, 400.0, 400.0, periodic=(False, False, False)))


def _run_trajectory(provider, propagator, seed, *, velocity=0.03, steps=1000, start=-10.0, **hopper_kwargs):
    """Run a single Tully-model surface-hopping trajectory and return the hopper/state."""
    system = _model_system()
    state = State(np.array([[start, 0.0, 0.0]]), np.array([[velocity, 0.0, 0.0]]), np.zeros((1, 3)), active_state=0)
    hopper = SurfaceHopper(propagator, seed=seed, **hopper_kwargs)
    simulation = Simulation(system, state, VelocityVerletIntegrator(0.5), provider, surface_hopper=hopper)
    simulation.initialize_forces()
    simulation._prime_surface_hopper()
    initial_total = simulation.state.total_energy
    max_drift = 0.0
    for _ in range(steps):
        previous = simulation.state
        simulation.state = simulation.integrator.step(system, previous, provider)
        simulation.state = hopper.step(system, previous, simulation.state, provider)
        max_drift = max(max_drift, abs(simulation.state.total_energy - initial_total))
    return system, simulation.state, max_drift


def test_total_energy_conserved_across_hops():
    """Velocity rescaling keeps the total energy constant through hops (NVE)."""
    provider = TullyModelProvider("tully1")
    _system, _state, drift = _run_trajectory(
        provider, NACVectorPropagator(20), seed=3, rescaling="nac", frustrated="reverse"
    )
    assert drift < 1e-4


def test_amplitude_norm_preserved_along_trajectory():
    """The electronic amplitude norm stays at one along a full trajectory."""
    provider = TullyModelProvider("tully1")
    _system, state, _drift = _run_trajectory(provider, LocalDiabatizationPropagator(30), seed=5)
    np.testing.assert_allclose(np.sum(np.abs(state.amplitudes) ** 2), 1.0, atol=1e-6)


def test_velocity_rescaling_conserves_energy_on_forced_hop():
    """A direct NAC rescale returns kinetic energy that absorbs the energy gap."""
    system = _model_system()
    velocities = np.array([[0.05, 0.0, 0.0]])
    state = State(np.array([[0.0, 0.0, 0.0]]), velocities, np.zeros((1, 3)), active_state=0)
    electronic = ElectronicResult(
        energies=np.array([-0.01, 0.01]),
        forces=np.zeros((1, 3)),
        active_state=0,
        nac_vectors={(0, 1): np.array([[1.0, 0.0, 0.0]])},
    )
    hopper = SurfaceHopper(NACVectorPropagator(10), rescaling="nac")

    new_velocities, new_active = hopper._resolve_hop(system, state, electronic, 0, 1)

    assert new_active == 1
    kinetic_before = state.kinetic_energy(system.masses)
    kinetic_after = state.with_updates(velocities=new_velocities).kinetic_energy(system.masses)
    delta_energy = electronic.energies[1] - electronic.energies[0]
    np.testing.assert_allclose(kinetic_before - kinetic_after, delta_energy, atol=1e-9)


def test_frustrated_hop_is_rejected_without_enough_energy():
    """A hop upward beyond the available kinetic energy is frustrated and rejected."""
    system = _model_system()
    velocities = np.array([[0.001, 0.0, 0.0]])
    state = State(np.array([[0.0, 0.0, 0.0]]), velocities, np.zeros((1, 3)), active_state=0)
    electronic = ElectronicResult(
        energies=np.array([0.0, 1.0]),
        forces=np.zeros((1, 3)),
        active_state=0,
        nac_vectors={(0, 1): np.array([[1.0, 0.0, 0.0]])},
    )
    hopper = SurfaceHopper(NACVectorPropagator(10), rescaling="nac", frustrated="reject")

    new_velocities, new_active = hopper._resolve_hop(system, state, electronic, 0, 1)

    assert new_active == 0
    np.testing.assert_array_equal(new_velocities, velocities)
    assert hopper.last_event == "frustrated"


def test_seeded_trajectory_is_reproducible():
    """The same seed reproduces the same final active state and amplitudes."""
    provider = TullyModelProvider("tully1")
    _s1, state_a, _d1 = _run_trajectory(provider, NACVectorPropagator(30), seed=11)
    _s2, state_b, _d2 = _run_trajectory(provider, NACVectorPropagator(30), seed=11)
    assert state_a.active_state == state_b.active_state
    np.testing.assert_allclose(state_a.amplitudes, state_b.amplitudes)


def test_engine_run_writes_surface_hopping_log(tmp_path):
    """A full Simulation.run drives the hopper and writes the SH log."""
    provider = TullyModelProvider("tully1")
    system = _model_system()
    state = State(np.array([[-6.0, 0.0, 0.0]]), np.array([[0.04, 0.0, 0.0]]), np.zeros((1, 3)), active_state=0)
    hopper = SurfaceHopper(NACVectorPropagator(20), seed=1)
    simulation = Simulation(system, state, VelocityVerletIntegrator(0.5), provider, surface_hopper=hopper)

    sh_log = tmp_path / "SURFACE_HOPPING"
    final = simulation.run(steps=200, log_path=tmp_path / "md.log", surface_hopping_path=sh_log)

    contents = sh_log.read_text().splitlines()
    assert contents[0].split()[:3] == ["step", "time_fs", "active"]
    assert len(contents) > 1
    np.testing.assert_allclose(np.sum(np.abs(final.amplitudes) ** 2), 1.0, atol=1e-6)


def test_internal_consistency_population_matches_branching():
    """Across an ensemble, the fraction on the upper surface tracks its population.

    This is the standard FSSH internal-consistency check: the fraction of
    trajectories running on a surface should agree with the mean electronic
    population of that surface.
    """
    provider = TullyModelProvider("tully1")
    upper_fraction = 0.0
    upper_population = 0.0
    n_trajectories = 20
    for seed in range(n_trajectories):
        _system, state, _drift = _run_trajectory(
            provider, NACVectorPropagator(20), seed=seed, velocity=0.04, steps=800
        )
        upper_fraction += float(state.active_state == 1)
        upper_population += float(np.abs(state.amplitudes[1]) ** 2)
    upper_fraction /= n_trajectories
    upper_population /= n_trajectories
    assert 0.05 < upper_fraction < 0.95
    assert abs(upper_fraction - upper_population) < 0.2
