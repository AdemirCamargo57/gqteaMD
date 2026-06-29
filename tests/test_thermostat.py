"""Tests for the Bussi (CSVR) thermostat and its CLI builders."""

import argparse

import numpy as np
import pytest

from gqteaMD.cli import _build_thermostat, _build_thermostat_from_args
from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import maxwell_boltzmann_velocities
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.thermostats.bussi import BussiThermostat


def _system(natoms: int) -> System:
    """Build a small system with deterministic geometry for thermostat tests."""
    masses = np.full(natoms, 12.011)
    return System(["C"] * natoms, masses, Cell(40.0, 40.0, 40.0))


def test_bussi_validates_parameters():
    """Invalid thermostat parameters should raise clear errors."""
    with pytest.raises(ValueError):
        BussiThermostat(target_temperature_K=-1.0, tau_fs=100.0, timestep_fs=0.5)
    with pytest.raises(ValueError):
        BussiThermostat(target_temperature_K=300.0, tau_fs=0.0, timestep_fs=0.5)
    with pytest.raises(ValueError):
        BussiThermostat(target_temperature_K=300.0, tau_fs=100.0, timestep_fs=0.0)


def test_bussi_is_reproducible_with_seed():
    """The same seed should produce identical rescaled velocities."""
    system = _system(4)
    velocities = maxwell_boltzmann_velocities(system.masses, 200.0, seed=1)
    state = State(np.zeros((4, 3)), velocities, np.zeros((4, 3)), energy=1.0)

    first = BussiThermostat(300.0, 100.0, 0.5, seed=99).apply(system, state)
    second = BussiThermostat(300.0, 100.0, 0.5, seed=99).apply(system, state)
    np.testing.assert_array_equal(first.velocities, second.velocities)


def test_bussi_preserves_zero_center_of_mass_momentum():
    """A global rescale should keep the total momentum at zero."""
    system = _system(5)
    velocities = maxwell_boltzmann_velocities(system.masses, 250.0, seed=4)
    state = State(np.zeros((5, 3)), velocities, np.zeros((5, 3)), energy=1.0)

    updated = BussiThermostat(300.0, 50.0, 0.5, seed=2).apply(system, state)
    momentum = np.sum(system.masses[:, None] * updated.velocities, axis=0)
    np.testing.assert_allclose(momentum, np.zeros(3), atol=1e-10)


def test_bussi_drives_temperature_toward_target():
    """Starting cold, the thermostat should pull the average temperature to the target."""
    system = _system(12)
    rng = np.random.default_rng(0)
    positions = 20.0 + rng.standard_normal((12, 3))
    velocities = maxwell_boltzmann_velocities(system.masses, 50.0, seed=5)
    provider = HarmonicForceProvider(k_ev_per_angstrom2=0.2)

    result = provider.compute(system, State(positions, velocities, np.zeros_like(positions)))
    state = State(positions, velocities, result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(0.5)
    thermostat = BussiThermostat(target_temperature_K=300.0, tau_fs=50.0, timestep_fs=0.5, seed=7)

    temperatures = []
    for _ in range(6000):
        state = integrator.step(system, state, provider)
        state = thermostat.apply(system, state)
        temperatures.append(state.temperature(system.masses))

    mean_temperature = float(np.mean(temperatures[3000:]))
    assert abs(mean_temperature - 300.0) < 30.0


def test_bussi_large_tau_barely_changes_kinetic_energy():
    """A very long relaxation time should leave the kinetic energy nearly unchanged."""
    system = _system(6)
    velocities = maxwell_boltzmann_velocities(system.masses, 300.0, seed=8)
    state = State(np.zeros((6, 3)), velocities, np.zeros((6, 3)), energy=1.0)
    before = state.kinetic_energy(system.masses)

    updated = BussiThermostat(300.0, 1.0e9, 0.5, seed=3).apply(system, state)
    after = updated.kinetic_energy(system.masses)
    assert abs(after - before) / before < 1e-3


def test_build_thermostat_from_toml():
    """The TOML builder should create a Bussi thermostat with the configured settings."""
    thermostat = _build_thermostat(
        {"thermostat": "bussi", "temperature_K": 300.0, "thermostat_tau_fs": 75.0, "timestep_fs": 0.5, "seed": 11}
    )
    assert isinstance(thermostat, BussiThermostat)
    assert thermostat.target_temperature_K == 300.0
    assert thermostat.tau_fs == 75.0
    assert thermostat.timestep_fs == 0.5


def test_build_thermostat_none_and_missing_temperature():
    """No thermostat returns None; a Bussi thermostat without temperature raises."""
    assert _build_thermostat({"timestep_fs": 0.5}) is None
    assert _build_thermostat({"thermostat": "none", "timestep_fs": 0.5}) is None
    with pytest.raises(ValueError, match="temperature_K"):
        _build_thermostat({"thermostat": "bussi", "timestep_fs": 0.5})


def test_build_thermostat_from_args_requires_temperature():
    """The XYZ CLI builder should require --temperature for a thermostat."""
    args = argparse.Namespace(thermostat="bussi", temperature=None, thermostat_tau_fs=100.0, timestep_fs=0.5, seed=None)
    with pytest.raises(ValueError, match="requires --temperature"):
        _build_thermostat_from_args(args)

    args = argparse.Namespace(thermostat="bussi", temperature=300.0, thermostat_tau_fs=100.0, timestep_fs=0.5, seed=1)
    thermostat = _build_thermostat_from_args(args)
    assert isinstance(thermostat, BussiThermostat)
    assert thermostat.target_temperature_K == 300.0

    args = argparse.Namespace(thermostat="none", temperature=None, thermostat_tau_fs=100.0, timestep_fs=0.5, seed=None)
    assert _build_thermostat_from_args(args) is None
