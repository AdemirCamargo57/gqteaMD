"""The Langevin thermostat: an exact Ornstein-Uhlenbeck velocity step after every MD step."""

from dataclasses import replace

import numpy as np
import pytest

from gqteaMD.core.constraints import BondConstraint, Rattle
from gqteaMD.core.state import State
from gqteaMD.core.units import BOLTZMANN_EV_PER_K
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.thermostats.langevin import LangevinThermostat
from test_nose_hoover import NoThermostat, _chain, _log, _range, _run, _toml


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="target_temperature_K"):
        LangevinThermostat(-1.0, 100.0, 1.0)
    with pytest.raises(ValueError, match="tau_fs"):
        LangevinThermostat(300.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="timestep_fs"):
        LangevinThermostat(300.0, 100.0, 0.0)


def test_at_zero_kelvin_it_is_pure_friction():
    """Without noise every velocity decays by exactly exp(-dt/tau) per step, and the lost kinetic
    energy is the heat the thermostat took."""
    system, positions = _chain(6)
    state = State(positions, initial_velocities(system, positions, 300.0, seed=1), np.zeros_like(positions),
                  energy=0.0)
    thermostat = LangevinThermostat(0.0, tau_fs=40.0, timestep_fs=2.0, seed=0)
    updated = thermostat.apply(system, state)
    np.testing.assert_allclose(updated.velocities, state.velocities * np.exp(-2.0 / 40.0), rtol=1e-14)
    lost = state.kinetic_energy(system.masses) - updated.kinetic_energy(system.masses)
    assert thermostat.conserved_energy_term() == pytest.approx(lost, rel=1e-12)


def test_it_samples_the_canonical_kinetic_energy():
    """Mean K = N_f kT/2 and Var(K) = N_f (kT)^2/2, after equilibration."""
    system, kinetic, _conserved, _p = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=2), 40000)
    kinetic = kinetic[2000:]
    kt = BOLTZMANN_EV_PER_K * 300.0
    dof = system.degrees_of_freedom
    assert np.mean(kinetic) == pytest.approx(0.5 * dof * kt, rel=0.03)
    assert np.var(kinetic) == pytest.approx(0.5 * dof * kt * kt, rel=0.15)


def test_every_atom_gets_its_equipartition_share():
    """A local thermostat: with the center of mass at rest, atom i has <K_i> = 3/2 kT (1 - m_i/M),
    light and heavy atoms alike (the noise acts on each atom; Bussi and Nose-Hoover only scale)."""
    system, positions = _chain(12)
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions), energy=0.0)
    thermostat = LangevinThermostat(300.0, tau_fs=5.0, timestep_fs=5.0, seed=4)
    from gqteaMD.core.units import EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2 as C

    per_atom = np.zeros(12)
    samples = 20000
    for _ in range(samples):
        state = thermostat.apply(system, state)
        per_atom += 0.5 * system.masses * np.sum(state.velocities**2, axis=1) / C
    kt = BOLTZMANN_EV_PER_K * 300.0
    expected = 1.5 * kt * (1.0 - system.masses / np.sum(system.masses))
    np.testing.assert_allclose(per_atom / samples, expected, rtol=0.05)


def test_the_total_momentum_stays_zero():
    _system, _kinetic, _conserved, momentum = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=3), 2000)
    assert momentum < 1.0e-10


def test_it_reports_a_conserved_energy():
    """K + V + the heat exchanged varies only by the integration error, while the kinetic energy
    alone swings by hundreds of meV."""
    nve = _range(NoThermostat(), 1.0)
    _system, kinetic, conserved, _p = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=5), 2500)
    assert np.ptp(conserved) < 2.0 * nve
    assert np.ptp(kinetic) > 50.0 * np.ptp(conserved)


def test_it_is_reproducible_with_a_seed():
    _s, k1, c1, _p = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=8), 300)
    _s, k2, c2, _p = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=8), 300)
    _s, k3, _c3, _p = _run(LangevinThermostat(300.0, 50.0, 1.0, seed=9), 300)
    np.testing.assert_array_equal(k1, k2)
    np.testing.assert_array_equal(c1, c2)
    assert not np.array_equal(k1, k3)


def test_it_respects_bond_constraints_and_their_degrees_of_freedom():
    """The noise is projected onto the constraints: no velocity along a constrained bond, and the
    mean kinetic energy is N_f kT/2 with N_f = 3N - 3 - (number of constraints)."""
    system, positions = _chain(6)
    constraints = tuple(
        BondConstraint(i, i + 1, float(np.linalg.norm(positions[i + 1] - positions[i]))) for i in (0, 2)
    )
    system = replace(system, constraints=constraints)
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions), energy=0.0)
    thermostat = LangevinThermostat(300.0, tau_fs=5.0, timestep_fs=5.0, seed=6)
    kinetic = []
    for _ in range(20000):
        state = thermostat.apply(system, state)
        kinetic.append(state.kinetic_energy(system.masses))
    projected = Rattle(system.constraints).apply_velocities(system.cell, system.masses, positions, state.velocities)
    np.testing.assert_allclose(projected, state.velocities, atol=1e-9)
    assert system.degrees_of_freedom == 3 * 6 - 3 - 2
    kt = BOLTZMANN_EV_PER_K * 300.0
    assert np.mean(kinetic) == pytest.approx(0.5 * system.degrees_of_freedom * kt, rel=0.03)


# --- TOML and command line ----------------------------------------------------------------

def test_toml_langevin_logs_a_conserved_energy(tmp_path):
    from gqteaMD.cli import _build_thermostat, run_config_command

    run_config_command(_toml(tmp_path, 'thermostat = "langevin"\nthermostat_tau_fs = 50.0'))
    header, rows = _log(tmp_path / "water_gqteaMD.log")
    assert header[-1] == "conserved_eV"
    conserved, total = rows[:, header.index("conserved_eV")], rows[:, header.index("total_eV")]
    assert np.ptp(conserved) < 0.1 * np.ptp(total)
    thermostat = _build_thermostat({"thermostat": "Langevin", "temperature_K": 300.0, "timestep_fs": 0.5,
                                    "thermostat_tau_fs": 80.0, "seed": 3})
    assert isinstance(thermostat, LangevinThermostat) and thermostat.tau_fs == 80.0


def test_quick_run_langevin_is_reproducible_with_a_seed(tmp_path):
    from gqteaMD.cli import main

    (tmp_path / "water.xyz").write_text("3\nwater\nO 0.02 -0.03 0.01\nH 0.98 0.11 -0.07\nH -0.31 0.92 0.05\n")
    for name in ("a", "b"):
        main(["run", str(tmp_path / "water.xyz"), "--dt-fs", "0.5", "--steps", "50", "--force-provider", "uff",
              "--temperature", "300", "--seed", "2", "--thermostat", "langevin",
              "--log", f"{name}.log", "--trajectory", f"{name}.xyz"])
    header, a = _log(tmp_path / "a.log")
    _header, b = _log(tmp_path / "b.log")
    assert header[-1] == "conserved_eV"
    cpu = header.index("CPU_s")
    np.testing.assert_array_equal(np.delete(a, cpu, axis=1), np.delete(b, cpu, axis=1))
