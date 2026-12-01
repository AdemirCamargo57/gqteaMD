"""The Nose-Hoover chain thermostat, and the conserved energy every thermostat reports."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.base import ForceResult
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.thermostats.bussi import BussiThermostat
from gqteaMD.thermostats.nose_hoover import NoseHooverChainThermostat


class SpringChain:
    """Anharmonic springs between consecutive atoms: central pair forces, fast with numpy."""

    def __init__(self, k: float = 5.0, quartic: float = 20.0, rest: float = 1.2):
        self.k, self.quartic, self.rest = k, quartic, rest

    def compute(self, system: System, state: State) -> ForceResult:
        bonds = state.positions[1:] - state.positions[:-1]
        length = np.linalg.norm(bonds, axis=1)
        stretch = length - self.rest
        energy = float(np.sum(0.5 * self.k * stretch**2 + self.quartic * stretch**4))
        d_energy = self.k * stretch + 4.0 * self.quartic * stretch**3
        pull = (d_energy / length)[:, None] * bonds
        forces = np.zeros_like(state.positions)
        forces[:-1] += pull
        forces[1:] -= pull
        return ForceResult(energy=energy, forces=forces)


def _chain(n: int = 12) -> tuple[System, np.ndarray]:
    masses = np.random.default_rng(0).uniform(1.0, 16.0, n)
    system = System(["H"] * n, masses, Cell(60.0, 60.0, 60.0))
    angles = np.linspace(0.0, 2.5, n)
    positions = np.column_stack([1.2 * np.arange(n) * 0.9, 0.6 * np.sin(angles * 3.0), 0.4 * np.cos(angles * 2.0)])
    return system, positions + 20.0


def _run(thermostat, steps: int, timestep_fs: float = 1.0, temperature: float = 300.0, n: int = 12):
    system, positions = _chain(n)
    provider = SpringChain()
    state = State(positions, initial_velocities(system, positions, temperature, seed=3), np.zeros_like(positions))
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(timestep_fs)
    kinetic, conserved, momentum = [], [], []
    for _ in range(steps):
        state = integrator.step(system, state, provider)
        state = thermostat.apply(system, state)
        k = state.kinetic_energy(system.masses)
        kinetic.append(k)
        conserved.append(k + state.energy + thermostat.conserved_energy_term())
        momentum.append(np.abs(np.sum(system.masses[:, None] * state.velocities, axis=0)).max())
    return system, np.array(kinetic), np.array(conserved), max(momentum)


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="target_temperature_K"):
        NoseHooverChainThermostat(0.0, 100.0, 1.0)
    with pytest.raises(ValueError, match="tau_fs"):
        NoseHooverChainThermostat(300.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="chain_length"):
        NoseHooverChainThermostat(300.0, 100.0, 1.0, chain_length=0)


def test_chain_samples_the_canonical_kinetic_energy():
    """Mean K = N_f kT/2 and Var(K) = N_f (kT)^2/2, after equilibration."""
    system, kinetic, _conserved, _p = _run(NoseHooverChainThermostat(300.0, 50.0, 1.0, chain_length=3), 40000)
    kinetic = kinetic[5000:]
    kt = BOLTZMANN_EV_PER_K * 300.0
    dof = system.degrees_of_freedom
    assert np.mean(kinetic) == pytest.approx(0.5 * dof * kt, rel=0.03)
    assert np.var(kinetic) == pytest.approx(0.5 * dof * kt * kt, rel=0.15)


class NoThermostat:
    """NVE, for the integration-error reference."""

    def apply(self, system, state):
        return state

    def conserved_energy_term(self):
        return 0.0


def _range(thermostat, timestep_fs: float, total_fs: float = 2500.0) -> float:
    _system, _kinetic, conserved, _p = _run(thermostat, int(total_fs / timestep_fs), timestep_fs=timestep_fs)
    return float(np.ptp(conserved))


@pytest.mark.parametrize("chain_length", [1, 3, 5])
def test_chain_conserves_its_extended_energy_and_the_momentum(chain_length):
    """K + V + chain energy varies only by the integration error: as little as NVE's total energy
    at the same time step, and four times less at half the step (second order)."""
    nve = _range(NoThermostat(), 1.0)
    full = _range(NoseHooverChainThermostat(300.0, 50.0, 1.0, chain_length=chain_length), 1.0)
    half = _range(NoseHooverChainThermostat(300.0, 50.0, 0.5, chain_length=chain_length), 0.5)
    assert full < 2.0 * nve
    assert half < 0.35 * full
    _system, _kinetic, _conserved, momentum = _run(NoseHooverChainThermostat(300.0, 50.0, 1.0, chain_length), 2000)
    assert momentum < 1.0e-10


def test_chain_is_deterministic():
    _s, k1, c1, _p = _run(NoseHooverChainThermostat(300.0, 50.0, 1.0), 500)
    _s, k2, c2, _p = _run(NoseHooverChainThermostat(300.0, 50.0, 1.0), 500)
    np.testing.assert_array_equal(k1, k2)
    np.testing.assert_array_equal(c1, c2)


def test_bussi_reports_a_conserved_energy_too():
    """K + V + the heat the Bussi thermostat exchanged varies only by the integration error,
    while the kinetic energy alone swings by hundreds of meV."""
    nve = _range(NoThermostat(), 1.0)
    _system, kinetic, conserved, _p = _run(BussiThermostat(300.0, 50.0, 1.0, seed=5), 2500)
    assert np.ptp(conserved) < 2.0 * nve
    assert np.ptp(kinetic) > 50.0 * np.ptp(conserved)


def test_chain_respects_bond_constraints():
    """A uniform velocity scaling keeps velocities along constrained bonds at zero."""
    from dataclasses import replace

    from gqteaMD.core.constraints import BondConstraint, Rattle

    system, positions = _chain(6)
    system = replace(system, constraints=(BondConstraint(0, 1, float(np.linalg.norm(positions[1] - positions[0]))),))
    state = State(positions, initial_velocities(system, positions, 300.0, seed=1), np.zeros_like(positions),
                  energy=0.0)
    thermostat = NoseHooverChainThermostat(300.0, 20.0, 1.0)
    for _ in range(50):
        state = thermostat.apply(system, state)
    projected = Rattle(system.constraints).apply_velocities(system.cell, system.masses, positions, state.velocities)
    np.testing.assert_allclose(projected, state.velocities, atol=1e-12)


# --- TOML, command line and log ---------------------------------------------------------

def _toml(tmp_path, dynamics: str, steps: int = 200):
    (tmp_path / "water.xyz").write_text("3\nwater\nO 0.02 -0.03 0.01\nH 0.98 0.11 -0.07\nH -0.31 0.92 0.05\n")
    path = tmp_path / "water.toml"
    path.write_text(
        f"""
[input]
xyz = "water.xyz"

[cell]
a = 20.0
b = 20.0
c = 20.0

[dynamics]
timestep_fs = 0.5
steps = {steps}
temperature_K = 300.0
seed = 1
{dynamics}

[force_provider]
type = "uff"
""",
        encoding="utf-8",
    )
    return path


def _log(path):
    lines = path.read_text().splitlines()
    return lines[0].split(), np.array([[float(v) for v in line.split()] for line in lines[1:]])


def test_toml_nose_hoover_logs_a_conserved_energy(tmp_path):
    from gqteaMD.cli import _build_thermostat, run_config_command

    config = _toml(tmp_path, 'thermostat = "nose-hoover"\nthermostat_tau_fs = 50.0\nthermostat_chain_length = 4')
    run_config_command(config)

    header, rows = _log(tmp_path / "water_gqteaMD.log")
    assert header[-1] == "conserved_eV"
    conserved, total = rows[:, header.index("conserved_eV")], rows[:, header.index("total_eV")]
    assert np.ptp(conserved) < 0.1 * np.ptp(total)  # the thermostat moves K + V; H' barely moves
    thermostat = _build_thermostat({"thermostat": "NHC", "temperature_K": 300.0, "timestep_fs": 0.5,
                                    "thermostat_chain_length": 4})
    assert isinstance(thermostat, NoseHooverChainThermostat) and thermostat.chain_length == 4


def test_nve_logs_keep_their_seven_columns(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path, "", steps=5))
    header, rows = _log(tmp_path / "water_gqteaMD.log")
    assert header[-1] == "CPU_s" and rows.shape[1] == 7


def test_unknown_thermostat_and_missing_temperature_are_clear():
    from gqteaMD.cli import _build_thermostat

    with pytest.raises(ValueError, match="use none, bussi, nose-hoover or langevin"):
        _build_thermostat({"thermostat": "berendsen", "temperature_K": 300.0, "timestep_fs": 0.5})
    with pytest.raises(ValueError, match="nose-hoover thermostat requires"):
        _build_thermostat({"thermostat": "nose-hoover", "timestep_fs": 0.5})


def test_quick_run_nose_hoover_is_deterministic(tmp_path):
    from gqteaMD.cli import main

    (tmp_path / "water.xyz").write_text("3\nwater\nO 0.02 -0.03 0.01\nH 0.98 0.11 -0.07\nH -0.31 0.92 0.05\n")
    for name in ("a", "b"):
        main(["run", str(tmp_path / "water.xyz"), "--dt-fs", "0.5", "--steps", "50", "--force-provider", "uff",
              "--temperature", "300", "--seed", "2", "--thermostat", "nose-hoover", "--thermostat-chain-length", "2",
              "--log", f"{name}.log", "--trajectory", f"{name}.xyz"])
    header, a = _log(tmp_path / "a.log")
    _header, b = _log(tmp_path / "b.log")
    assert header[-1] == "conserved_eV"
    cpu = header.index("CPU_s")
    np.testing.assert_array_equal(np.delete(a, cpu, axis=1), np.delete(b, cpu, axis=1))


def test_ensemble_summary_uses_the_conserved_energy_with_a_thermostat(tmp_path):
    from gqteaMD.cli import main

    config = _toml(tmp_path, 'thermostat = "nose-hoover"\nthermostat_tau_fs = 50.0', steps=100)
    assert main(["ensemble", str(config), "--runs", "2"]) == 0
    summary = (tmp_path / "water_ensemble" / "ensemble_summary.txt").read_text()
    assert "conserved quantity conserved_eV" in summary
    header, rows = _log(tmp_path / "water_ensemble" / "run_001" / "water_gqteaMD.log")
    expected = np.ptp(rows[:, header.index("conserved_eV")]) * 1000
    line = next(l for l in summary.splitlines() if l.strip().startswith("run_001"))
    assert float(line.split()[5]) == pytest.approx(expected, abs=0.01)
