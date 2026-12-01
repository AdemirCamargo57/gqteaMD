"""Thermostat state in restart files: a resumed NVT run continues the run it resumes."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.io.restart import read_restart, read_thermostat_state, write_restart
from gqteaMD.thermostats.bussi import BussiThermostat
from gqteaMD.thermostats.langevin import LangevinThermostat
from gqteaMD.thermostats.nose_hoover import NoseHooverChainThermostat


def _system_and_state(n: int = 5):
    system = System(["H"] * n, np.linspace(1.0, 12.0, n), Cell(30.0, 30.0, 30.0))
    positions = 10.0 + np.random.default_rng(4).uniform(-1.5, 1.5, (n, 3))
    velocities = initial_velocities(system, positions, 300.0, seed=5)
    provider = HarmonicForceProvider(2.0, center=np.full(3, 10.0))
    state = State(positions, velocities, np.zeros_like(positions))
    result = provider.compute(system, state)
    return system, state.with_updates(forces=result.forces, energy=result.energy), provider


def _advance(system, state, provider, thermostat, steps):
    integrator = VelocityVerletIntegrator(0.5)
    for _ in range(steps):
        state = thermostat.apply(system, integrator.step(system, state, provider))
    return state


def _make(kind: str, seed: int = 11, chain_length: int = 3):
    if kind == "bussi":
        return BussiThermostat(300.0, tau_fs=20.0, timestep_fs=0.5, seed=seed)
    if kind == "langevin":
        return LangevinThermostat(300.0, tau_fs=20.0, timestep_fs=0.5, seed=seed)
    return NoseHooverChainThermostat(300.0, tau_fs=20.0, timestep_fs=0.5, chain_length=chain_length)


# --- the thermostats themselves ---------------------------------------------------------

@pytest.mark.parametrize("kind", ["bussi", "nose-hoover", "langevin"])
def test_a_restored_thermostat_continues_exactly(kind, tmp_path):
    system, state, provider = _system_and_state()
    original = _make(kind)
    state = _advance(system, state, provider, original, 30)

    write_restart(tmp_path / "RESTART", system, state, thermostat=original)
    restored = _make(kind, seed=999)  # a different seed: the saved RNG state must win
    restored.load_restart_state(read_thermostat_state(tmp_path / "RESTART"))

    # the conserved energy is right before the first step after the resume ...
    assert restored.conserved_energy_term() == original.conserved_energy_term()
    # ... and the two thermostats go on identically
    a = _advance(system, state, provider, original, 30)
    b = _advance(system, state, provider, restored, 30)
    np.testing.assert_array_equal(a.velocities, b.velocities)
    assert restored.conserved_energy_term() == original.conserved_energy_term()


def test_a_saved_state_of_another_kind_or_chain_length_is_refused():
    system, state, provider = _system_and_state()
    bussi, chain3 = _make("bussi"), _make("nose-hoover", chain_length=3)
    _advance(system, state, provider, bussi, 3)
    _advance(system, state, provider, chain3, 3)

    with pytest.raises(ValueError, match="bussi"):
        _make("nose-hoover").load_restart_state(bussi.restart_state())
    with pytest.raises(ValueError, match="nose-hoover"):
        _make("bussi").load_restart_state(chain3.restart_state())
    with pytest.raises(ValueError, match="chain"):
        _make("nose-hoover", chain_length=4).load_restart_state(chain3.restart_state())
    # Bussi and Langevin save the same arrays (heat and RNG): only the kind tells them apart
    with pytest.raises(ValueError, match="bussi"):
        _make("langevin").load_restart_state(bussi.restart_state())
    with pytest.raises(ValueError, match="langevin"):
        _make("bussi").load_restart_state(_make("langevin").restart_state())


def test_restart_files_without_a_thermostat_have_no_thermostat_state(tmp_path):
    system, state, _provider = _system_and_state()
    write_restart(tmp_path / "RESTART", system, state)
    assert read_thermostat_state(tmp_path / "RESTART") is None
    loaded_system, loaded_state = read_restart(tmp_path / "RESTART")  # unchanged reader
    np.testing.assert_array_equal(loaded_state.velocities, state.velocities)


# --- resuming a TOML run ------------------------------------------------------------------

def _toml(folder, thermostat: str, steps: int, resume: bool = False, resume_key: str = "resume_from_RESTART"):
    folder.mkdir(exist_ok=True)
    (folder / "water.xyz").write_text("3\nwater\nO 0.02 -0.03 0.01\nH 0.98 0.11 -0.07\nH -0.31 0.92 0.05\n")
    path = folder / "water.toml"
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
{thermostat}
thermostat_tau_fs = 20.0

[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 3.0

[restart]
interval = 20
{resume_key} = {"true" if resume else "false"}
""",
        encoding="utf-8",
    )
    return path


def _log_rows(folder):
    lines = (folder / "water_gqteaMD.log").read_text().splitlines()
    header = lines[0].split()
    rows = {int(line.split()[0]): line.split() for line in lines[1:]}
    cpu = header.index("CPU_s")
    return {step: [v for i, v in enumerate(values) if i != cpu] for step, values in rows.items()}


@pytest.mark.parametrize(
    "thermostat", ['thermostat = "bussi"', 'thermostat = "nose-hoover"', 'thermostat = "langevin"']
)
def test_a_resumed_toml_run_continues_the_uninterrupted_run_bit_for_bit(tmp_path, thermostat):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path / "straight", thermostat, steps=60))
    run_config_command(_toml(tmp_path / "split", thermostat, steps=20))
    run_config_command(_toml(tmp_path / "split", thermostat, steps=40, resume=True))

    _system, straight = read_restart(tmp_path / "straight" / "RESTART")
    _system, split = read_restart(tmp_path / "split" / "RESTART")
    assert straight.step == split.step == 60
    np.testing.assert_array_equal(split.positions, straight.positions)
    np.testing.assert_array_equal(split.velocities, straight.velocities)
    straight_rows, split_rows = _log_rows(tmp_path / "straight"), _log_rows(tmp_path / "split")
    for step in range(20, 61):  # every logged value, conserved_eV included
        assert split_rows[step] == straight_rows[step]


def test_resuming_with_another_thermostat_starts_it_fresh_with_a_note(tmp_path, capsys):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path, 'thermostat = "bussi"', steps=20))
    capsys.readouterr()
    run_config_command(_toml(tmp_path, 'thermostat = "nose-hoover"', steps=10, resume=True))
    err = capsys.readouterr().err
    assert "bussi" in err and "starts fresh" in err


def test_resuming_from_an_old_restart_file_starts_the_thermostat_fresh_with_a_note(tmp_path, capsys):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path, "", steps=20))  # NVE: no thermostat state saved
    capsys.readouterr()
    run_config_command(_toml(tmp_path, 'thermostat = "bussi"', steps=10, resume=True))
    assert "no thermostat state" in capsys.readouterr().err


def test_resuming_from_a_geometry_later_than_the_restart_starts_the_thermostat_fresh(tmp_path, capsys):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path, 'thermostat = "nose-hoover"', steps=30))  # RESTART at 20, GEOMETRY at 30
    capsys.readouterr()
    run_config_command(
        _toml(tmp_path, 'thermostat = "nose-hoover"', steps=10, resume=True, resume_key="resume_from_GEOMETRY")
    )
    err = capsys.readouterr().err
    assert "step 20" in err and "step 30" in err and "starts fresh" in err


def test_resuming_from_a_geometry_at_the_restart_step_restores_the_thermostat(tmp_path, capsys):
    from gqteaMD.cli import run_config_command

    run_config_command(_toml(tmp_path, 'thermostat = "nose-hoover"', steps=40))  # both at step 40
    capsys.readouterr()
    run_config_command(
        _toml(tmp_path, 'thermostat = "nose-hoover"', steps=10, resume=True, resume_key="resume_from_GEOMETRY")
    )
    assert "starts fresh" not in capsys.readouterr().err
