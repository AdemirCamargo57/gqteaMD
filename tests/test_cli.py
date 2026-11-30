"""Tests for CLI configuration helpers and provider builders."""

import argparse
from pathlib import Path

import numpy as np
import pytest

from gqteaMD.cli import (
    _build_classical_force_provider,
    _build_force_provider,
    _build_quick_force_provider,
    _build_uff_force_provider,
    _build_xtb_force_provider,
    _default_log_name_for_xyz,
    _gaussian_command_from_home,
    _gqteamd_version,
    _read_output_restart,
    _require_linux,
    _restart_bool,
    main,
    run_config_command,
    _steps_from_args,
)
from gqteaMD.config import load_config
from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider
from gqteaMD.forces.gaussian import GaussianForceProvider
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.forces.xtb import XTBCommandForceProvider, XTBForceProvider
from gqteaMD.io.restart import write_restart
from gqteaMD.io.xyz import read_xyz


def test_version_flag_prints_metadata_version(capsys):
    """The --version flag should print the package version and exit cleanly."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert output.startswith("gqteaMD ")
    assert _gqteamd_version() in output


@pytest.mark.parametrize("platform", ["win32", "cygwin", "darwin"])
def test_non_linux_platform_is_refused(platform, capsys):
    """gqteaMD is Linux-only and should exit with a clear message elsewhere."""
    with pytest.raises(SystemExit) as exc_info:
        _require_linux(platform)

    assert exc_info.value.code == 1
    error = capsys.readouterr().err
    assert "runs only on Linux" in error
    assert repr(platform) in error


def test_linux_platform_is_accepted():
    """Linux platforms should pass the startup check."""
    _require_linux("linux")


def test_main_refuses_before_parsing_arguments(monkeypatch):
    """The platform check runs first, so even --version is refused off Linux."""
    monkeypatch.setattr("sys.platform", "win32")
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 1


def test_steps_from_total_time_and_timestep():
    """Total time and timestep should resolve to an integer step count."""
    assert _steps_from_args(None, 10.0, 0.5) == 20


def test_steps_override_total_time():
    """An explicit step count should take precedence over total time."""
    assert _steps_from_args(7, 10.0, 0.5) == 7


def test_gaussian_home_finds_g09(tmp_path):
    """Gaussian home lookup should find a g09 executable in the folder."""
    exe = tmp_path / "g09"
    exe.write_text("", encoding="utf-8")

    assert _gaussian_command_from_home(str(tmp_path)) == str(exe)


def test_gaussian_home_prefers_g16_over_g09(tmp_path):
    """When several Gaussian versions share a folder, the newest is used."""
    for name in ("g09", "g16"):
        (tmp_path / name).write_text("", encoding="utf-8")

    assert _gaussian_command_from_home(str(tmp_path)) == str(tmp_path / "g16")


def test_gaussian_home_without_executable_is_clear(tmp_path):
    """A Gaussian home without g16/g09/g03 should raise instead of guessing a path."""
    with pytest.raises(FileNotFoundError, match="No Gaussian executable"):
        _gaussian_command_from_home(str(tmp_path))


def test_gaussian_home_missing_folder_is_clear(tmp_path):
    """A missing Gaussian home should raise a clear error."""
    with pytest.raises(FileNotFoundError, match="Gaussian folder not found"):
        _gaussian_command_from_home(str(tmp_path / "missing"))


def test_default_log_name_uses_xyz_stem():
    """Default log names should be tied to the input XYZ molecule name."""
    assert _default_log_name_for_xyz(Path("water.xyz")) == "water_gqteaMD.log"


def test_restart_boolean_keys_prefer_new_names():
    """Restart parsing should accept renamed keys while preserving old aliases."""
    assert _restart_bool({"resume_from_RESTART": True, "resume": False}, "resume_from_RESTART", "resume") is True
    assert _restart_bool({"resume": True}, "resume_from_RESTART", "resume") is True
    assert _restart_bool({"resume_from_GEOMETRY": True, "resume_from_outputs": False}, "resume_from_GEOMETRY", "resume_from_outputs") is True
    assert _restart_bool({"resume_from_outputs": True}, "resume_from_GEOMETRY", "resume_from_outputs") is True


def test_build_gaussian_force_provider_uses_toml_nproc(tmp_path):
    """The Gaussian TOML builder should pass nproc to the provider."""
    provider = _build_force_provider(
        {
            "force_provider": {
                "type": "gaussian",
                "route": "# AM1 Force",
                "charge": 0,
                "multiplicity": 1,
                "workdir": "gaussian_steps",
                "command": "g09",
                "nproc": 4,
            }
        },
        Path(tmp_path),
        ["H"],
    )

    assert isinstance(provider, GaussianForceProvider)
    assert provider.nproc == 4
    assert provider.reuse_guess is True


def test_build_gaussian_force_provider_reads_reuse_guess(tmp_path):
    """`reuse_guess = false` in TOML turns the SCF-guess reuse off."""
    provider = _build_force_provider(
        {"force_provider": {"type": "gaussian", "route": "# HF/STO-3G", "reuse_guess": False}},
        Path(tmp_path),
        ["H"],
    )

    assert provider.reuse_guess is False


@pytest.mark.parametrize(("extra", "expected"), [([], True), (["--no-reuse-guess"], False)])
def test_quick_gaussian_run_reuses_guess_unless_disabled(tmp_path, monkeypatch, extra, expected):
    """Direct XYZ Gaussian runs reuse the guess; --no-reuse-guess turns it off."""
    captured = {}

    def fake_run_xyz(args):
        captured["provider"] = _build_quick_force_provider(args, Path(tmp_path))
        return 0

    monkeypatch.setattr("gqteaMD.cli.run_xyz_command", fake_run_xyz)
    main(["run", "water.xyz", "--dt-fs", "0.5", "--steps", "1", "--gaussian-command", "g16", *extra])

    assert captured["provider"].reuse_guess is expected


def test_toml_does_not_write_unused_cartesian_files(tmp_path):
    """TOML runs should not create legacy final position, velocity, or force XYZ files."""
    (tmp_path / "h.xyz").write_text("1\nh\nH 1 0 0\n", encoding="utf-8")
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        """
[input]
xyz = "h.xyz"

[cell]
a = 10.0
b = 10.0
c = 10.0

[dynamics]
timestep_fs = 0.1
steps = 1

[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 1.0

[output]
trajectory = "traj.xyz"
positions = "pos.xyz"
velocities = "vel.xyz"
forces = "forces.xyz"
save_positions = true
save_velocities = true
save_forces = true
""",
        encoding="utf-8",
    )

    run_config_command(config_path)

    assert not (tmp_path / "pos.xyz").exists()
    assert not (tmp_path / "vel.xyz").exists()
    assert not (tmp_path / "forces.xyz").exists()
    assert (tmp_path / "GEOMETRY").exists()
    assert (tmp_path / "h_gqteaMD.log").exists()


def test_toml_writes_ten_column_geometry_each_run(tmp_path):
    """TOML runs should write restartable GEOMETRY with forces."""
    (tmp_path / "h.xyz").write_text("1\nh\nH 1 0 0\n", encoding="utf-8")
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        """
[input]
xyz = "h.xyz"

[cell]
a = 10.0
b = 10.0
c = 10.0

[dynamics]
timestep_fs = 0.1
steps = 1

[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 1.0

[output]
trajectory = "traj.xyz"
log = "md.csv"
""",
        encoding="utf-8",
    )

    run_config_command(config_path)

    atom_line = (tmp_path / "GEOMETRY").read_text(encoding="utf-8").splitlines()[2]
    trajectory_atom_line = (tmp_path / "traj.xyz").read_text(encoding="utf-8").splitlines()[2]
    assert len(atom_line.split()) == 10
    assert len(trajectory_atom_line.split()) == 7


def test_read_output_restart_uses_geometry_and_restart_energies(tmp_path):
    """Output restart loading should rebuild arrays from GEOMETRY and energies from RESTART."""
    (tmp_path / "GEOMETRY").write_text(
        "1\nstep=7 time_fs=1.25000000 units=angstrom,angstrom/fs,eV/angstrom\n"
        "H 1 2 3 0.1 0.2 0.3 -1 -2 -3\n",
        encoding="utf-8",
    )
    restart_system = System(["H"], masses=[1.0], cell=Cell(10.0, 11.0, 12.0))
    restart_state = State(
        positions=[[9.0, 9.0, 9.0]],
        velocities=[[9.0, 9.0, 9.0]],
        forces=[[9.0, 9.0, 9.0]],
        energy=0.5,
        total_energy=0.75,
        step=7,
        time_fs=1.25,
    )
    restart_path = tmp_path / "RESTART"
    write_restart(restart_path, restart_system, restart_state)

    system, state = _read_output_restart(
        {
            "cell": {"a": 10.0, "b": 11.0, "c": 12.0},
        },
        Path(tmp_path),
        restart_path,
    )

    assert system.symbols == ["H"]
    assert state.step == 7
    assert state.time_fs == pytest.approx(1.25)
    assert state.positions.tolist() == [[1.0, 2.0, 3.0]]
    assert state.velocities.tolist() == [[0.1, 0.2, 0.3]]
    assert state.forces.tolist() == [[-1.0, -2.0, -3.0]]
    assert state.energy == pytest.approx(0.5)
    assert state.total_energy == pytest.approx(0.75)


def test_build_classical_force_provider_uses_symbols_as_default_atom_types():
    """Classical provider construction should default atom types to symbols."""
    provider = _build_classical_force_provider(
        {
            "force_provider": {
                "type": "classical",
                "bonds": [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0, "r0_angstrom": 0.9572}],
                "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}},
            }
        },
        ["O", "H"],
    )

    assert isinstance(provider, ClassicalForceProvider)
    assert provider.atom_types == ["O", "H"]


def test_build_uff_force_provider():
    """UFF provider construction should read cutoff and atom type settings."""
    provider = _build_uff_force_provider(
        {
            "type": "uff",
            "bond_detection_scale": 1.15,
            "cutoff_angstrom": 8.0,
            "atom_types": ["O_3", "H_", "H_"],
            "charges": [-0.8, 0.4, 0.4],
            "bonds": [{"atoms": [0, 1], "order": 1.0}, {"atoms": [0, 2], "order": 1.0}],
            "bond_orders": [{"atoms": [0, 1], "order": 1.0}, {"atoms": [0, 2], "order": 1.0}],
            "angles": [{"atoms": [1, 0, 2]}],
            "torsions": [],
            "inversions": [],
            "electrostatics": True,
            "nonbonded_exclusions": "exclude_12",
            "lj_14_scale": 0.5,
            "electrostatic_14_scale": 0.833333,
            "lj_cutoff_mode": "shift",
            "use_neighbor_list": False,
            "neighbor_skin_angstrom": 1.25,
        }
    )

    assert isinstance(provider, UFFForceProvider)
    assert provider.bond_detection_scale == 1.15
    assert provider.cutoff_angstrom == 8.0
    assert provider.atom_types_override == ["O_3", "H_", "H_"]
    assert provider.bonds_override == [(0, 1), (0, 2)]
    assert provider.charges_override == [-0.8, 0.4, 0.4]
    assert provider.bond_orders_override == {(0, 1): 1.0, (0, 2): 1.0}
    assert provider.angles_override == [(1, 0, 2)]
    assert provider.torsions_override == []
    assert provider.inversions_override == []
    assert provider.electrostatics is True
    assert provider.nonbonded_exclusions == "exclude_12"
    assert provider.lj_14_scale == 0.5
    assert provider.electrostatic_14_scale == 0.833333
    assert provider.lj_cutoff_mode == "shift"
    assert provider.use_neighbor_list is False
    assert provider.neighbor_skin_angstrom == 1.25


def test_build_xtb_force_provider():
    """xTB provider construction should read TOML settings."""
    provider = _build_xtb_force_provider(
        {
            "type": "xtb",
            "method": "GFN1-xTB",
            "charge": -1,
            "multiplicity": 2,
            "accuracy": 0.75,
            "electronic_temperature": 400.0,
            "max_iterations": 123,
            "omp_num_threads": 6,
            "solvent": "water",
            "cache_api": False,
            "use_unwrapped_positions": False,
        }
    )

    assert isinstance(provider, XTBForceProvider)
    assert provider.method == "GFN1-xTB"
    assert provider.charge == -1.0
    assert provider.multiplicity == 2
    assert provider.accuracy == 0.75
    assert provider.electronic_temperature == 400.0
    assert provider.max_iterations == 123
    assert provider.omp_num_threads == 6
    assert provider.solvent == "water"
    assert provider.cache_api is False
    assert provider.use_unwrapped_positions is False


def test_build_force_provider_accepts_xtb_toml(tmp_path):
    """The general TOML builder should accept type = xtb."""
    provider = _build_force_provider(
        {
            "force_provider": {
                "type": "xtb",
                "method": "GFN2-xTB",
            }
        },
        Path(tmp_path),
        ["H"],
    )

    assert isinstance(provider, XTBForceProvider)
    assert provider.method == "GFN2-xTB"


def test_build_force_provider_accepts_xtb_command_toml(tmp_path):
    """TOML xTB provider should use the executable provider when command is set."""
    provider = _build_force_provider(
        {
            "force_provider": {
                "type": "xtb",
                "command": "/opt/xtb-6.7.1/bin/xtb",
                "method": "GFN2-xTB",
                "omp_num_threads": 4,
                "workdir": "xtb_steps",
            }
        },
        Path(tmp_path),
        ["H"],
    )

    assert isinstance(provider, XTBCommandForceProvider)
    assert provider.command == "/opt/xtb-6.7.1/bin/xtb"
    assert provider.omp_num_threads == 4
    assert provider.workdir == Path(tmp_path) / "xtb_steps"


def test_build_quick_force_provider_accepts_xtb(tmp_path):
    """Direct XYZ runs should accept --force-provider xtb settings."""
    args = argparse.Namespace(
        force_provider="xtb",
        xtb_method="GFN1-xTB",
        charge=1,
        multiplicity=2,
    )

    provider = _build_quick_force_provider(args, Path(tmp_path))

    assert isinstance(provider, XTBForceProvider)
    assert provider.method == "GFN1-xTB"
    assert provider.charge == 1.0
    assert provider.multiplicity == 2


def test_uff_example_configs_build_providers():
    """UFF example TOML files should parse into usable force providers."""
    examples = [
        Path("examples/uff_water.toml"),
        Path("examples/uff_methane.toml"),
        Path("examples/uff_water_charged.toml"),
        Path("examples/uff_ethene_explicit_topology.toml"),
    ]
    for example in examples:
        config = load_config(example)
        provider = _build_uff_force_provider(config["force_provider"])

        assert isinstance(provider, UFFForceProvider)


def _write_two_atom_run(tmp_path, output_lines: str, steps: int = 4) -> Path:
    """A short harmonic H2 run with the given [output] lines."""
    (tmp_path / "h2.xyz").write_text("2\nh2\nH 0 0 0\nH 0.8 0 0\n", encoding="utf-8")
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        f"""
[input]
xyz = "h2.xyz"

[cell]
a = 10.0
b = 10.0
c = 10.0

[dynamics]
timestep_fs = 0.5
steps = {steps}

[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 1.0

[output]
trajectory = "traj.xyz"
{output_lines}
""",
        encoding="utf-8",
    )
    return config_path


def _frames(path: Path) -> list[tuple[str, list[list[float]]]]:
    """(comment, rows of numbers) of every frame of an XYZ-like file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    frames, i = [], 0
    while i < len(lines):
        natoms = int(lines[i])
        rows = [[float(v) for v in line.split()[1:]] for line in lines[i + 2 : i + 2 + natoms]]
        frames.append((lines[i + 1], rows))
        i += 2 + natoms
    return frames


def test_toml_writes_velocity_and_force_trajectories(tmp_path):
    """[output] velocity_trajectory and force_trajectory write frames at the log interval."""
    config_path = _write_two_atom_run(
        tmp_path,
        'log_interval = 2\nvelocity_trajectory = "traj.vel"\nforce_trajectory = "out/traj.for"',
    )
    (tmp_path / "out").mkdir()

    run_config_command(config_path)

    velocities = _frames(tmp_path / "traj.vel")
    forces = _frames(tmp_path / "out" / "traj.for")
    positions = _frames(tmp_path / "traj.xyz")
    assert [c.split()[0] for c, _ in velocities] == ["step=0", "step=2", "step=4"]
    assert [c.split()[0] for c, _ in forces] == ["step=0", "step=2", "step=4"]
    assert "units=angstrom/fs" in velocities[0][0] and "units=eV/angstrom" in forces[0][0]
    # the velocity frames hold the same velocities as the trajectory's last three columns
    for (_c, v_rows), (_c2, x_rows) in zip(velocities, positions):
        np.testing.assert_allclose(v_rows, [row[3:6] for row in x_rows], atol=1e-7)
    # the harmonic test provider ties each atom to the origin: F = -k x with k = 1 eV/angstrom^2
    for (_c, f_rows), (_c2, x_rows) in zip(forces, positions):
        np.testing.assert_allclose(f_rows, [[-v for v in row[0:3]] for row in x_rows], atol=1e-7)


def test_toml_without_the_keys_writes_no_velocity_or_force_files(tmp_path):
    """Both files are optional; blank values count as absent."""
    config_path = _write_two_atom_run(tmp_path, 'velocity_trajectory = ""')

    run_config_command(config_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["GEOMETRY", "h2.xyz", "h2_gqteaMD.log", "run.toml", "traj.xyz"]


def test_errors_are_one_line_by_default_and_full_with_traceback(tmp_path, capsys):
    """Without --traceback an error is one line (with a hint); with it, the exception propagates."""
    missing = str(tmp_path / "missing.toml")
    with pytest.raises(SystemExit) as exc_info:
        main(["run", missing])
    assert exc_info.value.code == 1
    error = capsys.readouterr().err
    assert error.startswith("gqteaMD: error: ") and "--traceback" in error and len(error.strip().splitlines()) == 1

    with pytest.raises(FileNotFoundError):
        main(["run", missing, "--traceback"])
