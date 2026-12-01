"""Ensembles of runs with different seeds (gqteaMD ensemble)."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from gqteaMD.cli import main
from gqteaMD.config import load_config
from gqteaMD.simulation.ensemble import SUMMARY_NAME, prepare_ensemble

WATER = "3\nwater\nO 0.02 -0.03 0.01\nH 0.98 0.11 -0.07\nH -0.31 0.92 0.05\n"


def _input(tmp_path: Path, dynamics: str = "temperature_K = 300.0\nseed = 10", provider: str = 'type = "uff"',
           extra: str = "") -> Path:
    """A water input; top-level keys in ``extra`` (before any table) go to the top of the file."""
    (tmp_path / "water.xyz").write_text(WATER, encoding="utf-8")
    top, rest = (extra, "") if extra and not extra.lstrip().startswith("[") else ("", extra)
    path = tmp_path / "water.toml"
    path.write_text(
        f"""{top}
[input]
xyz = "water.xyz"

[cell]
a = 20.0
b = 20.0
c = 20.0

[dynamics]
timestep_fs = 0.5
steps = 20
{dynamics}

[force_provider]
{provider}

{rest}
""",
        encoding="utf-8",
    )
    return path


def _velocities(trajectory: Path) -> np.ndarray:
    lines = trajectory.read_text(encoding="utf-8").splitlines()
    return np.array([[float(v) for v in line.split()[4:7]] for line in lines[2:5]])


def test_prepare_writes_one_standalone_input_per_run(tmp_path):
    source = _input(tmp_path)
    prepared = prepare_ensemble(source, 3)

    assert [(d.name, seed) for d, seed in prepared] == [("run_001", 10), ("run_002", 11), ("run_003", 12)]
    original = load_config(source)
    for run_dir, seed in prepared:
        config = load_config(run_dir / "input.toml")
        assert config["dynamics"] == {**original["dynamics"], "seed": seed}
        assert (run_dir / config["input"]["xyz"]).resolve() == (tmp_path / "water.xyz").resolve()
        assert config["output"]["log"] == "water_gqteaMD.log"
        assert config["force_provider"] == original["force_provider"]


def test_seed_start_and_directory_options(tmp_path):
    prepared = prepare_ensemble(_input(tmp_path), 2, seed_start=100, directory=tmp_path / "mine")
    assert [seed for _d, seed in prepared] == [100, 101]
    assert prepared[0][0] == (tmp_path / "mine" / "run_001").resolve()


@pytest.mark.parametrize(
    ("dynamics", "extra", "message"),
    [
        ("seed = 1", "", "needs \\[dynamics\\] temperature_K"),
        ("temperature_K = 300.0", "velocities = [[0,0,0],[0,0,0],[0,0,0]]", "explicit velocities"),
        ("temperature_K = 300.0", "[restart]\nresume_from_RESTART = true", "remove \\[restart\\] resume_from_RESTART"),
    ],
)
def test_inputs_whose_runs_would_be_identical_or_resumed_are_refused(tmp_path, dynamics, extra, message):
    with pytest.raises(ValueError, match=message):
        prepare_ensemble(_input(tmp_path, dynamics=dynamics, extra=extra), 2)


def test_an_existing_ensemble_folder_is_refused(tmp_path):
    source = _input(tmp_path)
    prepare_ensemble(source, 1)
    with pytest.raises(ValueError, match="already exists"):
        prepare_ensemble(source, 1)


def test_ensemble_runs_in_parallel_differ_by_seed_and_can_be_repeated_alone(tmp_path, capsys):
    source = _input(tmp_path)
    assert main(["ensemble", str(source), "--runs", "3", "--parallel", "2"]) == 0

    root = tmp_path / "water_ensemble"
    summary = (root / SUMMARY_NAME).read_text(encoding="utf-8")
    assert "3 of 3 runs finished" in summary and summary.count(" finished ") == 3
    assert "run_002" in capsys.readouterr().out
    velocities = [_velocities(root / f"run_00{i}" / "TRAJEC.xyz") for i in (1, 2, 3)]
    assert not np.allclose(velocities[0], velocities[1]) and not np.allclose(velocities[1], velocities[2])

    # a run folder repeats its run on its own: copy it next to the original and run it again
    copy = tmp_path / "water_ensemble" / "again"
    copy.mkdir()
    shutil.copy(root / "run_002" / "input.toml", copy / "input.toml")
    assert main(["run", str(copy / "input.toml")]) == 0
    assert (copy / "water_gqteaMD.log").read_text().splitlines()[1:] and np.allclose(
        np.loadtxt(copy / "water_gqteaMD.log", skiprows=1)[:, :6],
        np.loadtxt(root / "run_002" / "water_gqteaMD.log", skiprows=1)[:, :6],
    )


def test_failed_runs_are_reported_and_make_the_command_fail(tmp_path, capsys):
    provider = 'type = "gaussian"\ncommand = "/nonexistent/g16"\nroute = "# HF/STO-3G"'
    source = _input(tmp_path, provider=provider)
    assert main(["ensemble", str(source), "--runs", "2"]) == 1

    summary = (tmp_path / "water_ensemble" / SUMMARY_NAME).read_text(encoding="utf-8")
    assert summary.count("FAILED") == 2
    assert "run_001 failed: gqteaMD: error: Gaussian command not found" in summary
