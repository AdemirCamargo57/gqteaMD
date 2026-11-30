"""Tests for Gaussian input rendering, launching, and output parsing."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.units import HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, HARTREE_TO_EV
from gqteaMD.forces.gaussian import GaussianForceProvider, parse_gaussian_output


def test_parse_gaussian_force_output(tmp_path):
    """Gaussian force output should parse into eV and eV/angstrom units."""
    path = tmp_path / "sample.log"
    path.write_text(
        """
 SCF Done:  E(RB3LYP) =  -76.123456789     A.U. after   10 cycles
 -------------------------------------------------------------------
 Center     Atomic                   Forces (Hartrees/Bohr)
 Number     Number              X              Y              Z
 -------------------------------------------------------------------
      1          8          -0.049849321    0.000000000   -0.028780519
      2          1           0.046711997    0.000000000   -0.023346514
      3          1           0.003137324    0.000000000    0.052127033
 -------------------------------------------------------------------
""",
        encoding="utf-8",
    )
    result = parse_gaussian_output(path)
    assert result.energy == -76.123456789 * HARTREE_TO_EV
    assert result.forces.shape == (3, 3)
    np.testing.assert_allclose(
        result.forces[0, 0],
        -0.049849321 * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    )


def test_gaussian_provider_reports_missing_command(tmp_path):
    """A missing configured Gaussian executable should raise clearly."""
    provider = GaussianForceProvider(
        route="# HF/3-21G",
        charge=0,
        multiplicity=1,
        workdir=tmp_path,
        command=str(tmp_path / "missing-g16"),
    )

    with pytest.raises(FileNotFoundError, match="Gaussian command not found"):
        provider._resolve_command()


def test_gaussian_provider_rejects_invalid_nproc(tmp_path):
    """The provider should reject nonpositive Gaussian process counts."""
    with pytest.raises(ValueError, match="Gaussian nproc"):
        GaussianForceProvider(
            route="# HF/3-21G",
            charge=0,
            multiplicity=1,
            workdir=tmp_path,
            nproc=0,
        )


def test_gaussian_input_uses_unwrapped_positions(tmp_path):
    """Gaussian input should contain continuous coordinates and nproc."""
    provider = GaussianForceProvider(
        route="# AM1 Force",
        charge=0,
        multiplicity=1,
        workdir=tmp_path,
        nproc=4,
    )
    system = System(["C", "H"], np.array([12.0, 1.0]), Cell(20.0, 20.0, 20.0))
    state = State(
        positions=np.array([[19.7, 0.1, 16.3], [0.1, 19.1, 16.3]]),
        velocities=np.zeros((2, 3)),
        forces=np.zeros((2, 3)),
        step=2,
        image_flags=np.array([[-1, 0, -1], [0, -1, -1]]),
    )

    lines = provider._render_input(system, state).splitlines()
    coordinate_lines = [line.split() for line in lines if line.startswith((" C", " H"))]

    assert lines[0] == f"%chk={(tmp_path / 'step_000002.chk').resolve()}"
    assert lines[1] == "%nprocshared=4"
    assert coordinate_lines == [
        ["C", "-0.30000000", "0.10000000", "-3.70000000"],
        ["H", "0.10000000", "-0.90000000", "-3.70000000"],
    ]


def test_gaussian_run_uses_isolated_scratch_directory(tmp_path, monkeypatch):
    """Each Gaussian run should receive a temporary scratch directory."""
    provider = GaussianForceProvider(
        route="# AM1 Force",
        charge=0,
        multiplicity=1,
        workdir=tmp_path,
    )
    input_path = tmp_path / "step_000007.gjf"
    output_path = tmp_path / "step_000007.log"
    input_path.write_text("", encoding="utf-8")
    captured: dict[str, str] = {}

    def fake_run(*args, **kwargs):
        """Capture subprocess environment for the scratch-directory assertion."""
        scratch_dir = Path(kwargs["env"]["GAUSS_SCRDIR"])
        assert scratch_dir.is_dir()
        assert scratch_dir.parent == tmp_path
        assert scratch_dir.name.startswith("step_000007_scratch_")
        captured["scratch_dir"] = str(scratch_dir)
        return subprocess.CompletedProcess(args[0], 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    provider._run_gaussian("g16", input_path, output_path)

    assert not Path(captured["scratch_dir"]).exists()


def test_gaussian_run_passes_input_name_from_workdir(tmp_path, monkeypatch):
    """Linux Gaussian runs as `g16 step.gjf` from the work directory."""
    provider = GaussianForceProvider(
        route="# AM1 Force",
        charge=0,
        multiplicity=1,
        workdir=tmp_path,
    )
    input_path = tmp_path / "step_000006.gjf"
    output_path = tmp_path / "step_000006.log"
    input_path.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run(args, **kwargs):
        """Capture subprocess arguments and cwd."""
        captured["args"] = args
        captured["cwd"] = kwargs["cwd"]
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    provider._run_gaussian("/usr/local/g16/g16", input_path, output_path)

    assert captured["args"] == ["/usr/local/g16/g16", "step_000006.gjf"]
    assert Path(str(captured["cwd"])) == tmp_path


def test_real_gaussian_forces_match_finite_difference(tmp_path):
    """With Gaussian installed (g16 on PATH), forces agree with the energy's finite difference."""
    if shutil.which("g16") is None:
        pytest.skip("Gaussian 16 (g16) is not on PATH; source g16.profile to run this test")
    provider = GaussianForceProvider(
        route="# HF/STO-3G SCF=Tight", charge=0, multiplicity=1, workdir=tmp_path, command="g16"
    )
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    positions = np.array([[0.0, 0.0, 0.0], [0.99, 0.0, 0.0], [-0.26, 0.95, 0.0]])
    state = State(positions=positions, velocities=np.zeros((3, 3)), forces=np.zeros((3, 3)))
    step = 1.0e-3

    forces = provider.compute(system, state).forces
    energies = []
    for index, sign in enumerate((1.0, -1.0), start=1):
        displaced = positions.copy()
        displaced[1, 0] += sign * step
        energies.append(provider.compute(system, state.with_updates(positions=displaced, step=index)).energy)

    assert forces[1, 0] == pytest.approx(-(energies[0] - energies[1]) / (2.0 * step), rel=1.0e-3)
    assert not list(tmp_path.glob("*_scratch_*")), "per-step scratch folders must be removed"
