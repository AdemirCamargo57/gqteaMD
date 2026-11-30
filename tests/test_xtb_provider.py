"""Tests for the optional xTB force provider."""

import importlib.util
import os
import shutil
import subprocess

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.units import HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, HARTREE_TO_EV
from gqteaMD.forces.xtb import XTBCommandForceProvider, XTBForceProvider, parse_xtb_gradient


class FakeAtoms:
    """Small ASE Atoms stand-in for provider unit tests."""

    instances = []

    def __init__(self, symbols, positions, cell=None, pbc=False):
        self.symbols = symbols
        self.positions = np.asarray(positions, dtype=float)
        self.cell = cell
        self.pbc = pbc
        self.calc = None
        self.initial_charges = None
        self.initial_magnetic_moments = None
        FakeAtoms.instances.append(self)

    def __len__(self):
        return len(self.symbols)

    def set_initial_charges(self, charges):
        self.initial_charges = np.asarray(charges, dtype=float)

    def set_initial_magnetic_moments(self, moments):
        self.initial_magnetic_moments = np.asarray(moments, dtype=float)

    def get_potential_energy(self):
        return self.calc.energy

    def get_forces(self):
        return self.calc.forces


class FakeXTB:
    """Small xtb-python ASE calculator stand-in."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.energy = -137.5
        self.forces = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
        FakeXTB.instances.append(self)


def test_xtb_provider_returns_energy_and_forces(monkeypatch):
    """xTB provider should pass ASE energy and forces through unchanged."""
    FakeAtoms.instances.clear()
    FakeXTB.instances.clear()
    monkeypatch.setenv("OMP_NUM_THREADS", "old")
    monkeypatch.setenv("MKL_NUM_THREADS", "old")
    monkeypatch.setattr("gqteaMD.forces.xtb._load_ase_xtb", lambda: (FakeAtoms, FakeXTB))
    system = System(["H", "H"], masses=[1.0, 1.0], cell=Cell(10.0, 11.0, 12.0))
    state = State(
        positions=[[0.5, 0.0, 0.0], [9.8, 0.0, 0.0]],
        velocities=np.zeros((2, 3)),
        forces=np.zeros((2, 3)),
        image_flags=[[0, 0, 0], [-1, 0, 0]],
    )
    provider = XTBForceProvider(
        method="GFN1-xTB",
        charge=1.0,
        multiplicity=3,
        accuracy=0.5,
        electronic_temperature=500.0,
        max_iterations=99,
        omp_num_threads=6,
        solvent="water",
        cache_api=False,
    )

    result = provider.compute(system, state)

    assert result.energy == pytest.approx(-137.5)
    np.testing.assert_allclose(result.forces, [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    assert result.metadata["provider"] == "xtb"
    assert result.metadata["method"] == "GFN1-xTB"
    assert result.metadata["omp_num_threads"] == 6
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["MKL_NUM_THREADS"] == "6"
    atoms = FakeAtoms.instances[0]
    np.testing.assert_allclose(atoms.positions, [[0.5, 0.0, 0.0], [-0.2, 0.0, 0.0]])
    # an isolated molecule: no cell and no periodic boundaries reach xTB
    assert atoms.cell is None
    assert atoms.pbc is False
    np.testing.assert_allclose(atoms.initial_charges, [1.0, 0.0])
    np.testing.assert_allclose(atoms.initial_magnetic_moments, [2.0, 0.0])
    assert FakeXTB.instances[0].kwargs == {
        "method": "GFN1-xTB",
        "accuracy": 0.5,
        "electronic_temperature": 500.0,
        "max_iterations": 99,
        "solvent": "water",
        "cache_api": False,
    }


def test_xtb_provider_validates_force_shape(monkeypatch):
    """A malformed calculator force array should fail before integration."""
    class BadForcesXTB(FakeXTB):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.forces = np.zeros((1, 3))

    monkeypatch.setattr("gqteaMD.forces.xtb._load_ase_xtb", lambda: (FakeAtoms, BadForcesXTB))
    system = System(["H", "H"], masses=[1.0, 1.0], cell=Cell(10.0, 10.0, 10.0))
    state = State(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)))

    with pytest.raises(ValueError, match="xTB returned force shape"):
        XTBForceProvider().compute(system, state)


def test_xtb_provider_rejects_invalid_settings():
    """Invalid xTB settings should raise clear configuration errors."""
    with pytest.raises(ValueError, match="multiplicity"):
        XTBForceProvider(multiplicity=0)
    with pytest.raises(ValueError, match="accuracy"):
        XTBForceProvider(accuracy=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        XTBForceProvider(max_iterations=0)
    with pytest.raises(ValueError, match="omp_num_threads"):
        XTBForceProvider(omp_num_threads=0)
    with pytest.raises(ValueError, match="omp_num_threads"):
        XTBCommandForceProvider(omp_num_threads=0)


def test_parse_xtb_engrad_converts_gradient_to_forces(tmp_path):
    """xTB .engrad files should convert Hartree and Hartree/Bohr to gqteaMD units."""
    engrad = tmp_path / "step.engrad"
    engrad.write_text(
        """
#
# Number of atoms
#
 2
#
# The current total energy in Eh
#
 -1.5
#
# The current gradient in Eh/bohr
#
 0.1
 0.2
 0.3
 -0.1
 -0.2
 -0.3
""",
        encoding="utf-8",
    )

    energy, forces = parse_xtb_gradient(engrad, 2)

    assert energy == pytest.approx(-1.5 * HARTREE_TO_EV)
    np.testing.assert_allclose(
        forces,
        -np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    )


def test_xtb_command_provider_runs_executable_and_parses_engrad(tmp_path, monkeypatch):
    """Command provider should run xTB gradient mode and parse the generated engrad file."""
    command = tmp_path / "xtb"
    command.write_text("", encoding="utf-8")
    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["cwd"] = kwargs["cwd"]
        captured["env"] = kwargs["env"]
        Path = type(tmp_path)
        cwd = Path(kwargs["cwd"])
        (cwd / "step_000003.engrad").write_text(
            """
#
# Number of atoms
#
 1
#
# The current total energy in Eh
#
 -2.0
#
# The current gradient in Eh/bohr
#
 0.01
 0.02
 0.03
""",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    system = System(["H"], masses=[1.0], cell=Cell(10.0, 10.0, 10.0))
    state = State(
        positions=[[9.5, 0.0, 0.0]],
        velocities=np.zeros((1, 3)),
        forces=np.zeros((1, 3)),
        image_flags=[[-1, 0, 0]],
        step=3,
    )
    provider = XTBCommandForceProvider(
        command=str(command),
        method="GFN1-xTB",
        charge=0,
        multiplicity=2,
        omp_num_threads=8,
        workdir=tmp_path / "xtb_steps",
    )

    result = provider.compute(system, state)

    assert result.energy == pytest.approx(-2.0 * HARTREE_TO_EV)
    np.testing.assert_allclose(
        result.forces,
        -np.array([[0.01, 0.02, 0.03]]) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    )
    assert captured["args"][:3] == [str(command), "step_000003.xyz", "--grad"]
    assert captured["env"]["OMP_NUM_THREADS"] == "8"
    assert captured["env"]["MKL_NUM_THREADS"] == "8"
    assert "--gfn" in captured["args"]
    assert "1" in captured["args"]
    assert "--uhf" in captured["args"]
    assert (tmp_path / "xtb_steps" / "step_000003" / "step_000003.xyz").read_text(encoding="utf-8").splitlines()[2].split()[1:] == [
        "-0.5000000000",
        "0.0000000000",
        "0.0000000000",
    ]


# --- Real xTB (part of the conda environment; skipped where it is missing) ---------------

def _require_xtb_python() -> None:
    """Skip unless xtb-python is installed, without importing it.

    Importing xtb here would start OpenMP before the provider sets OMP_NUM_THREADS, and xtb
    would then use every core: about 10 times slower for these small molecules.
    """
    if importlib.util.find_spec("xtb") is None or importlib.util.find_spec("ase") is None:
        pytest.skip("xtb-python and ASE are not installed (they are part of the conda environment)")


def _water_system_and_state() -> tuple[System, State]:
    """A slightly distorted water molecule, so the forces are not zero.

    No atom pair lies along a Cartesian axis: xtb 6.7.1 (the conda-forge build that
    xtb-python 22.1 requires) returns wrong GFN2/GFN1 gradients for an exactly axis-aligned
    pair, a bug fixed in xtb 6.8.0 (see USER_MANUAL.md, xTB force provider).
    """
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    positions = np.array([[0.02, -0.03, 0.01], [0.98, 0.11, -0.07], [-0.31, 0.92, 0.05]])
    state = State(positions=positions, velocities=np.zeros((3, 3)), forces=np.zeros((3, 3)))
    return system, state


def _assert_forces_match_finite_difference(provider, step: float = 1.0e-3) -> None:
    """Forces are minus the central finite-difference gradient of the energy, every component."""
    system, state = _water_system_and_state()
    forces = provider.compute(system, state).forces
    for atom, axis in [(atom, axis) for atom in range(3) for axis in range(3)]:
        energies = []
        for sign in (1.0, -1.0):
            displaced = state.positions.copy()
            displaced[atom, axis] += sign * step
            energies.append(provider.compute(system, state.with_updates(positions=displaced)).energy)
        numerical_force = -(energies[0] - energies[1]) / (2.0 * step)
        assert forces[atom, axis] == pytest.approx(numerical_force, rel=2.0e-3, abs=2.0e-3)


def test_real_xtb_executable_forces_match_finite_difference(tmp_path):
    """The xtb executable path gives forces consistent with its own energies."""
    if shutil.which("xtb") is None:
        pytest.skip("the xtb executable is not on PATH (it is part of the conda environment)")
    provider = XTBCommandForceProvider(command="xtb", omp_num_threads=1, workdir=tmp_path / "xtb_steps")
    _assert_forces_match_finite_difference(provider)


def test_real_xtb_python_matches_executable(tmp_path):
    """xtb-python through ASE and the xtb executable agree on GFN2-xTB energy and forces."""
    pytest.importorskip("ase")
    _require_xtb_python()
    if shutil.which("xtb") is None:
        pytest.skip("the xtb executable is not on PATH (it is part of the conda environment)")
    system, state = _water_system_and_state()
    from_python = XTBForceProvider(omp_num_threads=1).compute(system, state)
    from_command = XTBCommandForceProvider(
        command="xtb", omp_num_threads=1, workdir=tmp_path / "xtb_steps"
    ).compute(system, state)

    assert from_python.energy == pytest.approx(from_command.energy, abs=1.0e-5)
    np.testing.assert_allclose(from_python.forces, from_command.forces, atol=1.0e-4)


def test_xtbpath_points_at_the_environment_parameters(tmp_path, monkeypatch):
    """Without XTBPATH, the runs get <prefix>/share/xtb when it holds the GFN0 parameters."""
    from gqteaMD.forces import xtb as xtb_module

    (tmp_path / "share" / "xtb").mkdir(parents=True)
    (tmp_path / "share" / "xtb" / "param_gfn0-xtb.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr(xtb_module.sys, "prefix", str(tmp_path))
    monkeypatch.delenv("XTBPATH", raising=False)

    env = xtb_module._environment_with_omp_num_threads(None)
    assert env is not None and env["XTBPATH"] == str(tmp_path / "share" / "xtb")

    monkeypatch.setenv("XTBPATH", "/opt/my-xtb-params")
    assert xtb_module._environment_with_omp_num_threads(None) is None


def test_xtbpath_is_left_alone_without_the_parameter_folder(tmp_path, monkeypatch):
    """Outside a conda environment with xtb, nothing is added."""
    from gqteaMD.forces import xtb as xtb_module

    monkeypatch.setattr(xtb_module.sys, "prefix", str(tmp_path))
    monkeypatch.delenv("XTBPATH", raising=False)
    assert xtb_module._environment_with_omp_num_threads(None) is None


@pytest.mark.parametrize("method", ["GFN2-xTB", "GFN1-xTB", "GFN0-xTB", "GFN-FF"])
def test_real_xtb_methods_run(method, tmp_path, monkeypatch):
    """Every method name gqteaMD offers runs with the environment's xtb (GFN0 needs XTBPATH)."""
    monkeypatch.chdir(tmp_path)  # xtb-python's GFN-FF writes gfnff_topo into the working directory
    if shutil.which("xtb") is None:
        pytest.skip("the xtb executable is not on PATH (it is part of the conda environment)")
    system, state = _water_system_and_state()
    result = XTBCommandForceProvider(command="xtb", method=method, workdir=tmp_path).compute(system, state)
    assert np.isfinite(result.energy) and np.all(np.isfinite(result.forces))
    if method != "GFN0-xTB":  # xtb-python 22.1 cannot construct a GFN0-xTB calculator
        _require_xtb_python()
        in_process = XTBForceProvider(method=method).compute(system, state)
        assert in_process.energy == pytest.approx(result.energy, abs=1.0e-4)


def test_real_xtb_dynamics_with_constrained_h_bonds_at_1_fs(tmp_path, monkeypatch):
    """GFN2-xTB ethanol, 100 fs at 1 fs with every X-H bond constrained: bonds kept, energy conserved."""
    _require_xtb_python()
    monkeypatch.chdir(tmp_path)  # xtb-python writes scratch files into the working directory
    from dataclasses import replace
    from pathlib import Path

    from gqteaMD.core.constraints import Rattle, detect_h_bond_constraints
    from gqteaMD.core.masses import masses_for_symbols
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.io.xyz import read_xyz

    symbols, positions, _comment = read_xyz(Path(__file__).resolve().parents[1] / "examples" / "ethanol.xyz")
    cell = Cell(20.0, 20.0, 20.0)
    system = System(symbols, np.array(masses_for_symbols(symbols)), cell)
    system = replace(system, constraints=tuple(detect_h_bond_constraints(symbols, cell, positions)))
    provider = XTBForceProvider(omp_num_threads=1)
    state = State(positions, initial_velocities(system, positions, 600.0, seed=2026), np.zeros_like(positions))
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(1.0)
    totals = []
    for _ in range(100):
        state = integrator.step(system, state, provider)
        totals.append(state.kinetic_energy(system.masses) + state.energy)
        assert Rattle(system.constraints).max_length_error(cell, state.unwrapped_positions(cell)) < 1.0e-7
    assert (max(totals) - min(totals)) * 1000.0 < 10.0  # meV; kinetic energy is about 300 meV
