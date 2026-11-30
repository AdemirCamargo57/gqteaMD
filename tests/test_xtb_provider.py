"""Tests for the optional xTB force provider."""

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

def _water_system_and_state() -> tuple[System, State]:
    """A slightly distorted water molecule, so the forces are not zero."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    positions = np.array([[0.0, 0.0, 0.0], [0.99, 0.0, 0.0], [-0.26, 0.95, 0.0]])
    state = State(positions=positions, velocities=np.zeros((3, 3)), forces=np.zeros((3, 3)))
    return system, state


def _assert_forces_match_finite_difference(provider, step: float = 1.0e-3) -> None:
    """Forces are minus the central finite-difference gradient of the energy."""
    system, state = _water_system_and_state()
    forces = provider.compute(system, state).forces
    for atom, axis in [(0, 0), (1, 0), (2, 1)]:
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
    pytest.importorskip("xtb.ase.calculator")
    if shutil.which("xtb") is None:
        pytest.skip("the xtb executable is not on PATH (it is part of the conda environment)")
    system, state = _water_system_and_state()
    from_python = XTBForceProvider(omp_num_threads=1).compute(system, state)
    from_command = XTBCommandForceProvider(
        command="xtb", omp_num_threads=1, workdir=tmp_path / "xtb_steps"
    ).compute(system, state)

    assert from_python.energy == pytest.approx(from_command.energy, abs=1.0e-5)
    np.testing.assert_allclose(from_python.forces, from_command.forces, atol=1.0e-4)
