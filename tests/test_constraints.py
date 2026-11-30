"""Bond constraints: detection, SHAKE/RATTLE, degrees of freedom, dynamics and the thermostat."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint, Rattle, detect_h_bond_constraints
from gqteaMD.core.covalent_radii import COVALENT_RADII_ANGSTROM
from gqteaMD.core.masses import masses_for_symbols
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K
from gqteaMD.core.velocities import initial_velocities, maxwell_boltzmann_velocities
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.io.xyz import read_xyz
from gqteaMD.thermostats.bussi import BussiThermostat

ETHANOL = Path(__file__).resolve().parents[1] / "examples" / "ethanol.xyz"
CELL = Cell(20.0, 20.0, 20.0)


def _ethanol(constrained: bool = True) -> tuple[System, np.ndarray]:
    symbols, positions, _comment = read_xyz(ETHANOL)
    system = System(symbols, np.array(masses_for_symbols(symbols)), CELL)
    if constrained:
        system = replace(system, constraints=tuple(detect_h_bond_constraints(symbols, CELL, positions)))
    return system, positions


def _momentum(system: System, velocities: np.ndarray) -> np.ndarray:
    return np.sum(system.masses[:, None] * velocities, axis=0)


def _bond_rates(system: System, positions: np.ndarray, velocities: np.ndarray) -> list[float]:
    """d|r_ij|/dt along every constrained bond, in angstrom/fs."""
    rates = []
    for c in system.constraints:
        bond = CELL.minimum_image_displacement(positions[c.atom_i] - positions[c.atom_j])
        rates.append(float(np.dot(bond, velocities[c.atom_i] - velocities[c.atom_j]) / np.linalg.norm(bond)))
    return rates


# --- building blocks --------------------------------------------------------------------

def test_bond_constraint_validation():
    assert BondConstraint(3, 1, 1.0).pair == (1, 3)
    with pytest.raises(ValueError, match="two different atoms"):
        BondConstraint(2, 2, 1.0)
    with pytest.raises(ValueError, match="positive"):
        BondConstraint(0, 1, 0.0)
    with pytest.raises(ValueError, match="zero or greater"):
        BondConstraint(-1, 1, 1.0)


def test_covalent_radii_cover_every_element_and_match_ase():
    assert len(COVALENT_RADII_ANGSTROM) == 118
    data = pytest.importorskip("ase.data")
    for z, symbol in enumerate(data.chemical_symbols[1:119], start=1):
        assert COVALENT_RADII_ANGSTROM[symbol] == pytest.approx(float(data.covalent_radii[z])), symbol


def test_h_bonds_of_ethanol_are_the_five_ch_and_the_oh():
    system, positions = _ethanol()
    assert [c.pair for c in system.constraints] == [(0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)]
    for c in system.constraints:
        assert c.length_angstrom == pytest.approx(np.linalg.norm(positions[c.atom_i] - positions[c.atom_j]))


def test_h_bond_detection_works_beyond_the_uff_elements():
    positions = np.array([[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [-0.49, 1.40, 0.0], [-0.49, -0.70, 1.21], [-0.49, -0.70, -1.21]])
    assert len(detect_h_bond_constraints(["Si", "H", "H", "H", "H"], CELL, positions)) == 4


def test_system_counts_and_checks_constraints():
    system, _positions = _ethanol()
    assert system.degrees_of_freedom == 3 * 9 - 3 - 6
    with pytest.raises(ValueError, match="same pair"):
        replace(system, constraints=(BondConstraint(0, 3, 1.0), BondConstraint(3, 0, 1.1)))
    with pytest.raises(ValueError, match="beyond the 9 atoms"):
        replace(system, constraints=(BondConstraint(0, 9, 1.0),))
    # six atoms with all 15 pairs constrained: 3N - 3 - 15 = 0 (a rigid body needs only 3N - 6)
    all_pairs = tuple(BondConstraint(i, j, 1.0) for i in range(6) for j in range(i + 1, 6))
    with pytest.raises(ValueError, match="no degree of freedom"):
        System(["H"] * 6, np.full(6, 1.008), CELL, all_pairs)


def test_shake_restores_every_length_and_conserves_momentum():
    system, positions = _ethanol()
    rng = np.random.default_rng(1)
    velocities = maxwell_boltzmann_velocities(system.masses, 600.0, seed=1)
    moved = positions + 0.05 * rng.standard_normal(positions.shape)
    rattle = Rattle(system.constraints)
    new_positions, new_velocities = rattle.apply_positions(CELL, system.masses, positions, moved, velocities, 1.0)

    assert rattle.max_length_error(CELL, new_positions) < 1.0e-7
    np.testing.assert_allclose(_momentum(system, new_velocities), _momentum(system, velocities), atol=1e-12)
    centre = lambda p: np.sum(system.masses[:, None] * p, axis=0) / system.masses.sum()  # noqa: E731
    np.testing.assert_allclose(centre(new_positions), centre(moved), atol=1e-12)


def test_rattle_removes_every_bond_velocity_and_conserves_momentum():
    system, positions = _ethanol()
    velocities = maxwell_boltzmann_velocities(system.masses, 600.0, seed=2)
    new_velocities = Rattle(system.constraints).apply_velocities(CELL, system.masses, positions, velocities)
    assert max(abs(r) for r in _bond_rates(system, positions, new_velocities)) < 1.0e-7
    np.testing.assert_allclose(_momentum(system, new_velocities), _momentum(system, velocities), atol=1e-12)


def test_shake_works_across_the_cell_boundary():
    cell = Cell(10.0, 10.0, 10.0)
    system = System(["O", "H", "H", "H"], np.array([16.0, 1.008, 1.008, 1.008]), cell,
                    (BondConstraint(0, 1, 0.97),))
    positions = np.array([[9.8, 5.0, 5.0], [0.75, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 6.0, 5.0]])  # O-H across the face
    moved = positions + np.array([[0.02, 0.0, 0.0], [0.03, 0.01, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rattle = Rattle(system.constraints)
    new_positions, _ = rattle.apply_positions(cell, system.masses, positions, moved, np.zeros_like(moved), 0.5)
    assert rattle.max_length_error(cell, new_positions) < 1.0e-7


# --- velocities, temperature and the thermostat -----------------------------------------

def test_initial_velocities_respect_the_constraints_and_the_temperature():
    system, positions = _ethanol()
    velocities = initial_velocities(system, positions, 300.0, seed=5)
    state = State(positions, velocities, np.zeros_like(positions))
    assert state.temperature(system.masses, system.degrees_of_freedom) == pytest.approx(300.0)
    assert max(abs(r) for r in _bond_rates(system, positions, velocities)) < 1.0e-7
    np.testing.assert_allclose(_momentum(system, velocities), 0.0, atol=1e-10)


def test_initial_velocities_without_constraints_are_the_maxwell_boltzmann_ones():
    system, positions = _ethanol(constrained=False)
    np.testing.assert_allclose(
        initial_velocities(system, positions, 300.0, seed=9), maxwell_boltzmann_velocities(system.masses, 300.0, seed=9)
    )


def test_bussi_samples_the_constrained_number_of_degrees_of_freedom():
    """With very strong coupling, CSVR draws K from the canonical distribution: mean Nf kT / 2."""
    system, positions = _ethanol()
    state = State(positions, initial_velocities(system, positions, 300.0, seed=3), np.zeros_like(positions))
    thermostat = BussiThermostat(300.0, tau_fs=1.0e-6, timestep_fs=1.0, seed=4)
    kinetic = [thermostat.apply(system, state).kinetic_energy(system.masses) for _ in range(4000)]
    expected = 0.5 * system.degrees_of_freedom * BOLTZMANN_EV_PER_K * 300.0
    assert np.mean(kinetic) == pytest.approx(expected, rel=0.03)


# --- dynamics ---------------------------------------------------------------------------

def _run(system, positions, timestep_fs, total_fs=500.0):
    # UFF without torsions and inversions: those terms are finite differences, slow for a test,
    # and the bonds, angles and nonbonded terms are enough to test the integrator
    provider = UFFForceProvider(torsions=[], inversions=[])
    state = State(positions, initial_velocities(system, positions, 600.0, seed=2026), np.zeros_like(positions))
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(timestep_fs)
    totals, worst_length, worst_rate = [], 0.0, 0.0
    rattle = Rattle(system.constraints)
    for _ in range(int(round(total_fs / timestep_fs))):
        state = integrator.step(system, state, provider)
        totals.append(state.kinetic_energy(system.masses) + state.energy)
        if system.constraints:
            unwrapped = state.unwrapped_positions(CELL)
            worst_length = max(worst_length, rattle.max_length_error(CELL, unwrapped))
            worst_rate = max(worst_rate, max(abs(r) for r in _bond_rates(system, unwrapped, state.velocities)))
    return float(np.ptp(totals)), worst_length, worst_rate


def test_constrained_dynamics_keeps_the_bonds_and_conserves_energy_at_1_fs():
    """UFF ethanol, 500 fs: constrained 1 fs steps conserve energy as well as free 0.5 fs steps."""
    constrained, positions = _ethanol()
    free, _ = _ethanol(constrained=False)
    range_constrained, worst_length, worst_rate = _run(constrained, positions, 1.0)
    range_free_half, _, _ = _run(free, positions, 0.5)
    range_free_one, _, _ = _run(free, positions, 1.0)

    assert worst_length < 1.0e-7
    assert worst_rate < 1.0e-6
    assert range_constrained < 1.5 * range_free_half
    assert range_constrained < 0.5 * range_free_one


# --- TOML and command line --------------------------------------------------------------

def _write_ethanol_run(tmp_path: Path, constraints: str, steps: int = 20, extra: str = "") -> Path:
    (tmp_path / "ethanol.xyz").write_text(ETHANOL.read_text(encoding="utf-8"), encoding="utf-8")
    path = tmp_path / "run.toml"
    path.write_text(
        f"""
[input]
xyz = "ethanol.xyz"

[cell]
a = 20.0
b = 20.0
c = 20.0

[dynamics]
timestep_fs = 1.0
steps = {steps}
temperature_K = 300.0
seed = 7

[force_provider]
type = "uff"
torsions = []
inversions = []

{constraints}

[output]
trajectory = "traj.xyz"
log = "md.log"
{extra}
""",
        encoding="utf-8",
    )
    return path


def _log(tmp_path: Path) -> list[list[float]]:
    return [[float(v) for v in line.split()] for line in (tmp_path / "md.log").read_text().splitlines()[1:]]


def _frames(tmp_path: Path) -> list[np.ndarray]:
    lines = (tmp_path / "traj.xyz").read_text().splitlines()
    frames, i = [], 0
    while i < len(lines):
        natoms = int(lines[i])
        frames.append(np.array([[float(v) for v in line.split()[1:4]] for line in lines[i + 2 : i + 2 + natoms]]))
        i += 2 + natoms
    return frames


def test_toml_h_bonds_keep_their_lengths_and_the_log_uses_the_reduced_count(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_write_ethanol_run(tmp_path, "[constraints]\nh_bonds = true"))

    system, positions = _ethanol()
    assert _log(tmp_path)[0][5] == pytest.approx(300.0)  # temperature over 3N - 3 - 6
    for frame in _frames(tmp_path):
        assert Rattle(system.constraints).max_length_error(CELL, frame) < 1.0e-7


def test_toml_explicit_bond_with_a_length_is_reached_at_the_start(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(
        _write_ethanol_run(tmp_path, "[constraints]\nbonds = [ { atoms = [0, 1], length_angstrom = 1.50 } ]", steps=3)
    )
    for frame in _frames(tmp_path):
        assert np.linalg.norm(frame[0] - frame[1]) == pytest.approx(1.50, abs=1e-6)


def test_toml_constraints_survive_a_restart_with_the_input_lengths(tmp_path):
    from gqteaMD.cli import run_config_command

    config = _write_ethanol_run(tmp_path, "[constraints]\nh_bonds = true", steps=10,
                                extra="\n[restart]\npath = \"RESTART\"\ninterval = 5")
    run_config_command(config)
    text = config.read_text(encoding="utf-8").replace("interval = 5", "interval = 5\nresume_from_RESTART = true")
    config.write_text(text, encoding="utf-8")
    run_config_command(config)

    system, _positions = _ethanol()
    frames = _frames(tmp_path)
    assert len(frames) == 11 + 11  # first run: steps 0-10; resumed run: step 10 again, then 11-20
    for frame in frames:
        assert Rattle(system.constraints).max_length_error(CELL, frame) < 1.0e-7


def test_toml_constraint_errors_are_clear(tmp_path):
    from gqteaMD.cli import run_config_command

    with pytest.raises(ValueError, match="beyond the 9 atoms"):
        run_config_command(_write_ethanol_run(tmp_path, "[constraints]\nbonds = [ { atoms = [0, 12] } ]"))
    with pytest.raises(ValueError, match=r"atoms = \[0, 1\]"):
        run_config_command(_write_ethanol_run(tmp_path, "[constraints]\nbonds = [ [0, 1] ]"))


def test_quick_run_flag_constrains_the_h_bonds(tmp_path):
    from gqteaMD.cli import main

    (tmp_path / "ethanol.xyz").write_text(ETHANOL.read_text(encoding="utf-8"), encoding="utf-8")
    main(["run", str(tmp_path / "ethanol.xyz"), "--dt-fs", "1.0", "--steps", "10", "--force-provider", "uff",
          "--temperature", "300", "--seed", "1", "--constrain-h-bonds", "--trajectory", "traj.xyz", "--log", "md.log"])

    system, _positions = _ethanol()
    assert _log(tmp_path)[0][5] == pytest.approx(300.0)
    for frame in _frames(tmp_path):
        assert Rattle(system.constraints).max_length_error(CELL, frame) < 1.0e-7
