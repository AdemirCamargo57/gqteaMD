"""The molecular pressure from the virial, and the pressure log."""

from dataclasses import replace

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K, EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType

ARGON = LennardJonesType(0.0104, 3.40)


def _argon_box(n_side=4, spacing=4.2, seed=1, temperature=120.0):
    rng = np.random.default_rng(seed)
    grid = np.array([[a, b, c] for a in range(n_side) for b in range(n_side) for c in range(n_side)], dtype=float)
    positions = (grid + 0.5) * spacing + rng.uniform(-0.2, 0.2, grid.shape)
    box = n_side * spacing
    system = System(["Ar"] * len(positions), np.full(len(positions), 39.948), Cell(box, box, box))
    velocities = initial_velocities(system, positions, temperature, seed=seed)
    return system, State(positions, velocities, np.zeros_like(positions))


def _with_forces(provider, system, state):
    result = provider.compute(system, state)
    return state.with_updates(forces=result.forces, energy=result.energy, virial=result.virial)


def _kinetic_twice(system, state):
    return float(np.sum(system.masses[:, None] * state.velocities**2) / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2)


def test_for_atoms_the_molecular_pressure_is_the_atomic_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    state = _with_forces(ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=8.0),
                         system, state)
    expected = (_kinetic_twice(system, state) + np.trace(state.virial)) / (3.0 * system.cell.volume)
    assert PressureCalculator(system).pressure(system, state) == pytest.approx(expected, rel=1e-12)


def test_an_ideal_gas_has_the_kinetic_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    ideal = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": LennardJonesType(0.0, 3.4)}, cutoff_angstrom=8.0)
    state = _with_forces(ideal, system, state)
    expected = _kinetic_twice(system, state) / (3.0 * system.cell.volume)
    assert PressureCalculator(system).pressure(system, state) == pytest.approx(expected, rel=1e-12)


def _diatomics(bond_k, constrained=False):
    """32 Ar2 'molecules' (bond 2.0 angstrom) in a box; LJ between molecules."""
    system, state = _argon_box()
    positions = state.positions.copy()
    for m in range(0, system.natoms, 2):
        positions[m + 1] = positions[m] + np.array([2.0, 0.0, 0.0])
    if constrained:
        constraints = tuple(BondConstraint(m, m + 1, 2.0) for m in range(0, system.natoms, 2))
        system = replace(system, constraints=constraints)
        provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=8.0)
    else:
        bonds = [HarmonicBond(m, m + 1, bond_k, 1.9) for m in range(0, system.natoms, 2)]
        provider = ClassicalForceProvider(["Ar"] * system.natoms, bonds, {"Ar": ARGON}, cutoff_angstrom=8.0)
    return system, _with_forces(provider, system, state.with_updates(positions=positions)), provider


def test_intramolecular_forces_do_not_change_the_molecular_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    soft_system, soft_state, soft = _diatomics(bond_k=1.0)
    stiff_system, stiff_state, stiff = _diatomics(bond_k=50.0)
    assert np.trace(soft_state.virial) != pytest.approx(np.trace(stiff_state.virial))  # the atomic virial differs
    soft_p = PressureCalculator(soft_system, soft.molecule_bonds()).pressure(soft_system, soft_state)
    stiff_p = PressureCalculator(stiff_system, stiff.molecule_bonds()).pressure(stiff_system, stiff_state)
    assert soft_p == pytest.approx(stiff_p, rel=1e-8)


def test_constraints_make_molecules_too():
    """Constrained pairs, with the intramolecular LJ pair not excluded, give the same molecular
    pressure as bonded pairs whose LJ is excluded: intramolecular forces drop out either way."""
    from gqteaMD.core.pressure import PressureCalculator

    bonded_system, bonded_state, bonded = _diatomics(bond_k=1.0)
    constrained_system, constrained_state, constrained = _diatomics(bond_k=0.0, constrained=True)
    a = PressureCalculator(bonded_system, bonded.molecule_bonds()).pressure(bonded_system, bonded_state)
    b = PressureCalculator(constrained_system, constrained.molecule_bonds()).pressure(constrained_system, constrained_state)
    assert b == pytest.approx(a, rel=1e-7)  # large intramolecular terms cancel


def test_density():
    from gqteaMD.core.pressure import density_g_cm3

    system, _state = _argon_box()
    expected = system.natoms * 39.948 / system.cell.volume * 1.66053906660
    assert density_g_cm3(system) == pytest.approx(expected, rel=1e-12)


def _argon_toml(tmp_path, output="", provider_type="classical", thermostat=""):
    system, state = _argon_box(n_side=3, spacing=4.0)
    lines = [f"Ar {x:.6f} {y:.6f} {z:.6f}" for x, y, z in state.positions]
    (tmp_path / "argon.xyz").write_text(f"{system.natoms}\nargon\n" + "\n".join(lines) + "\n")
    provider = (
        '[force_provider]\ntype = "classical"\ncutoff_angstrom = 5.5\n'
        "[force_provider.lennard_jones.Ar]\nepsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"
        if provider_type == "classical"
        else '[force_provider]\ntype = "harmonic"\n'
    )
    path = tmp_path / "argon.toml"
    path.write_text(
        f'[input]\nxyz = "argon.xyz"\n[cell]\na = 12.0\nb = 12.0\nc = 12.0\n'
        f"[dynamics]\ntimestep_fs = 2.0\nsteps = 5\ntemperature_K = 100.0\nseed = 3\n{thermostat}\n"
        f"{provider}\n[output]\n{output}\n",
        encoding="utf-8",
    )
    return path


def test_the_log_gains_volume_pressure_and_density(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_argon_toml(tmp_path, "log_pressure = true", thermostat='thermostat = "langevin"'))
    lines = (tmp_path / "argon_gqteaMD.log").read_text().splitlines()
    header = lines[0].split()
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    row = [float(v) for v in lines[-1].split()]
    assert row[header.index("volume_A3")] == pytest.approx(1728.0)
    assert row[header.index("density_g_cm3")] == pytest.approx(27 * 39.948 / 1728.0 * 1.66053906660, rel=1e-6)
    assert np.isfinite(row[header.index("pressure_bar")])


def test_without_log_pressure_the_log_is_unchanged(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_argon_toml(tmp_path))
    assert (tmp_path / "argon_gqteaMD.log").read_text().splitlines()[0].split()[-1] == "CPU_s"


def test_log_pressure_needs_a_provider_with_a_virial(tmp_path):
    from gqteaMD.cli import run_config_command

    with pytest.raises(ValueError, match=r"log_pressure needs a force provider that computes the virial"):
        run_config_command(_argon_toml(tmp_path, "log_pressure = true", provider_type="harmonic"))


def _lj_gas_compressibility(steps=12000, equilibration=2000, sample_every=5):
    """A dilute Lennard-Jones gas (argon parameters, T* = 1.5, rho* = 0.03, 216 atoms, cutoff 3 sigma
    with the tail correction) under a Langevin thermostat: the measured compressibility factor
    Z = P V / (N kT), and the expected (N - 1)/N + B2 rho (the center of mass is at rest, so the
    kinetic pressure is (N - 1) kT / V; B3 rho^2 (B3 ~ 2.4 sigma^6 at T* = 1.5, about +0.002 here) and statistical scatter leave the
    measured Z a few thousandths above this value; the time-step bias is negligible. The check
    validates the virial, the kinetic part and B2; it cannot tell the tail correction on from off
    (about -0.012 in Z here, partly cancelled by the cutoff boundary terms), whose formulas the
    unit tests check exactly)."""
    from scipy.integrate import quad

    from gqteaMD.core.pressure import PressureCalculator
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.thermostats.langevin import LangevinThermostat

    eps, sigma, n = 0.0104, 3.40, 216
    kt = 1.5 * eps
    temperature = kt / BOLTZMANN_EV_PER_K
    rho = 0.03 / sigma**3
    box = (n / rho) ** (1.0 / 3.0)
    grid = np.array([[a, b, c] for a in range(6) for b in range(6) for c in range(6)], dtype=float)
    positions = (grid + 0.5) * box / 6.0
    system = System(["Ar"] * n, np.full(n, 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * n, [], {"Ar": LennardJonesType(eps, sigma)},
                                      cutoff_angstrom=3.0 * sigma, tail_correction=True)
    state = _with_forces(provider, system, State(positions, initial_velocities(system, positions, temperature, seed=2),
                                                 np.zeros_like(positions)))
    integrator = VelocityVerletIntegrator(5.0)
    thermostat = LangevinThermostat(temperature, tau_fs=200.0, timestep_fs=5.0, seed=5)
    calculator = PressureCalculator(system)
    samples = []
    for step in range(steps):
        state = thermostat.apply(system, integrator.step(system, state, provider))
        if step >= equilibration and step % sample_every == 0:
            samples.append(calculator.pressure(system, state))
    z = float(np.mean(samples)) * system.cell.volume / (n * kt)

    def mayer(r):
        u = 4.0 * eps * ((sigma / r) ** 12 - (sigma / r) ** 6)
        return (np.exp(-u / kt) - 1.0) * r * r

    b2 = -2.0 * np.pi * (quad(mayer, 1e-6, 3.0 * sigma, limit=200)[0] + quad(mayer, 3.0 * sigma, np.inf, limit=200)[0])
    return z, (n - 1) / n + b2 * rho


def test_a_dilute_lj_gas_follows_the_second_virial_coefficient():
    z, expected = _lj_gas_compressibility()
    assert z == pytest.approx(expected, abs=0.015)
    assert z < 0.975  # the attraction is seen: an ideal gas would give (N-1)/N = 0.995


def test_a_provider_without_a_virial_is_refused_before_any_force_call():
    from gqteaMD.forces.base import ForceResult
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation

    class Counting:
        calls = 0

        def compute(self, system, state):
            Counting.calls += 1
            return ForceResult(energy=0.0, forces=np.zeros_like(state.positions))

    system, state = _argon_box()
    simulation = Simulation(system, state, VelocityVerletIntegrator(1.0), Counting(), log_pressure=True)
    with pytest.raises(ValueError, match=r"\[output\] log_pressure needs a force provider that computes the virial"):
        simulation.run(1, log_path=None)
    assert Counting.calls == 0


def test_a_pressure_calculator_for_a_provider():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    bonds = [HarmonicBond(0, 1, 1.0, 4.2)]
    provider = ClassicalForceProvider(["Ar"] * system.natoms, bonds, {"Ar": ARGON}, cutoff_angstrom=8.0)
    calculator = PressureCalculator.for_provider(system, provider, "The barostat")
    assert calculator.molecules.count == system.natoms - 1
    with pytest.raises(ValueError, match="The barostat needs a force provider that computes the virial"):
        PressureCalculator.for_provider(system, object(), "The barostat")
