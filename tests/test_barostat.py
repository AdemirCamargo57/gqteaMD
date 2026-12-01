"""The C-rescale barostat: scaling, energy bookkeeping, constraints, restarts and refusals."""

from dataclasses import replace

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint, Rattle
from gqteaMD.core.molecules import Molecules
from gqteaMD.core.state import State, System
from gqteaMD.core.units import EV_PER_ANGSTROM3_TO_BAR
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

ARGON = LennardJonesType(0.0104, 3.40)


def _argon(n_side=2, lattice=5.72, temperature=90.0, seed=1, cutoff=5.0, step=10):
    """An fcc argon box (32 atoms, 11.44 angstrom) with forces, energy and virial, at a barostat step."""
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    positions = np.array(
        [(np.array([i, j, k]) + b) * lattice for i in range(n_side) for j in range(n_side) for k in range(n_side) for b in basis]
    )
    box = n_side * lattice
    system = System(["Ar"] * len(positions), np.full(len(positions), 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * len(positions), [], {"Ar": ARGON}, cutoff_angstrom=cutoff,
                                      tail_correction=True)
    state = State(positions, initial_velocities(system, positions, temperature, seed=seed), np.zeros_like(positions))
    return system, _with_forces(provider, system, state.with_updates(step=step)), provider


def _with_forces(provider, system, state):
    result = provider.compute(system, state)
    return state.with_updates(forces=result.forces, energy=result.energy, virial=result.virial,
                              total_energy=state.kinetic_energy(system.masses) + result.energy)


def _barostat(**overrides):
    from gqteaMD.barostats.c_rescale import CRescaleBarostat

    params = dict(pressure_bar=1.0, temperature_K=90.0, tau_fs=500.0, compressibility_per_bar=2.0e-4,
                  timestep_fs=5.0, interval=10, seed=3)
    params.update(overrides)
    return CRescaleBarostat(**params)


def _conserved(barostat, system, state):
    return state.kinetic_energy(system.masses) + state.energy + barostat.conserved_energy_term(system)


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"temperature_K": 0.0}, "temperature_K must be positive"),
        ({"tau_fs": 0.0}, "tau_fs must be positive"),
        ({"compressibility_per_bar": 0.0}, "compressibility_per_bar must be positive"),
        ({"timestep_fs": 0.0}, "timestep_fs must be positive"),
        ({"interval": 0}, "interval must be a positive integer"),
    ],
)
def test_parameters_are_checked(bad, message):
    with pytest.raises(ValueError, match=message):
        _barostat(**bad)


def test_the_barostat_acts_only_every_interval_steps():
    system, state, provider = _argon(step=7)
    new_system, new_state = _barostat().apply(system, state, provider)
    assert new_system is system and new_state is state


def test_the_conserved_term_is_p0_v_plus_the_heat():
    system, _state, _provider = _argon()
    barostat = _barostat(pressure_bar=250.0)
    assert barostat.conserved_energy_term(system) == pytest.approx(250.0 / EV_PER_ANGSTROM3_TO_BAR * system.cell.volume)


def test_scaling_moves_whole_molecules_and_their_centers():
    """Two diatomics, one across the box face: bonds keep their vectors, centers scale by mu,
    center-of-mass velocities by 1/mu, internal velocities stay, unwrapped coordinates stay continuous."""
    from gqteaMD.barostats.c_rescale import CRescaleBarostat

    cell = Cell(11.44, 11.44, 11.44)
    system = System(["Ar"] * 4, np.array([39.948, 20.0, 39.948, 39.948]), cell)
    positions = np.array([[0.2, 5.0, 5.0], [10.44, 5.0, 5.0], [5.0, 2.0, 3.0], [5.0, 3.5, 3.0]])  # 0-1 across x
    velocities = np.random.default_rng(2).normal(0.0, 0.01, (4, 3))
    state = State(positions, velocities, np.zeros((4, 3)), image_flags=np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -1]]))
    molecules = Molecules(4, [(0, 1), (2, 3)])
    mu = 1.05
    new_system, new_state = CRescaleBarostat.scale(system, state, mu, molecules)
    np.testing.assert_allclose(new_system.cell.lengths, cell.lengths * mu)
    old = molecules.local_positions(cell, state.unwrapped_positions(cell))
    new = new_state.unwrapped_positions(new_system.cell)
    for a, b in ((0, 1), (2, 3)):
        np.testing.assert_allclose(new[a] - new[b], old[a] - old[b], atol=1e-12)  # bond vectors unchanged
    np.testing.assert_allclose(molecules.centers(system.masses, new), mu * molecules.centers(system.masses, old), atol=1e-12)
    old_v = molecules.center_velocities(system.masses, velocities)
    np.testing.assert_allclose(molecules.center_velocities(system.masses, new_state.velocities), old_v / mu, atol=1e-15)
    np.testing.assert_allclose(new_state.velocities[0] - new_state.velocities[1], velocities[0] - velocities[1], atol=1e-15)
    assert np.all((new_state.positions >= 0.0) & (new_state.positions < new_system.cell.lengths))


def test_the_energy_bookkeeping_is_exact():
    system, state, provider = _argon()
    barostat = _barostat(pressure_bar=2000.0)
    before = _conserved(barostat, system, state)
    new_system, new_state = barostat.apply(system, state, provider)
    assert new_system.cell.volume != pytest.approx(system.cell.volume, rel=1e-9)  # the box moved
    assert _conserved(barostat, new_system, new_state) == pytest.approx(before, rel=1e-12, abs=1e-12)
    assert new_state.total_energy == pytest.approx(new_state.kinetic_energy(system.masses) + new_state.energy)


def test_bond_constraints_stay_satisfied():
    system, state, _provider = _argon()
    positions = state.positions.copy()
    for m in range(0, system.natoms, 2):
        positions[m + 1] = positions[m] + np.array([1.8, 0.0, 0.0])
    constraints = tuple(BondConstraint(m, m + 1, 1.8) for m in range(0, system.natoms, 2))
    system = replace(system, constraints=constraints)
    rattle = Rattle(constraints)
    velocities = rattle.apply_velocities(system.cell, system.masses, positions, state.velocities)
    provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=5.0)
    state = _with_forces(provider, system, state.with_updates(positions=positions, velocities=velocities))
    new_system, new_state = _barostat(pressure_bar=5000.0).apply(system, state, provider)
    assert rattle.max_length_error(new_system.cell, new_state.positions) < 1e-12
    projected = rattle.apply_velocities(new_system.cell, system.masses, new_state.positions, new_state.velocities)
    np.testing.assert_allclose(projected, new_state.velocities, atol=1e-12)


def test_a_restored_barostat_continues_exactly():
    system, state, provider = _argon()
    original = _barostat(pressure_bar=500.0)
    original.heat_eV = 0.125
    restored = _barostat(pressure_bar=500.0, seed=99)
    restored.load_restart_state(original.restart_state())
    a = original.apply(system, state, provider)
    b = restored.apply(system, state, provider)
    np.testing.assert_array_equal(a[1].positions, b[1].positions)
    np.testing.assert_array_equal(a[0].cell.lengths, b[0].cell.lengths)
    assert restored.heat_eV == original.heat_eV
    from gqteaMD.thermostats.bussi import BussiThermostat

    with pytest.raises(ValueError, match="c-rescale"):
        restored.load_restart_state(BussiThermostat(90.0, 100.0, 5.0, seed=1).restart_state())


def test_a_box_squeezed_below_twice_the_cutoff_names_the_barostat():
    system, state, provider = _argon(step=1)
    barostat = _barostat(pressure_bar=1.0e5, compressibility_per_bar=1.0e-3, tau_fs=10.0, timestep_fs=1.0, interval=1)
    with pytest.raises(ValueError, match="The barostat resized the box to"):
        barostat.apply(system, state, provider)


def test_the_barostat_needs_a_virial_and_a_periodic_cell():
    from gqteaMD.forces.base import ForceResult

    class NoVirial:
        def compute(self, system, state):
            return ForceResult(energy=0.0, forces=np.zeros_like(state.positions))

    system, state, provider = _argon()
    with pytest.raises(ValueError, match="The barostat needs a force provider that computes the virial"):
        _barostat().apply(system, state, NoVirial())
    slab = replace(system, cell=Cell(11.44, 11.44, 11.44, periodic=(True, True, False)))
    with pytest.raises(ValueError, match="periodic along x, y and z"):
        _barostat().apply(slab, state, provider)


def _run_npt(tmp_path, steps=10, barostat=None):
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.langevin import LangevinThermostat

    system, state, provider = _argon(step=0)
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=LangevinThermostat(90.0, 100.0, 5.0, seed=1), barostat=barostat)
    simulation.run(steps, trajectory_path=tmp_path / "traj.xyz", log_path=tmp_path / "md.log",
                   geometry_path=tmp_path / "GEOMETRY", restart_path=tmp_path / "RESTART", restart_interval=steps)
    return simulation


def _comments(path, natoms):
    lines = path.read_text().splitlines()
    return [lines[i] for i in range(1, len(lines), natoms + 2)]


def test_an_npt_run_logs_the_box_and_writes_it_everywhere(tmp_path):
    from gqteaMD.io.restart import read_barostat_state, read_restart

    simulation = _run_npt(tmp_path, barostat=_barostat(interval=2, pressure_bar=500.0))
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    volumes = [float(line.split()[header.index("volume_A3")]) for line in lines[1:]]
    assert len(set(volumes)) > 1
    a, b, c = simulation.system.cell.lengths
    assert volumes[-1] == pytest.approx(a * b * c, rel=1e-8)
    last = _comments(tmp_path / "traj.xyz", simulation.system.natoms)[-1]
    assert f'Lattice="{a:.8f} 0.0 0.0 0.0 {b:.8f} 0.0 0.0 0.0 {c:.8f}"' in last
    assert f"cell={a:.8f},{b:.8f},{c:.8f}" in (tmp_path / "GEOMETRY").read_text().splitlines()[1]
    assert str(read_barostat_state(tmp_path / "RESTART")["kind"]) == "c-rescale"
    np.testing.assert_allclose(read_restart(tmp_path / "RESTART")[0].cell.lengths, simulation.system.cell.lengths)


def test_without_a_barostat_frames_have_no_lattice_and_geometry_has_the_cell(tmp_path):
    from gqteaMD.io.restart import read_barostat_state

    simulation = _run_npt(tmp_path, steps=4)
    assert all("Lattice=" not in comment for comment in _comments(tmp_path / "traj.xyz", simulation.system.natoms))
    assert "cell=11.44000000,11.44000000,11.44000000" in (tmp_path / "GEOMETRY").read_text().splitlines()[1]
    assert read_barostat_state(tmp_path / "RESTART") is None
    assert (tmp_path / "md.log").read_text().splitlines()[0].split()[-1] == "conserved_eV"
    assert "volume_A3" not in (tmp_path / "md.log").read_text().splitlines()[0]


def test_the_logged_conserved_energy_includes_the_barostat(tmp_path):
    """conserved_eV = total_eV + thermostat term + P_0 V + barostat heat."""
    barostat = _barostat(interval=2, pressure_bar=500.0)
    simulation = _run_npt(tmp_path, barostat=barostat)
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    last = [float(v) for v in lines[-1].split()]
    expected = (last[header.index("total_eV")] + simulation.thermostat.conserved_energy_term()
                + barostat.conserved_energy_term(simulation.system))
    assert last[header.index("conserved_eV")] == pytest.approx(expected, abs=2e-8)


def _npt_toml(folder, steps, barostat='barostat = "c-rescale"', thermostat='thermostat = "langevin"',
              provider=None, resume=False):
    folder.mkdir(exist_ok=True)
    system, state, _provider = _argon(step=0)
    atoms = "\n".join(f"Ar {x:.10f} {y:.10f} {z:.10f}" for x, y, z in state.positions)
    (folder / "argon.xyz").write_text(f"{system.natoms}\nargon\n{atoms}\n")
    provider = provider or (
        '[force_provider]\ntype = "classical"\ncutoff_angstrom = 5.0\ntail_correction = true\n'
        "[force_provider.lennard_jones.Ar]\nepsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"
    )
    path = folder / "argon.toml"
    path.write_text(
        '[input]\nxyz = "argon.xyz"\n[cell]\na = 11.44\nb = 11.44\nc = 11.44\n'
        f"[dynamics]\ntimestep_fs = 5.0\nsteps = {steps}\ntemperature_K = 90.0\nseed = 4\n{thermostat}\n"
        f"{barostat}\npressure_bar = 300.0\nbarostat_tau_fs = 500.0\nbarostat_compressibility_per_bar = 2e-4\n"
        f"barostat_interval = 5\n{provider}\n"
        f"[restart]\ninterval = 20\nresume_from_RESTART = {'true' if resume else 'false'}\n",
        encoding="utf-8",
    )
    return path


def _log_rows(folder):
    lines = (folder / "argon_gqteaMD.log").read_text().splitlines()
    header = lines[0].split()
    cpu = header.index("CPU_s")
    return header, {int(l.split()[0]): [v for i, v in enumerate(l.split()) if i != cpu] for l in lines[1:]}


def test_a_toml_npt_run_changes_the_box(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_npt_toml(tmp_path, steps=20))
    header, rows = _log_rows(tmp_path)
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    volume = header.index("volume_A3") - 1  # the CPU column was removed before it
    assert len({row[volume] for row in rows.values()}) > 1


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"thermostat": ""}, r"needs a thermostat \(NPT\)"),
        ({"barostat": 'barostat = "berendsen"'}, r"Unknown barostat: berendsen \(use none or c-rescale\)"),
        ({"provider": '[force_provider]\ntype = "harmonic"\n'}, "needs a force provider that computes the virial"),
        ({"provider": '[force_provider]\ntype = "classical"\n[force_provider.lennard_jones.Ar]\n'
                      "epsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"}, "needs a nonbonded cutoff"),
    ],
)
def test_the_barostat_requirements_are_clear(tmp_path, changes, message):
    from gqteaMD.cli import run_config_command

    with pytest.raises(ValueError, match=message):
        run_config_command(_npt_toml(tmp_path, steps=5, **changes))


def test_a_resumed_npt_run_continues_bit_for_bit(tmp_path):
    from gqteaMD.cli import run_config_command
    from gqteaMD.io.restart import read_restart

    run_config_command(_npt_toml(tmp_path / "straight", steps=40))
    run_config_command(_npt_toml(tmp_path / "split", steps=20))
    run_config_command(_npt_toml(tmp_path / "split", steps=20, resume=True))
    straight_system, straight = read_restart(tmp_path / "straight" / "RESTART")
    split_system, split = read_restart(tmp_path / "split" / "RESTART")
    from gqteaMD.io.restart import read_barostat_state

    assert not np.allclose(straight_system.cell.lengths, 11.44)  # the barostat moved the box
    assert str(read_barostat_state(tmp_path / "split" / "RESTART")["kind"]) == "c-rescale"
    assert straight.step == split.step == 40
    np.testing.assert_array_equal(split_system.cell.lengths, straight_system.cell.lengths)
    np.testing.assert_array_equal(split.positions, straight.positions)
    np.testing.assert_array_equal(split.velocities, straight.velocities)
    _header, straight_rows = _log_rows(tmp_path / "straight")
    _header, split_rows = _log_rows(tmp_path / "split")
    for step in range(20, 41):
        assert split_rows[step] == straight_rows[step]


def test_geometry_resume_takes_the_cell_from_geometry(tmp_path):
    from gqteaMD.cli import _read_output_restart
    from gqteaMD.io.restart import write_restart

    (tmp_path / "GEOMETRY").write_text(
        "1\nstep=7 time_fs=1.25000000 cell=12.00000000,13.00000000,14.00000000 units=angstrom,angstrom/fs,eV/angstrom\n"
        "Ar 1 2 3 0.1 0.2 0.3 -1 -2 -3\n",
        encoding="utf-8",
    )
    write_restart(tmp_path / "RESTART", System(["Ar"], np.array([39.948]), Cell(12.0, 13.0, 14.0)),
                  State(np.ones((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), energy=0.5, step=7, time_fs=1.25))
    system, state = _read_output_restart({"cell": {"a": 10.0, "b": 10.0, "c": 10.0}}, tmp_path, tmp_path / "RESTART")
    np.testing.assert_allclose(system.cell.lengths, [12.0, 13.0, 14.0])
    assert state.step == 7


def test_resuming_an_nvt_restart_with_a_barostat_starts_it_fresh_with_a_note(tmp_path, capsys):
    from gqteaMD.cli import run_config_command

    run_config_command(_npt_toml(tmp_path, steps=20, barostat=""))  # NVT: no barostat state saved
    capsys.readouterr()
    run_config_command(_npt_toml(tmp_path, steps=5, resume=True))
    err = capsys.readouterr().err
    assert "no barostat state" in err and "the barostat starts fresh" in err


def _ideal_gas_volumes(n=4, temperature=300.0, mean_volume=2000.0, steps=30000, equilibration=2000):
    """Non-interacting argon (epsilon = 0) under Langevin + C-rescale: the sampled volumes."""
    from gqteaMD.core.units import BOLTZMANN_EV_PER_K
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.langevin import LangevinThermostat

    kt = BOLTZMANN_EV_PER_K * temperature
    pressure_bar = (n + 1) * kt / mean_volume * EV_PER_ANGSTROM3_TO_BAR
    box = mean_volume ** (1.0 / 3.0)
    rng = np.random.default_rng(6)
    positions = rng.uniform(0.0, box, (n, 3))
    system = System(["Ar"] * n, np.full(n, 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * n, [], {"Ar": LennardJonesType(0.0, 3.4)}, cutoff_angstrom=1.0)
    state = State(positions, initial_velocities(system, positions, temperature, seed=7), np.zeros_like(positions))
    barostat = _barostat(pressure_bar=pressure_bar, temperature_K=temperature, tau_fs=500.0,
                         compressibility_per_bar=1.0 / pressure_bar, timestep_fs=5.0, interval=1, seed=8)
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=LangevinThermostat(temperature, 50.0, 5.0, seed=9), barostat=barostat)
    volumes = []
    for _ in range(steps):
        simulation.run(1)
        if simulation.state.step > equilibration:
            volumes.append(simulation.system.cell.volume)
    return np.array(volumes), (n + 1) * kt / (pressure_bar / EV_PER_ANGSTROM3_TO_BAR), n


def test_an_ideal_gas_samples_the_exact_npt_volume_distribution():
    """P(V) ~ V^N exp(-P_0 V / kT): <V> = (N + 1) kT / P_0.

    N = 4 makes the 1/(N + 1) = 20% effect of the barostat's kT/V term large against the scatter of the
    run (over 6 seeds <V>/exact is 0.94-1.08); without the term <V> would be N/(N + 1) = 80% of the
    exact value (measured 0.74-0.87), so the 10% tolerance detects it. Var(V) = (N + 1) (kT / P_0)^2 is
    not asserted: over 6 seeds it scatters from 0.87 to 1.30 of the exact value, and without the kT/V
    term it is 0.69-1.06, so a tolerance covering the scatter could not tell the two apart.
    """
    volumes, mean_expected, _n = _ideal_gas_volumes()
    assert np.mean(volumes) == pytest.approx(mean_expected, rel=0.10)


def test_an_npt_lennard_jones_liquid_holds_its_pressure_and_conserves_its_energy(tmp_path):
    """108 argon atoms, melted at 300 K, then NPT at 90 K and 1 bar: <P> = P_0 within the statistical
    error, a liquid density, and conserved_eV varies only by the integration error while total_eV moves."""
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.bussi import BussiThermostat
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator

    system, state, _provider = _argon(n_side=3, step=0, cutoff=7.5)
    provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=7.5,
                                      tail_correction=True)
    barostat = _barostat(pressure_bar=1.0, tau_fs=1000.0, compressibility_per_bar=2.0e-4, interval=10, seed=11)
    melt = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                      thermostat=BussiThermostat(300.0, 100.0, 5.0, seed=13))
    melt.run(2000)  # melt the fcc start at fixed volume
    simulation = Simulation(melt.system, melt.state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=BussiThermostat(90.0, 100.0, 5.0, seed=12), barostat=barostat)
    simulation.run(12000, log_path=tmp_path / "md.log", log_interval=10)
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])[200:]  # after 10 ps
    pressure = rows[:, header.index("pressure_bar")]
    density = rows[:, header.index("density_g_cm3")]
    assert abs(np.mean(pressure) - 1.0) < 120.0
    assert 1.25 < np.mean(density) < 1.50
    conserved = rows[:, header.index("conserved_eV")]
    total = rows[:, header.index("total_eV")]
    assert np.ptp(conserved) < 0.1 * np.ptp(total)


def test_thermostat_and_barostat_noise_do_not_repeat_the_initial_velocities():
    from gqteaMD.cli import _build_barostat, _build_thermostat

    dynamics = {"thermostat": "langevin", "temperature_K": 90.0, "timestep_fs": 5.0, "seed": 5,
                "barostat": "c-rescale"}
    velocities_stream = np.random.default_rng(5).standard_normal(8)
    thermostat = _build_thermostat(dynamics)
    assert not np.allclose(thermostat._rng.standard_normal(8), velocities_stream)
    _system, _state, provider = _argon()
    barostat = _build_barostat(dynamics, _build_thermostat(dynamics), provider)
    assert not np.allclose(barostat._rng.standard_normal(8), velocities_stream)


def test_a_langevin_nvt_run_does_not_jump_in_temperature_at_its_first_step(tmp_path):
    """The first noise kick must not repeat the initial velocities (it heated 87 K to 104-136 K)."""
    from gqteaMD.cli import run_config_command

    run_config_command(_npt_toml(tmp_path, steps=1, barostat=""))
    lines = (tmp_path / "argon_gqteaMD.log").read_text().splitlines()
    column = lines[0].split().index("temperature_K")
    temperatures = [float(line.split()[column]) for line in lines[1:3]]
    assert temperatures[1] == pytest.approx(temperatures[0], rel=0.15)
