"""The classical force field: angles, charges, exclusions and 1-4 scaling, type tables."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import Rattle
from gqteaMD.core.state import State, System
from gqteaMD.core.units import AMU_PER_ANGSTROM3_TO_G_PER_CM3, KCAL_PER_MOL_TO_EV
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicAngle, HarmonicBond, LennardJonesType

WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])


def _state(positions):
    positions = np.asarray(positions, dtype=float)
    return State(positions, np.zeros_like(positions), np.zeros_like(positions))


def _numeric_forces(provider, system, state, h=1.0e-6):
    forces = np.zeros_like(state.positions)
    for a in range(system.natoms):
        for axis in range(3):
            plus, minus = state.positions.copy(), state.positions.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            e_plus = provider.compute(system, state.with_updates(positions=plus)).energy
            e_minus = provider.compute(system, state.with_updates(positions=minus)).energy
            forces[a, axis] = -(e_plus - e_minus) / (2 * h)
    return forces


def _two_waters(shift=(3.1, 0.4, 0.3), cell=20.0, origin=(19.6, 5.0, 5.0)):
    """Two flexible waters, the first straddling the x face of the box, slightly distorted."""
    first = WATER * np.array([1.03, 0.98, 1.0]) + np.array(origin)
    second = WATER @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + np.array(origin) + np.array(shift)
    positions = np.vstack([first, second]) % cell
    symbols = ["O", "H", "H", "O", "H", "H"]
    system = System(symbols, np.array([15.999, 1.008, 1.008] * 2), Cell(cell, cell, cell))
    return system, _state(positions)


def _water_bonds_and_angles():
    bonds = [HarmonicBond(o, o + h, 48.0, 0.9572) for o in (0, 3) for h in (1, 2)]
    angles = [HarmonicAngle(o + 1, o, o + 2, 4.3, np.radians(104.52)) for o in (0, 3)]
    return bonds, angles


def test_angle_forces_match_finite_differences_across_the_box_face():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    result = provider.compute(system, state)
    assert result.metadata["angle_energy"] > 0.0
    assert result.metadata["bond_count"] == 4 and result.metadata["angle_count"] == 2
    np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-7)


def test_topology_is_built_on_the_first_force_call():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.topology is None
    provider.compute(system, state)
    assert provider.topology.bonds == ((0, 1), (0, 2), (3, 4), (3, 5))
    assert provider.topology.angles == ((1, 0, 2), (4, 3, 5))


def test_molecule_bonds_with_explicit_bonds_need_no_force_call():
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.molecule_bonds() == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_angle_parameters_are_checked():
    with pytest.raises(ValueError, match="Classical angle force constants must be non-negative"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 2, -1.0, 1.0)])
    with pytest.raises(ValueError, match="Classical angle atoms must be distinct"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 0, 1.0, 1.0)])
    with pytest.raises(ValueError, match=r"Classical angle theta0 must be within \(0, 180\] degrees"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 2, 1.0, 4.0)])


def test_angle_atom_index_out_of_range_is_raised_on_the_first_force_call():
    system, state = _two_waters()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, angles=[HarmonicAngle(1, 0, 6, 1.0, 1.0)])
    with pytest.raises(ValueError, match="Classical atom index out of range: 6"):
        provider.compute(system, state)


from gqteaMD.forces.pair_kernels import coulomb_dsf, coulomb_plain, lennard_jones_12_6

TIP3P_CHARGES = [-0.834, 0.417, 0.417] * 2
TIP3P_LJ = {"OW": LennardJonesType(0.0066, 3.1507)}


def _chain_provider(**options):
    """A 5-atom chain 0-1-2-3-4 with LJ on every atom and charges."""
    types = ["A", "B", "A", "B", "A"]
    bonds = [HarmonicBond(k, k + 1, 10.0, 1.5) for k in range(4)]
    lj = {"A": LennardJonesType(0.01, 2.0), "B": LennardJonesType(0.02, 3.0)}
    return ClassicalForceProvider(types, bonds, lj, charges=[0.3, -0.2, 0.1, -0.4, 0.2], **options)


def _chain_state():
    return _state([[1.0 + 1.5 * k, 2.0 + 0.4 * (k % 2), 3.0 + 0.1 * k] for k in range(5)])


def test_force_field_mode_excludes_12_13_and_scales_14():
    """Only (0,3), (1,4) [1-4, scaled] and (0,4) [full] interact; LB mixing."""
    system = System(["X"] * 5, np.ones(5), Cell(30.0, 30.0, 30.0))
    state = _chain_state()
    provider = _chain_provider(nonbonded_exclusions="exclude_12_13", lj_14_scale=0.5, electrostatic_14_scale=0.25)
    result = provider.compute(system, state)
    eps = {"A": 0.01, "B": 0.02}
    sig = {"A": 2.0, "B": 3.0}
    types, q = ["A", "B", "A", "B", "A"], [0.3, -0.2, 0.1, -0.4, 0.2]
    lj_expected = coulomb_expected = 0.0
    for (a, b), (lj_scale, q_scale) in {(0, 3): (0.5, 0.25), (1, 4): (0.5, 0.25), (0, 4): (1.0, 1.0)}.items():
        d = (state.positions[a] - state.positions[b])[None, :]
        e_lj, _ = lennard_jones_12_6(d, np.array([np.sqrt(eps[types[a]] * eps[types[b]])]),
                                     np.array([0.5 * (sig[types[a]] + sig[types[b]])]))
        e_q, _ = coulomb_plain(d, np.array([q[a] * q[b]]))
        lj_expected += lj_scale * float(e_lj[0])
        coulomb_expected += q_scale * float(e_q[0])
    assert result.metadata["lennard_jones_energy"] == pytest.approx(lj_expected, rel=1e-12)
    assert result.metadata["electrostatic_energy"] == pytest.approx(coulomb_expected, rel=1e-12)
    assert result.metadata["nonbonded_exclusions"] == "exclude_12_13"


def test_geometric_combining_rule():
    system = System(["X"] * 5, np.ones(5), Cell(30.0, 30.0, 30.0))
    state = _chain_state()
    lb = _chain_provider(nonbonded_exclusions="none", lj_14_scale=1.0, electrostatic_14_scale=1.0)
    geo = _chain_provider(nonbonded_exclusions="none", lj_14_scale=1.0, electrostatic_14_scale=1.0,
                          combining_rule="geometric")
    types = ["A", "B", "A", "B", "A"]
    expected = 0.0  # only mixed A-B pairs differ between the two rules
    for a in range(5):
        for b in range(a + 1, 5):
            if types[a] == types[b]:
                continue
            d = (state.positions[a] - state.positions[b])[None, :]
            e_lb, _ = lennard_jones_12_6(d, np.array([np.sqrt(0.01 * 0.02)]), np.array([2.5]))
            e_geo, _ = lennard_jones_12_6(d, np.array([np.sqrt(0.01 * 0.02)]), np.array([np.sqrt(6.0)]))
            expected += float(e_geo[0] - e_lb[0])
    difference = geo.compute(system, state).metadata["lennard_jones_energy"] - lb.compute(system, state).metadata["lennard_jones_energy"]
    assert difference == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("coulomb", ["plain", "dsf"])
def test_water_dimer_forces_match_finite_differences(coulomb):
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, TIP3P_LJ, angles=angles, charges=TIP3P_CHARGES,
                                      coulomb=coulomb, cutoff_angstrom=9.0, nonbonded_exclusions="exclude_12_13")
    result = provider.compute(system, state)
    assert result.metadata["electrostatic_energy"] != 0.0
    np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-6)


def test_dsf_matches_the_kernel_for_the_intermolecular_pairs():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles, charges=TIP3P_CHARGES,
                                      coulomb="dsf", dsf_alpha_per_angstrom=0.2, cutoff_angstrom=9.0,
                                      nonbonded_exclusions="exclude_12_13")
    expected = 0.0
    for a in range(3):
        for b in range(3, 6):
            d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])[None, :]
            e, _ = coulomb_dsf(d, np.array([TIP3P_CHARGES[a] * TIP3P_CHARGES[b]]), 0.2, 9.0)
            expected += float(e[0])
    assert provider.compute(system, state).metadata["electrostatic_energy"] == pytest.approx(expected, rel=1e-12)


def _water_box(n_side=4, spacing=3.1, seed=3):
    """n_side^3 randomly oriented waters on a grid (periodic)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for a in range(n_side):
        for b in range(n_side):
            for c in range(n_side):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append((np.array([a, b, c]) + 0.5) * spacing + (WATER - WATER.mean(axis=0)) @ q.T)
    box = n_side * spacing
    positions = np.concatenate(blocks) % box
    n = n_side**3
    system = System(["O", "H", "H"] * n, np.array([15.999, 1.008, 1.008] * n), Cell(box, box, box))
    bonds = [HarmonicBond(3 * m, 3 * m + h, 48.0, 0.9572) for m in range(n) for h in (1, 2)]
    angles = [HarmonicAngle(3 * m + 1, 3 * m, 3 * m + 2, 4.3, np.radians(104.52)) for m in range(n)]
    return system, _state(positions), bonds, angles, n


def test_force_field_virial_matches_the_box_strain_derivative():
    from virial_checks import strain_virial_diagonal

    system, state, bonds, angles, n = _water_box()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, angles=angles,
                                      charges=[-0.834, 0.417, 0.417] * n, coulomb="dsf", cutoff_angstrom=6.0,
                                      nonbonded_exclusions="exclude_12_13")
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(virial, virial.T, atol=1e-10)


def test_nonbonded_options_are_checked():
    with pytest.raises(ValueError, match='Classical coulomb = "dsf" requires cutoff_angstrom'):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="dsf")
    with pytest.raises(ValueError, match="Classical coulomb must be one of"):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="ewald")
    with pytest.raises(ValueError, match="Classical combining_rule must be one of"):
        ClassicalForceProvider(["A"], [], {}, combining_rule="waldman")
    with pytest.raises(ValueError, match="nonbonded_exclusions must be one of"):
        ClassicalForceProvider(["A"], [], {}, nonbonded_exclusions="all")
    with pytest.raises(ValueError, match="Classical lj_14_scale must be non-negative"):
        ClassicalForceProvider(["A"], [], {}, nonbonded_exclusions="none", lj_14_scale=-1.0)
    with pytest.raises(ValueError, match="Classical charges length must match the number of atoms"):
        ClassicalForceProvider(["A", "A"], [], {}, charges=[0.1])
    with pytest.raises(ValueError, match="Classical dsf_alpha_per_angstrom must be non-negative"):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="dsf", cutoff_angstrom=5.0, dsf_alpha_per_angstrom=-0.1)


from gqteaMD.forces.classical import ClassicalTypeTables  # noqa: E402

TABLES = ClassicalTypeTables(
    bond_types={("HW", "OW"): (48.0, 0.9572)},
    angle_types={("HW", "OW", "HW"): (4.3, np.radians(104.52))},
)


def test_type_tables_give_the_same_forces_as_explicit_terms():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    types = ["OW", "HW", "HW"] * 2
    explicit = ClassicalForceProvider(types, bonds, TIP3P_LJ, angles=angles, charges=TIP3P_CHARGES,
                                      nonbonded_exclusions="exclude_12_13").compute(system, state)
    detected_provider = ClassicalForceProvider(types, [], TIP3P_LJ, detect_bonds=True, type_tables=TABLES,
                                               charges=TIP3P_CHARGES, nonbonded_exclusions="exclude_12_13")
    detected = detected_provider.compute(system, state)
    assert detected.energy == pytest.approx(explicit.energy, rel=1e-12)
    np.testing.assert_allclose(detected.forces, explicit.forces, rtol=1e-12, atol=1e-12)
    assert sorted(detected_provider.molecule_bonds()) == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_bond_pairs_take_the_reverse_key():
    system, state = _two_waters()
    tables = ClassicalTypeTables(bond_types={("OW", "HW"): (48.0, 0.9572)})
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, bond_pairs=[(1, 0), (0, 2), (3, 4), (5, 3)],
                                      type_tables=tables)
    assert provider.compute(system, state).metadata["bond_count"] == 4


def test_missing_type_entries_name_the_key_and_the_atoms():
    system, state = _two_waters()
    no_angle = ClassicalTypeTables(bond_types=TABLES.bond_types, angle_types={})
    with pytest.raises(ValueError, match=r"Classical angle_types has no entry for HW-OW-HW \(needed by atoms 1-0-2\)"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, detect_bonds=True, type_tables=no_angle).compute(system, state)
    with pytest.raises(ValueError, match=r"Classical bond_types has no entry for OW-HW \(needed by atoms 0-1\)"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, detect_bonds=True,
                               type_tables=ClassicalTypeTables()).compute(system, state)


def test_molecule_bonds_wait_for_detection():
    provider = ClassicalForceProvider(["OW", "HW", "HW"], [], {}, detect_bonds=True, type_tables=TABLES)
    with pytest.raises(ValueError, match="The classical topology is built on the first force call"):
        provider.molecule_bonds()


def test_topology_options_are_checked():
    bonds, angles = _water_bonds_and_angles()
    with pytest.raises(ValueError, match="Classical detect_bonds cannot be combined with a bonds list"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, detect_bonds=True)
    with pytest.raises(ValueError, match="Classical angles and angle_types cannot be combined"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles, type_tables=TABLES)
    with pytest.raises(ValueError, match="Classical bond 0-1 is listed twice"):
        system, state = _two_waters()
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, bond_pairs=[(1, 0)],
                               type_tables=TABLES).compute(system, state)
    with pytest.raises(ValueError, match="Classical bond_types force constants must be non-negative"):
        ClassicalForceProvider(["OW"], [], {}, type_tables=ClassicalTypeTables(bond_types={("OW", "HW"): (-1.0, 1.0)}))


# Measured max-min drift of the total energy in the test below: 1.1e-3 eV (2000 steps); the limit is about 5x that.
DRIFT_LIMIT_EV = 6e-3


def test_a_flexible_water_cluster_conserves_energy():
    """Eight flexible TIP3P waters, no cutoff, plain Coulomb, 0.25 fs: NVE total energy stays flat."""
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.forces.classical_params import build_classical_provider
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator

    rng = np.random.default_rng(11)
    blocks = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append(10.0 + 3.1 * np.array([a, b, c]) + (WATER - WATER.mean(axis=0)) @ q.T)
    positions = np.concatenate(blocks)
    symbols = ["O", "H", "H"] * 8
    system = System(symbols, np.array([15.999, 1.008, 1.008] * 8), Cell(40.0, 40.0, 40.0))
    config = {
        "type": "classical", "energy_unit": "kcal/mol", "atom_types": {"repeat": ["OW", "HW", "HW"]},
        "detect_bonds": True, "type_charges": {"OW": -0.834, "HW": 0.417},
        "lennard_jones": {"OW": {"epsilon": 0.1521, "sigma_angstrom": 3.1507}},
        "bond_types": {"OW-HW": {"k": 1106.0, "r0": 0.9572}},
        "angle_types": {"HW-OW-HW": {"k": 200.0, "theta0": 104.52}},
    }
    provider = build_classical_provider(config, symbols)
    velocities = initial_velocities(system, positions, 300.0, seed=4)
    state = State(positions, velocities, np.zeros_like(positions))
    integrator = VelocityVerletIntegrator(0.25)
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    totals = []
    for _step in range(2000):
        state = integrator.step(system, state, provider)
        totals.append(state.energy + state.kinetic_energy(system.masses))
    drift = max(totals) - min(totals)
    assert drift < DRIFT_LIMIT_EV


def _reference_detect_bonds(system, state, bond_detection_scale=1.2, label="UFF"):
    """The original O(N^2) loop, kept as the reference for the vectorized detect_bonds."""
    from itertools import combinations

    from gqteaMD.forces.uff_parameters import COVALENT_RADII

    bonds = []
    for atom_i, atom_j in combinations(range(system.natoms), 2):
        symbol_i, symbol_j = system.symbols[atom_i], system.symbols[atom_j]
        if symbol_i not in COVALENT_RADII or symbol_j not in COVALENT_RADII:
            raise ValueError(f"{label} bond detection has no covalent radius for {symbol_i}-{symbol_j}")
        displacement = system.cell.minimum_image_displacement(state.positions[atom_i] - state.positions[atom_j])
        distance = float(np.linalg.norm(displacement))
        if 0.1 < distance <= bond_detection_scale * (COVALENT_RADII[symbol_i] + COVALENT_RADII[symbol_j]):
            bonds.append((atom_i, atom_j))
    return bonds


def _random_water_box(per_side=5, spacing=3.1, seed=3):
    """per_side^3 waters on a jittered grid with random orientations; molecules cross the box faces."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    length = per_side * spacing
    positions, symbols = [], []
    for ix in range(per_side):
        for iy in range(per_side):
            for iz in range(per_side):
                origin = (np.array([ix, iy, iz]) + 0.02) * spacing + rng.normal(0.0, 0.15, 3)
                molecule = Rotation.random(random_state=int(rng.integers(1 << 30))).apply(WATER - WATER[0]) + origin
                positions.append(molecule % length)
                symbols += ["O", "H", "H"]
    masses = np.array([15.999, 1.008, 1.008] * per_side**3)
    return System(symbols, masses, Cell(length, length, length)), _state(np.vstack(positions))


def test_detect_bonds_matches_the_reference_loop_on_a_periodic_water_box():
    from gqteaMD.forces.topology import detect_bonds

    system, state = _random_water_box()
    assert system.natoms >= 300
    # some molecule must be split by a box face, otherwise the test would not exercise the minimum image
    split = [
        (o, h) for o in range(0, system.natoms, 3) for h in (o + 1, o + 2)
        if np.linalg.norm(state.positions[o] - state.positions[h]) > 2.0
    ]
    assert split
    expected = _reference_detect_bonds(system, state)
    assert len(expected) >= 2 * system.natoms // 3
    assert detect_bonds(system, state) == expected
    assert detect_bonds(system, state, 1.05, label="Classical") == _reference_detect_bonds(system, state, 1.05)


def test_detect_bonds_refuses_an_element_without_a_radius_before_any_distance_work():
    from gqteaMD.forces.topology import detect_bonds

    cell = Cell(20.0, 20.0, 20.0)
    state = _state(np.array([[1.0, 1, 1], [2.0, 1, 1], [3.0, 1, 1]]))
    system = System(["O", "Na", "Cl"], np.array([16.0, 23.0, 35.5]), cell)
    with pytest.raises(ValueError, match="Classical bond detection has no covalent radius for O-Na"):
        detect_bonds(system, state, label="Classical")
    system = System(["Na", "O", "H"], np.array([23.0, 16.0, 1.0]), cell)
    with pytest.raises(ValueError, match="UFF bond detection has no covalent radius for Na-O"):
        detect_bonds(system, state)
    system = System(["Na", "O"], np.array([23.0, 16.0]), cell)
    nan_state = _state(np.array([[np.nan, 0, 0], [1.0, 0, 0]]))
    with pytest.raises(ValueError, match="has no covalent radius for Na-O"):
        detect_bonds(system, nan_state)


def _ring_provider(size, policy="exclude_12_13"):
    """A regular `size`-ring of atoms with explicit bonds, LJ and charges on every atom."""
    angle = 2.0 * np.pi * np.arange(size) / size
    positions = 10.0 + 1.6 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(size)])
    bonds = [HarmonicBond(k, (k + 1) % size, 10.0, 1.6 * 2.0 * np.sin(np.pi / size)) for k in range(size)]
    provider = ClassicalForceProvider(["A"] * size, bonds, {"A": LennardJonesType(0.01, 2.0)},
                                      charges=[0.1, -0.1] * (size // 2) + [0.0] * (size % 2),
                                      nonbonded_exclusions=policy, lj_14_scale=0.5, electrostatic_14_scale=0.25)
    system = System(["X"] * size, np.ones(size), Cell(30.0, 30.0, 30.0))
    state = _state(positions)
    provider.compute(system, state)
    return provider, provider._nonbonded_pairs(system, state, provider.topology)


def test_a_four_ring_and_a_five_ring_exclude_every_pair():
    for size in (4, 5):
        provider, pairs = _ring_provider(size)
        assert pairs.i.size == 0, f"{size}-ring left pairs {list(zip(pairs.i, pairs.j))}"
        # every pair is excluded: none of them is left as a scaled 1-4 pair
        keys = provider.topology.excluded_keys
        assert len(keys) == size * (size - 1) // 2


def test_a_six_ring_keeps_exactly_the_three_para_pairs_as_scaled_1_4():
    provider, pairs = _ring_provider(6)
    assert sorted(zip(pairs.i.tolist(), pairs.j.tolist())) == [(0, 3), (1, 4), (2, 5)]
    np.testing.assert_allclose(pairs.lj_scale, 0.5)
    np.testing.assert_allclose(pairs.coulomb_scale, 0.25)
    assert len(provider.topology.excluded_keys) == 12  # 6 bonds + 6 meta (1-3) pairs


def test_exclude_12_alone_leaves_the_1_3_pairs_at_full_scale():
    chain = ClassicalForceProvider(["A"] * 4, [HarmonicBond(k, k + 1, 10.0, 1.5) for k in range(3)],
                                   {"A": LennardJonesType(0.01, 2.0)}, charges=[0.1, -0.1, 0.1, -0.1],
                                   nonbonded_exclusions="exclude_12", lj_14_scale=0.5, electrostatic_14_scale=0.25)
    system = System(["X"] * 4, np.ones(4), Cell(30.0, 30.0, 30.0))
    state = _state([[1.0 + 1.5 * k, 2.0 + 0.4 * (k % 2), 3.0 + 0.1 * k] for k in range(4)])
    chain.compute(system, state)
    pairs = chain._nonbonded_pairs(system, state, chain.topology)
    scales = {(int(a), int(b)): (float(lj), float(q))
              for a, b, lj, q in zip(pairs.i, pairs.j, pairs.lj_scale, pairs.coulomb_scale)}
    assert scales == {(0, 2): (1.0, 1.0), (1, 3): (1.0, 1.0), (0, 3): (0.5, 0.25)}


def test_geometric_combining_rule_tail_correction_uses_the_geometric_sigma():
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    types = ["A", "B"] * 6
    lj = {"A": LennardJonesType(0.01, 2.0), "B": LennardJonesType(0.02, 3.0)}
    system = System(["X"] * 12, np.ones(12), Cell(20.0, 20.0, 20.0))
    rng = np.random.default_rng(1)
    state = _state((np.array([[a, b, c] for a in range(3) for b in range(2) for c in range(2)]) * 5.0 + 2.5
                    + rng.uniform(-0.3, 0.3, (12, 3))))
    plain = ClassicalForceProvider(types, [], lj, cutoff_angstrom=9.0, combining_rule="geometric")
    tailed = ClassicalForceProvider(types, [], lj, cutoff_angstrom=9.0, combining_rule="geometric", tail_correction=True)
    eps = np.sqrt(np.outer([0.01, 0.02], [0.01, 0.02]))
    sigma = np.sqrt(np.outer([2.0, 3.0], [2.0, 3.0]))
    energy, pressure = lj_tail_correction(np.array([6.0, 6.0]), eps, sigma, 9.0, system.cell.volume)
    result, base = tailed.compute(system, state), plain.compute(system, state)
    assert result.metadata["tail_energy"] == pytest.approx(energy, rel=1e-12)
    assert result.energy - base.energy == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(result.virial - base.virial, pressure * system.cell.volume * np.eye(3), rtol=1e-12, atol=1e-15)
    lb = ClassicalForceProvider(types, [], lj, cutoff_angstrom=9.0, tail_correction=True).compute(system, state)
    assert lb.metadata["tail_energy"] != pytest.approx(energy, rel=1e-6)


def test_forces_with_nonzero_1_4_scales_match_finite_differences():
    system = System(["X"] * 5, np.ones(5), Cell(30.0, 30.0, 30.0))
    state = _chain_state()
    for coulomb in ("plain", "dsf"):
        options = {"cutoff_angstrom": 12.0} if coulomb == "dsf" else {}
        provider = _chain_provider(nonbonded_exclusions="exclude_12_13", lj_14_scale=0.5,
                                   electrostatic_14_scale=0.25, coulomb=coulomb, **options)
        result = provider.compute(system, state)
        assert result.metadata["lennard_jones_energy"] != 0.0 and result.metadata["electrostatic_energy"] != 0.0
        np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-8)


# Total-energy drift of the periodic NVE test below over 400 steps, measured with the LJ energy shifted to
# zero at the cutoff (the forces are the plain-cutoff forces): max-min 9.6e-4 eV, slope -6.3e-4 eV/ps (400 steps after 600 Bussi steps);
# the limits are about 5x those. The unshifted production energy drifts about 0.03 eV/ps because every pair
# crossing the 6 A cutoff jumps by u_LJ(r_c); that jump noise is physics of the plain LJ cutoff, not an
# integration error, and the shift removes it so that this test checks force/energy consistency.
PERIODIC_NVE_RANGE_LIMIT_EV = 5e-3
PERIODIC_NVE_SLOPE_LIMIT_EV_PER_PS = 3e-3


def test_a_periodic_tip3p_box_conserves_energy_on_the_production_path(monkeypatch):
    """64 flexible TIP3P waters, DSF, neighbor list, tail correction, RATTLE O-H bonds, 0.5 fs, NVE."""
    import gqteaMD.forces.classical as classical_module
    from gqteaMD.core.constraints import detect_h_bond_constraints
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.forces.classical_params import build_classical_provider
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.thermostats.bussi import BussiThermostat

    n_side, spacing = 4, 3.1
    rng = np.random.default_rng(5)
    blocks = []
    for a in range(n_side):
        for b in range(n_side):
            for c in range(n_side):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append((np.array([a, b, c]) + 0.5) * spacing + (WATER - WATER.mean(axis=0)) @ q.T)
    box = n_side * spacing
    positions = np.concatenate(blocks) % box
    n = n_side**3
    symbols = ["O", "H", "H"] * n
    cell = Cell(box, box, box)
    constraints = tuple(detect_h_bond_constraints(symbols, cell, positions))
    system = System(symbols, np.array([15.999, 1.008, 1.008] * n), cell, constraints)
    config = {
        "type": "classical", "energy_unit": "kcal/mol", "atom_types": {"repeat": ["OW", "HW", "HW"]},
        "detect_bonds": True, "type_charges": {"OW": -0.834, "HW": 0.417},
        "cutoff_angstrom": 6.0, "coulomb": "dsf", "dsf_alpha_per_angstrom": 0.2, "tail_correction": True,
        "lennard_jones": {"OW": {"epsilon": 0.1521, "sigma_angstrom": 3.1507}},
        "bond_types": {"OW-HW": {"k": 1106.0, "r0": 0.9572}},
        "angle_types": {"HW-OW-HW": {"k": 200.0, "theta0": 104.52}},
    }
    provider = build_classical_provider(config, symbols)
    assert provider._neighbor_list is not None and provider.tail_correction and cell.lengths.min() / 2 >= 6.0
    plain_frame = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    plain_forces = provider.compute(system, plain_frame).forces

    plain_lj = classical_module.lennard_jones_12_6

    def shifted_lj(d, epsilon, sigma):
        """The plain kernel with its energy shifted to zero at the cutoff; the force is untouched."""
        energy, force = plain_lj(d, epsilon, sigma)
        ratio6 = (sigma / 6.0) ** 6
        return energy - 4.0 * epsilon * (ratio6 * ratio6 - ratio6), force

    monkeypatch.setattr(classical_module, "lennard_jones_12_6", shifted_lj)
    np.testing.assert_array_equal(provider.compute(system, plain_frame).forces, plain_forces)

    dt = 0.5
    start_positions, start_velocities = Rattle(constraints).satisfy(
        cell, system.masses, positions, initial_velocities(system, positions, 50.0, seed=4))
    state = State(start_positions, start_velocities, np.zeros_like(positions))
    integrator = VelocityVerletIntegrator(dt)
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    # pre-relax: a short thermostatted run, so the NVE run does not start from the lattice
    thermostat = BussiThermostat(300.0, 50.0, dt, seed=2)
    for _step in range(600):
        state = integrator.step(system, state, provider)
        state = thermostat.apply(system, state)
    totals = []
    for _step in range(400):
        state = integrator.step(system, state, provider)
        totals.append(state.energy + state.kinetic_energy(system.masses))
    totals = np.array(totals)
    times_ps = dt * 1e-3 * np.arange(1, len(totals) + 1)
    slope = float(np.polyfit(times_ps, totals, 1)[0])
    assert totals.max() - totals.min() < PERIODIC_NVE_RANGE_LIMIT_EV
    assert abs(slope) < PERIODIC_NVE_SLOPE_LIMIT_EV_PER_PS


def test_shifted_lj_moves_only_the_energy():
    from gqteaMD.forces.pair_kernels import lennard_jones_12_6

    system, state, bonds, angles, n = _water_box()
    common = dict(angles=angles, charges=[-0.834, 0.417, 0.417] * n, coulomb="dsf", cutoff_angstrom=6.0,
                  nonbonded_exclusions="exclude_12_13")
    plain = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, **common)
    shifted = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, lj_cutoff_mode="shift", **common)
    a, b = plain.compute(system, state), shifted.compute(system, state)
    np.testing.assert_array_equal(a.forces, b.forces)
    np.testing.assert_array_equal(a.virial, b.virial)
    pairs = plain._nonbonded_pairs(system, state, plain.topology)
    count = int(np.count_nonzero(pairs.lj_scale != 0.0))  # O-O pairs inside the cutoff (all scale 1 here)
    u_rc, _ = lennard_jones_12_6(np.array([[6.0, 0.0, 0.0]]), np.array([0.0066]), np.array([3.1507]))
    assert b.metadata["lennard_jones_energy"] - a.metadata["lennard_jones_energy"] == pytest.approx(-count * u_rc[0], rel=1e-10)
    assert b.metadata["lj_cutoff_mode"] == "shift"


def test_shifted_lj_energy_is_continuous_at_the_cutoff():
    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    provider = ClassicalForceProvider(["Ar", "Ar"], [], {"Ar": LennardJonesType(0.0104, 3.40)},
                                      cutoff_angstrom=8.5, lj_cutoff_mode="shift")
    at = provider.compute(system, _state([[1.0, 1.0, 1.0], [9.5, 1.0, 1.0]])).energy
    assert at == pytest.approx(0.0, abs=1e-15)


def test_shift_options_are_checked():
    lj = {"Ar": LennardJonesType(0.0104, 3.40)}
    with pytest.raises(ValueError, match=r"Classical lj_cutoff_mode must be one of \['plain', 'shift'\]"):
        ClassicalForceProvider(["Ar"], [], lj, cutoff_angstrom=8.0, lj_cutoff_mode="switch")
    with pytest.raises(ValueError, match='Classical lj_cutoff_mode = "shift" requires cutoff_angstrom'):
        ClassicalForceProvider(["Ar"], [], lj, lj_cutoff_mode="shift")
    with pytest.raises(ValueError, match='Classical tail_correction cannot be combined with lj_cutoff_mode = "shift"'):
        ClassicalForceProvider(["Ar"], [], lj, cutoff_angstrom=8.0, tail_correction=True, lj_cutoff_mode="shift")


from gqteaMD.forces.classical_types import ClassicalTypeTables as _Tables  # noqa: E402

KCAL = KCAL_PER_MOL_TO_EV  # only to build expected values (kcal/mol -> eV)
ETHANE = np.array([
    [0.0, 0.0, 0.7645], [0.0, 0.0, -0.7645],
    *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), 1.1498] for a in (0, 120, 240)],
    *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), -1.1498] for a in (60, 180, 300)],
])
ETHANE_TYPES = ["CT", "CT", "HC", "HC", "HC", "HC", "HC", "HC"]
V3 = 0.300 * KCAL


def _ethane(rotation_deg=0.0, shift=(10.0, 10.0, 10.0)):
    """Staggered ethane (rotation 0); rotating the C1 methyl by 60 degrees eclipses it."""
    positions = ETHANE.copy()
    turn = np.radians(rotation_deg)
    rot = np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    positions[[0, 2, 3, 4]] = positions[[0, 2, 3, 4]] @ rot.T
    system = System(["C", "C"] + ["H"] * 6, np.array([12.011] * 2 + [1.008] * 6), Cell(30.0, 30.0, 30.0))
    return system, _state(positions + np.array(shift))


def _ethane_provider(**options):
    tables = _Tables(
        bond_types={("CT", "CT"): (536.0 * KCAL, 1.529), ("CT", "HC"): (680.0 * KCAL, 1.090)},
        angle_types={("HC", "CT", "HC"): (66.0 * KCAL, np.radians(107.8)),
                     ("CT", "CT", "HC"): (75.0 * KCAL, np.radians(110.7))},
        dihedral_types={("HC", "CT", "CT", "HC"): ((V3 / 2, 3, 0.0),)},
        **options,
    )
    return ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True, type_tables=tables,
                                  nonbonded_exclusions="exclude_12_13")


def test_ethane_eclipsed_minus_staggered_is_nine_v3():
    staggered = _ethane_provider().compute(*_ethane(0.0)).metadata["dihedral_energy"]
    eclipsed = _ethane_provider().compute(*_ethane(60.0)).metadata["dihedral_energy"]
    assert staggered == pytest.approx(0.0, abs=1e-12)
    assert eclipsed - staggered == pytest.approx(9 * V3, rel=1e-9)
    assert _ethane_provider().compute(*_ethane(0.0)).metadata["dihedral_count"] == 9


def test_dihedral_forces_match_finite_differences_across_the_box_face():
    system, state = _ethane(23.0, shift=(29.6, 10.0, 10.0))  # one carbon past x = 30
    state = state.with_updates(positions=state.positions % 30.0)
    provider = _ethane_provider()
    np.testing.assert_allclose(provider.compute(system, state).forces, _numeric_forces(provider, system, state),
                               rtol=1e-6, atol=1e-7)


def test_missing_dihedrals_error_or_zero():
    tables = dict(bond_types={("CT", "CT"): (1.0, 1.529), ("CT", "HC"): (1.0, 1.09)}, dihedral_types={})
    provider = ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True, type_tables=_Tables(**tables),
                                      nonbonded_exclusions="exclude_12_13")
    with pytest.raises(ValueError, match=r"Classical dihedral_types has no entry for HC-CT-CT-HC \(needed by atoms 2-0-1-5\)"):
        provider.compute(*_ethane())
    zero = ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True,
                                  type_tables=_Tables(**tables, missing_dihedrals="zero"),
                                  nonbonded_exclusions="exclude_12_13")
    assert zero.compute(*_ethane()).metadata["dihedral_count"] == 0


def _formaldehyde(order=(0, 1, 2, 3), lift=0.0):
    """C (center) with O and two H; ``lift`` pushes C out of the plane (angstrom)."""
    base = {"C": [0.0, 0.0, lift], "O": [1.21, 0.0, 0.0], "H1": [-0.55, 0.94, 0.0], "H2": [-0.55, -0.94, 0.0]}
    names = ["C", "O", "H1", "H2"]
    ordered = [names[a] for a in order]
    types = {"C": "C", "O": "O", "H1": "HA", "H2": "HA"}
    symbols = {"C": "C", "O": "O", "H1": "H", "H2": "H"}
    system = System([symbols[n] for n in ordered], np.array([12.0, 16.0, 1.0, 1.0])[list(order)], Cell(30.0, 30.0, 30.0))
    positions = np.array([base[n] for n in ordered]) + 10.0
    tables = _Tables(bond_types={("C", "O"): (1.0, 1.21), ("C", "HA"): (1.0, 1.09)},
                     improper_types={("X", "X", "C", "O"): ((10.5 * KCAL, 2, np.pi),)})
    provider = ClassicalForceProvider([types[n] for n in ordered], [], {}, detect_bonds=True, type_tables=tables,
                                      nonbonded_exclusions="exclude_12_13")
    return provider, system, _state(positions)


def test_improper_is_zero_when_planar_and_independent_of_atom_order():
    provider, system, state = _formaldehyde()
    planar = provider.compute(system, state).metadata
    assert planar["improper_count"] == 1 and planar["improper_energy"] == pytest.approx(0.0, abs=1e-12)
    energies = []
    for order in [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)]:
        provider, system, state = _formaldehyde(order, lift=0.3)
        energies.append(provider.compute(system, state).metadata["improper_energy"])
    assert energies[0] > 0.0
    np.testing.assert_allclose(energies, energies[0], rtol=1e-12)


def test_improper_forces_match_finite_differences():
    provider, system, state = _formaldehyde(lift=0.3)
    np.testing.assert_allclose(provider.compute(system, state).forces, _numeric_forces(provider, system, state),
                               rtol=1e-6, atol=1e-7)


def test_force_field_virial_with_dihedrals_matches_the_box_strain():
    from virial_checks import strain_virial_diagonal

    system, state = _ethane(23.0, shift=(29.6, 10.0, 10.0))
    state = state.with_updates(positions=state.positions % 30.0)
    provider = _ethane_provider()
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-9)


def test_torsion_table_values_are_checked():
    bad_n = _Tables(dihedral_types={("X", "CT", "CT", "X"): ((0.1, 7, 0.0),)})
    with pytest.raises(ValueError, match="Classical dihedral_types periodicity n must be an integer from 1 to 6"):
        ClassicalForceProvider(ETHANE_TYPES, [], {}, type_tables=bad_n, nonbonded_exclusions="exclude_12_13")
    with pytest.raises(ValueError, match='Classical missing_dihedrals must be "error" or "zero"'):
        ClassicalForceProvider(ETHANE_TYPES, [], {}, type_tables=_Tables(missing_dihedrals="skip"),
                               nonbonded_exclusions="exclude_12_13")


def test_duplicate_explicit_bonds_are_refused_only_in_force_field_mode():
    system, state = _two_waters()
    bonds = [HarmonicBond(0, 1, 48.0, 0.9572), HarmonicBond(1, 0, 48.0, 0.9572)]
    ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}).compute(system, state)  # legacy: allowed
    with pytest.raises(ValueError, match="Classical bond 0-1 is listed twice"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, nonbonded_exclusions="exclude_12_13").compute(system, state)


# Periodic OPLS-AA ethane, NVE with the native shifted LJ (lj_cutoff_mode = "shift"): measured over 400 steps
# after 600 Bussi steps, max-min 1.7e-3 eV, slope -1.2e-5 eV/ps; the limits are about 5x those.
ETHANE_NVE_RANGE_LIMIT_EV = 8e-3
ETHANE_NVE_SLOPE_LIMIT_EV_PER_PS = 6e-5


def test_a_periodic_ethane_box_conserves_energy_with_the_shifted_lj():
    """27 OPLS-AA ethanes (flexible angles, torsion, 1-4 scaling, DSF), shifted LJ, RATTLE C-H, 0.5 fs, NVE."""
    from gqteaMD.core.constraints import detect_h_bond_constraints
    from gqteaMD.core.masses import masses_for_symbols
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.forces.classical_params import build_classical_provider
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.thermostats.bussi import BussiThermostat

    n_side = 3
    symbols_one = ["C", "C"] + ["H"] * 6
    n = n_side**3
    box = round((n * sum(masses_for_symbols(symbols_one)) * AMU_PER_ANGSTROM3_TO_G_PER_CM3 / 0.50) ** (1.0 / 3.0), 2)
    spacing = box / n_side
    # the placement loop below is shared with tools/make_ethane_box.py (place_ethanes)
    rng = np.random.default_rng(7)
    blocks = []
    for a in range(n_side):
        for b in range(n_side):
            for c in range(n_side):
                center = (np.array([a, b, c]) + 0.5) * spacing
                for _attempt in range(5000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    molecule = center + ETHANE @ q.T
                    if not blocks:
                        break
                    d = molecule[:, None, :] - np.concatenate(blocks)[None, :, :]
                    d -= box * np.rint(d / box)
                    if np.min(np.linalg.norm(d, axis=2)) > 2.0:
                        break
                else:
                    raise RuntimeError("no clash-free orientation found")
                blocks.append(molecule)
    positions = np.concatenate(blocks) % box
    symbols = symbols_one * n
    cell = Cell(box, box, box)
    constraints = tuple(detect_h_bond_constraints(symbols, cell, positions))
    system = System(symbols, np.array(masses_for_symbols(symbols)), cell, constraints)
    config = {
        "type": "classical", "energy_unit": "kcal/mol", "atom_types": {"repeat": ETHANE_TYPES},
        "detect_bonds": True, "combining_rule": "geometric", "cutoff_angstrom": 6.5, "coulomb": "dsf",
        "dsf_alpha_per_angstrom": 0.2, "lj_cutoff_mode": "shift",
        "type_charges": {"CT": -0.18, "HC": 0.06}, "lj_14_scale": 0.5, "electrostatic_14_scale": 0.5,
        "lennard_jones": {"CT": {"epsilon": 0.066, "sigma_angstrom": 3.5},
                          "HC": {"epsilon": 0.030, "sigma_angstrom": 2.5}},
        "bond_types": {"CT-CT": {"k": 536.0, "r0": 1.529}, "CT-HC": {"k": 680.0, "r0": 1.090}},
        "angle_types": {"HC-CT-HC": {"k": 66.0, "theta0": 107.8}, "CT-CT-HC": {"k": 75.0, "theta0": 110.7}},
        "dihedral_types": {"HC-CT-CT-HC": {"opls": [0.0, 0.0, 0.300, 0.0]}},
    }
    provider = build_classical_provider(config, symbols)
    assert provider.lj_cutoff_mode == "shift" and not provider.tail_correction and box / 2 >= 6.5

    dt = 0.5
    start_positions, start_velocities = Rattle(constraints).satisfy(
        cell, system.masses, positions, initial_velocities(system, positions, 184.0, seed=4))
    state = State(start_positions, start_velocities, np.zeros_like(positions))
    integrator = VelocityVerletIntegrator(dt)
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    thermostat = BussiThermostat(184.0, 50.0, dt, seed=2)
    for _step in range(600):  # pre-relax, so the NVE run does not start from the lattice
        state = integrator.step(system, state, provider)
        state = thermostat.apply(system, state)
    totals = []
    for _step in range(400):
        state = integrator.step(system, state, provider)
        totals.append(state.energy + state.kinetic_energy(system.masses))
    totals = np.array(totals)
    times_ps = dt * 1e-3 * np.arange(1, len(totals) + 1)
    slope = float(np.polyfit(times_ps, totals, 1)[0])
    assert totals.max() - totals.min() < ETHANE_NVE_RANGE_LIMIT_EV
    assert abs(slope) < ETHANE_NVE_SLOPE_LIMIT_EV_PER_PS


def test_shifted_lj_with_a_1_4_scale_moves_only_the_energy_by_the_scaled_shift():
    """Two ethanes (1-4 H-H pairs at scale 0.5, intermolecular pairs at 1, 1-2/1-3 excluded), shift vs plain."""
    from gqteaMD.forces.pair_kernels import lennard_jones_12_6

    cutoff, scale, eps, sigma = 12.0, 0.5, 0.0123, 2.9
    first = ETHANE + 10.0
    positions = np.vstack([first, first + [6.0, 0.7, 0.4]])
    system = System(["C", "C"] + ["H"] * 6 + ["C", "C"] + ["H"] * 6, np.array(([12.011] * 2 + [1.008] * 6) * 2),
                    Cell(30.0, 30.0, 30.0))
    state = _state(positions)
    tables = _Tables(bond_types={("CT", "CT"): (1.0, 1.529), ("CT", "HC"): (1.0, 1.09)})
    lj = {"CT": LennardJonesType(eps, sigma), "HC": LennardJonesType(eps, sigma)}

    def make(mode):
        return ClassicalForceProvider(ETHANE_TYPES * 2, [], lj, detect_bonds=True, type_tables=tables,
                                      nonbonded_exclusions="exclude_12_13", lj_14_scale=scale,
                                      cutoff_angstrom=cutoff, lj_cutoff_mode=mode)

    plain, shifted = make("plain").compute(system, state), make("shift").compute(system, state)
    np.testing.assert_allclose(shifted.forces, plain.forces, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(shifted.virial, plain.virial, rtol=0.0, atol=1e-12)

    u_rc = lennard_jones_12_6(np.array([[cutoff, 0.0, 0.0]]), np.array([eps]), np.array([sigma]))[0][0]
    expected_pairs = 0.0
    n_14 = 0
    for i in range(16):
        for j in range(i + 1, 16):
            if np.linalg.norm(positions[i] - positions[j]) >= cutoff:
                continue
            if i // 8 != j // 8:
                expected_pairs += 1.0
            elif {i % 8, j % 8} <= set(range(2, 8)) and (i % 8 - 2) // 3 != (j % 8 - 2) // 3:
                expected_pairs += scale  # H on one carbon, H on the other: a 1-4 pair
                n_14 += 1
    assert n_14 == 18 and expected_pairs > n_14 * scale  # both kinds of pair are present
    difference = shifted.metadata["lennard_jones_energy"] - plain.metadata["lennard_jones_energy"]
    assert difference == pytest.approx(-expected_pairs * u_rc, rel=1e-10)


def test_force_field_virial_with_an_improper_across_the_box_face_matches_the_box_strain():
    from virial_checks import strain_virial_diagonal

    provider, system, state = _formaldehyde(lift=0.3)
    state = state.with_updates(positions=(state.positions + [19.6, 0.0, 0.0]) % 30.0)  # C past x = 30, H atoms not
    result = provider.compute(system, state)
    assert result.metadata["improper_count"] == 1 and result.metadata["improper_energy"] > 1e-3
    assert state.positions[:, 0].min() < 1.0 < 29.0 < state.positions[:, 0].max()  # the molecule is split
    np.testing.assert_allclose(np.diag(result.virial), strain_virial_diagonal(provider, system, state),
                               rtol=1e-6, atol=1e-9)
