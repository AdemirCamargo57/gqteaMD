"""Tests for UFF topology detection and force evaluation."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.uff import (
    COULOMB_EV_ANGSTROM_PER_E2,
    UFFForceProvider,
    _bond_rest_length,
    _params,
    assign_uff_atom_types,
    build_uff_topology,
    detect_bonds,
    generate_angles,
    generate_inversions,
    generate_torsions,
    validate_uff_topology,
)
from gqteaMD.forces.uff_parameters import supported_uff_atom_types, validate_uff_parameter_table


def _state(positions):
    """Create a minimal state for UFF force tests."""
    positions = np.array(positions, dtype=float)
    return State(positions=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions))


def _finite_difference_force(system, provider, positions, atom, axis, step=1.0e-6):
    """Return a finite-difference force component from provider energies."""
    plus = np.array(positions, dtype=float, copy=True)
    minus = np.array(positions, dtype=float, copy=True)
    plus[atom, axis] += step
    minus[atom, axis] -= step
    velocities = np.zeros_like(plus)
    plus_state = State(positions=plus, velocities=velocities, forces=np.zeros_like(plus))
    minus_state = State(positions=minus, velocities=velocities, forces=np.zeros_like(minus))
    derivative = (provider.compute(system, plus_state).energy - provider.compute(system, minus_state).energy) / (2.0 * step)
    return -derivative


def test_uff_detects_water_bonds_and_angle():
    """Water should produce two bonds, one angle, and expected UFF types."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.2399872, 0.92662721, 0.0],
        ]
    )

    bonds = detect_bonds(system, state)
    topology = build_uff_topology(system, state)

    assert bonds == [(0, 1), (0, 2)]
    assert topology.atom_types == ["O_3", "H_", "H_"]
    assert topology.angles == [(1, 0, 2)]


def test_uff_detects_methane_topology_and_atom_types():
    """Methane should produce tetrahedral bonding and carbon sp3 typing."""
    system = System(["C", "H", "H", "H", "H"], np.array([12.011, 1.008, 1.008, 1.008, 1.008]), Cell(20, 20, 20))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [0.629118, 0.629118, 0.629118],
            [-0.629118, -0.629118, 0.629118],
            [-0.629118, 0.629118, -0.629118],
            [0.629118, -0.629118, -0.629118],
        ]
    )

    topology = build_uff_topology(system, state)

    assert len(topology.bonds) == 4
    assert len(topology.angles) == 6
    assert len(topology.torsions) == 0
    assert len(topology.inversions) == 0
    assert topology.atom_types == ["C_3", "H_", "H_", "H_", "H_"]


def test_uff_assigns_common_element_types():
    """Supported elements should map to the intended simple UFF types."""
    symbols = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
    bonds = [(0, 1), (1, 2), (2, 3), (5, 6)]

    assert assign_uff_atom_types(symbols, bonds) == [
        "H_",
        "C_3",
        "N_2",
        "O_2",
        "F_",
        "P_3+3",
        "S_3+2",
        "Cl",
        "Br",
        "I_",
    ]


def test_generate_angles_from_bonds():
    """Angle generation should enumerate neighbor pairs around each center."""
    assert generate_angles(4, [(0, 1), (1, 2), (1, 3)]) == [(0, 1, 2), (0, 1, 3), (2, 1, 3)]


def test_generate_torsions_from_bonds():
    """Torsion generation should enumerate unique four-atom paths."""
    assert generate_torsions(4, [(0, 1), (1, 2), (2, 3)]) == [(0, 1, 2, 3)]


def test_generate_inversions_from_three_coordinate_centers():
    """Inversion generation should mark three-coordinate central atoms."""
    assert generate_inversions(4, [(0, 1), (0, 2), (0, 3)]) == [(0, 1, 2, 3)]


def test_uff_topology_carries_bonded_extension_fields():
    """Topology should include bond orders, exclusions, and future interaction lists."""
    system = System(["C", "C", "H", "H", "H", "H"], np.array([12.011, 12.011, 1.008, 1.008, 1.008, 1.008]), Cell(20, 20, 20))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [1.34, 0.0, 0.0],
            [-0.6, 0.9, 0.0],
            [-0.6, -0.9, 0.0],
            [1.94, 0.9, 0.0],
            [1.94, -0.9, 0.0],
        ]
    )

    topology = build_uff_topology(system, state, charges=[-0.1, -0.1, 0.05, 0.05, 0.05, 0.05])

    assert topology.atom_types[:2] == ["C_2", "C_2"]
    assert topology.bond_orders[(0, 1)] == 2.0
    assert topology.charges == [-0.1, -0.1, 0.05, 0.05, 0.05, 0.05]
    assert topology.torsions
    assert (0, 1) in topology.excluded_pairs
    assert topology.one_four_pairs


def test_uff_explicit_bonds_override_distance_detection():
    """Explicit UFF bonds should replace radius-based bond detection."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])

    topology = build_uff_topology(system, state, bonds=[(0, 1)], bond_orders={(0, 1): 1.0})

    assert topology.bonds == [(0, 1)]
    assert topology.bond_orders == {(0, 1): 1.0}


def test_uff_explicit_empty_angles_disable_generated_angles():
    """Explicit empty angle lists should be honored instead of regenerated."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])

    topology = build_uff_topology(system, state, angles=[])

    assert topology.bonds == [(0, 1), (0, 2)]
    assert topology.angles == []


def test_uff_rejects_explicit_angle_not_supported_by_bonds():
    """User-supplied bonded terms should be consistent with the bond graph."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])

    with pytest.raises(ValueError, match="angle atoms"):
        build_uff_topology(system, state, bonds=[(0, 1)], angles=[(1, 0, 2)])


def test_bond_order_correction_shortens_double_bonds():
    """UFF bond-order correction should shorten inferred double bonds."""
    single = _bond_rest_length(_params("C_2"), _params("C_2"), 1.0)
    double = _bond_rest_length(_params("C_2"), _params("C_2"), 2.0)

    assert double < single


def test_uff_angle_forces_match_finite_difference():
    """Analytic angle forces should match a finite-difference energy derivative."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.02, 0.0, 0.0],
            [-0.35, 0.90, 0.0],
        ],
        dtype=float,
    )
    state = _state(positions)
    provider = UFFForceProvider(cutoff_angstrom=10.0)
    result = provider.compute(system, state)
    angle = provider.topology.angles[0]
    step = 1.0e-6
    plus = np.array(positions, copy=True)
    minus = np.array(positions, copy=True)
    plus[1, 1] += step
    minus[1, 1] -= step
    derivative = (provider._angle_energy(system, plus, angle) - provider._angle_energy(system, minus, angle)) / (2.0 * step)

    assert result.forces[1, 1] == pytest.approx(-derivative, rel=1.0e-5, abs=1.0e-5)


def test_uff_bond_forces_match_finite_difference():
    """Bond forces should be the negative gradient of the bond energy."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    positions = np.array([[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]], dtype=float)
    state = _state(positions)
    provider = UFFForceProvider(
        bonds=[(0, 1)],
        bond_orders={(0, 1): 1.0},
        angles=[],
        torsions=[],
        inversions=[],
        use_neighbor_list=False,
    )

    result = provider.compute(system, state)
    finite_difference_force = _finite_difference_force(system, provider, positions, atom=1, axis=0)

    assert result.forces[1, 0] == pytest.approx(finite_difference_force, rel=1.0e-5, abs=1.0e-5)


def test_uff_lennard_jones_forces_match_finite_difference():
    """Lennard-Jones forces should be consistent with the LJ energy."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    positions = np.array([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], dtype=float)
    state = _state(positions)
    provider = UFFForceProvider(nonbonded_exclusions="none", use_neighbor_list=False)

    result = provider.compute(system, state)
    finite_difference_force = _finite_difference_force(system, provider, positions, atom=1, axis=0)

    assert result.forces[1, 0] == pytest.approx(finite_difference_force, rel=1.0e-5, abs=1.0e-5)


def test_uff_coulomb_forces_match_finite_difference():
    """Fixed-charge Coulomb forces should be consistent with the Coulomb energy."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    positions = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=float)
    state = _state(positions)
    provider = UFFForceProvider(
        charges=[1.0, -1.0],
        nonbonded_exclusions="none",
        use_neighbor_list=False,
    )

    result = provider.compute(system, state)
    finite_difference_force = _finite_difference_force(system, provider, positions, atom=1, axis=0)

    assert result.forces[1, 0] == pytest.approx(finite_difference_force, rel=1.0e-5, abs=1.0e-5)


def test_validate_uff_topology_rejects_bad_charges():
    """Charges should be per-atom when present."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.2399872, 0.92662721, 0.0],
        ]
    )
    topology = build_uff_topology(system, state)
    bad_topology = type(topology)(
        atom_types=topology.atom_types,
        bonds=topology.bonds,
        angles=topology.angles,
        bond_orders=topology.bond_orders,
        charges=[0.0],
    )

    with pytest.raises(ValueError, match="charges length"):
        validate_uff_topology(system.natoms, bad_topology)


def test_uff_parameter_table_validates():
    """Built-in UFF parameter values should pass structural validation."""
    validate_uff_parameter_table()
    assert "C_3" in supported_uff_atom_types()


def test_uff_provider_returns_finite_energy_and_forces():
    """UFF force evaluation should return finite energy and force arrays."""
    system = System(["O", "H", "H"], np.array([15.999, 1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.2399872, 0.92662721, 0.0],
        ]
    )
    provider = UFFForceProvider(cutoff_angstrom=10.0)

    result = provider.compute(system, state)

    assert np.isfinite(result.energy)
    assert result.forces.shape == (3, 3)
    assert np.all(np.isfinite(result.forces))
    assert result.metadata["provider"] == "uff"
    assert result.metadata["bond_count"] == 2
    assert result.metadata["angle_count"] == 1
    assert result.metadata["torsion_energy"] == 0.0
    assert result.metadata["inversion_energy"] == 0.0
    assert result.metadata["electrostatic_energy"] == 0.0


def test_uff_provider_includes_finite_torsion_and_inversion_terms():
    """A twisted ethene-like molecule should activate torsion and inversion terms."""
    system = System(["C", "C", "H", "H", "H", "H"], np.array([12.011, 12.011, 1.008, 1.008, 1.008, 1.008]), Cell(20, 20, 20))
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [1.34, 0.0, 0.0],
            [-0.6, 0.9, 0.0],
            [-0.6, -0.9, 0.0],
            [1.94, 0.6, 0.6],
            [1.94, -0.6, -0.6],
        ]
    )
    provider = UFFForceProvider(cutoff_angstrom=10.0)

    result = provider.compute(system, state)

    assert result.metadata["torsion_count"] > 0
    assert result.metadata["inversion_count"] > 0
    assert result.metadata["torsion_energy"] >= 0.0
    assert result.metadata["inversion_energy"] >= 0.0
    assert np.all(np.isfinite(result.forces))


def test_uff_fixed_charge_electrostatics_for_nonbonded_pair():
    """Explicit charges should add Coulomb energy and forces for nonexcluded pairs."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    provider = UFFForceProvider(charges=[1.0, -1.0])

    result = provider.compute(system, state)

    assert result.metadata["electrostatics"] is True
    assert result.metadata["electrostatic_energy"] == pytest.approx(-COULOMB_EV_ANGSTROM_PER_E2 / 5.0)
    assert result.forces[0, 0] > 0.0
    assert result.forces[1, 0] < 0.0


def test_uff_default_electrostatics_excludes_bonded_pairs():
    """Default UFF nonbonded exclusions should skip 1-2 Coulomb interactions."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    provider = UFFForceProvider(charges=[1.0, -1.0])

    result = provider.compute(system, state)

    assert result.metadata["bond_count"] == 1
    assert result.metadata["electrostatic_energy"] == 0.0


def test_uff_one_four_electrostatic_scaling():
    """1-4 Coulomb interactions should use the configured scale factor."""
    system = System(["C", "C", "C", "C"], np.array([12.011, 12.011, 12.011, 12.011]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]])
    provider = UFFForceProvider(
        charges=[1.0, 0.0, 0.0, 1.0],
        electrostatic_14_scale=0.5,
        bond_detection_scale=1.05,
    )

    result = provider.compute(system, state)

    assert (0, 3) in provider.topology.one_four_pairs
    assert result.metadata["electrostatic_energy"] == pytest.approx(0.5 * COULOMB_EV_ANGSTROM_PER_E2 / 4.5)


def test_uff_shifted_lj_cutoff_changes_energy_not_force_shape():
    """Shifted LJ cutoff should keep finite forces and alter only the reported pair energy."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20, 20, 20))
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    plain = UFFForceProvider(cutoff_angstrom=10.0, lj_cutoff_mode="plain").compute(system, state)
    shifted = UFFForceProvider(cutoff_angstrom=10.0, lj_cutoff_mode="shift").compute(system, state)

    assert shifted.metadata["lennard_jones_energy"] != pytest.approx(plain.metadata["lennard_jones_energy"])
    assert shifted.forces.shape == plain.forces.shape


def test_uff_neighbor_list_matches_all_pairs_nonbonded():
    """Neighbor-list nonbonded evaluation should match all-pairs evaluation."""
    system = System(["H", "H", "H", "H"], np.array([1.008, 1.008, 1.008, 1.008]), Cell(30, 30, 30))
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [11.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    state = _state(positions)
    kwargs = {
        "cutoff_angstrom": 8.0,
        "charges": [0.5, -0.5, 0.25, -0.25],
        "nonbonded_exclusions": "none",
        "neighbor_skin_angstrom": 1.5,
    }

    listed = UFFForceProvider(use_neighbor_list=True, **kwargs).compute(system, state)
    all_pairs = UFFForceProvider(use_neighbor_list=False, **kwargs).compute(system, state)

    assert listed.energy == pytest.approx(all_pairs.energy)
    assert listed.forces == pytest.approx(all_pairs.forces)
    assert listed.metadata["neighbor_pair_count"] < system.natoms * (system.natoms - 1) // 2
    assert listed.metadata["neighbor_list_rebuilds"] == 1


def test_uff_neighbor_list_rebuilds_after_large_displacement():
    """Neighbor lists should rebuild when atoms move more than half the skin."""
    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(30, 30, 30))
    provider = UFFForceProvider(cutoff_angstrom=8.0, neighbor_skin_angstrom=1.0, nonbonded_exclusions="none")
    first_state = _state([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    second_state = _state([[0.0, 0.0, 0.0], [4.7, 0.0, 0.0]])

    provider.compute(system, first_state)
    result = provider.compute(system, second_state)

    assert result.metadata["neighbor_list_rebuilds"] == 2


def test_uff_rejects_unsupported_elements():
    """Unsupported elements should fail during UFF atom typing."""
    with pytest.raises(ValueError, match="atom typing is not implemented"):
        assign_uff_atom_types(["He"], [])


def test_cutoff_beyond_half_the_box_is_refused():
    """A UFF nonbonded cutoff longer than L/2 is refused, with or without the neighbor list."""
    system = System(["Cl", "Cl"], np.array([35.45, 35.45]), Cell(20.0, 20.0, 20.0))
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    for use_neighbor_list in (True, False):
        provider = UFFForceProvider(cutoff_angstrom=10.5, use_neighbor_list=use_neighbor_list)
        with pytest.raises(ValueError, match="UFF cutoff_angstrom of 10.5 angstrom exceeds half"):
            provider.compute(system, state)


def test_neighbor_list_skin_may_extend_past_half_the_box():
    """With cutoff = L/2 and a large skin, the neighbor list still matches the all-pairs sum.

    The skin does not need to fit inside L/2: forces use the minimum-image distance of the
    current positions. Atoms cross the cell faces along this short trajectory.
    """
    box = 12.0
    grid = np.array([[x, y, z] for x in (1.0, 7.0) for y in (1.0, 7.0) for z in (1.0, 7.0)])
    jitter = np.random.default_rng(7).uniform(-0.5, 0.5, grid.shape)
    velocity = np.random.default_rng(8).uniform(-0.4, 0.4, grid.shape)
    system = System(["Cl"] * 8, np.full(8, 35.45), Cell(box, box, box))
    listed = UFFForceProvider(cutoff_angstrom=box / 2, neighbor_skin_angstrom=3.0, use_neighbor_list=True)
    all_pairs = UFFForceProvider(cutoff_angstrom=box / 2, use_neighbor_list=False)

    positions = grid + jitter
    for _ in range(30):
        positions = positions + velocity
        wrapped, images = system.cell.wrap(positions)
        state = State(positions=wrapped, velocities=np.zeros_like(wrapped), forces=np.zeros_like(wrapped),
                      image_flags=images)
        from_list = listed.compute(system, state)
        from_all = all_pairs.compute(system, state)
        assert from_list.energy == pytest.approx(from_all.energy, abs=1.0e-12)
        np.testing.assert_allclose(from_list.forces, from_all.forces, atol=1.0e-12)
    assert listed.compute(system, state).metadata["neighbor_list_rebuilds"] > 1


# --- analytic torsion and inversion forces ----------------------------------------------

TWISTED_ETHENE = (
    ["C", "C", "H", "H", "H", "H"],
    [[0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [-0.6, 0.9, 0.05], [-0.6, -0.9, 0.1], [1.94, 0.6, 0.6], [1.94, -0.6, -0.6]],
)
# methylamine with a pyramidal NH2 (N_3 inversion) and a staggered-off C-N torsion (sp3-sp3)
METHYLAMINE = (
    ["C", "N", "H", "H", "H", "H", "H"],
    [[0.0, 0.0, 0.0], [1.47, 0.02, -0.03], [-0.38, 1.02, 0.12], [-0.37, -0.55, 0.86], [-0.40, -0.47, -0.90],
     [1.83, 0.30, 0.89], [1.85, 0.65, -0.68]],
)


def _molecule(symbols, positions):
    from gqteaMD.core.masses import masses_for_symbols

    system = System(symbols, np.array(masses_for_symbols(symbols)), Cell(20.0, 20.0, 20.0))
    return system, np.array(positions, dtype=float)


@pytest.mark.parametrize("term", ["torsion", "inversion"])
@pytest.mark.parametrize("molecule", [TWISTED_ETHENE, METHYLAMINE], ids=["ethene", "methylamine"])
def test_analytic_torsion_and_inversion_forces_match_their_energy(term, molecule):
    """Each term's analytic forces are minus the finite-difference gradient of its own energy."""
    system, positions = _molecule(*molecule)
    provider = UFFForceProvider()
    provider.compute(system, _state(positions))  # builds the topology
    terms = provider.topology.torsions if term == "torsion" else provider.topology.inversions
    term_energy = provider._torsion_energy if term == "torsion" else provider._inversion_energy
    compute = provider._compute_torsions if term == "torsion" else provider._compute_inversions
    if not any(term_energy(system, positions, t) > 0.0 for t in terms):
        pytest.skip(f"no active {term} term in this molecule")

    forces = np.zeros_like(positions)
    compute(system, _state(positions), forces)

    def energy(p):
        return sum(term_energy(system, p, t) for t in terms)

    for atom in range(len(positions)):
        for axis in range(3):
            plus, minus = positions.copy(), positions.copy()
            plus[atom, axis] += 1.0e-6
            minus[atom, axis] -= 1.0e-6
            numerical = -(energy(plus) - energy(minus)) / 2.0e-6
            assert forces[atom, axis] == pytest.approx(numerical, abs=1.0e-7), (atom, axis)
    # bonded terms push and pull within the molecule: no net force, no net torque
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(positions, forces).sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.parametrize("molecule", [TWISTED_ETHENE, METHYLAMINE], ids=["ethene", "methylamine"])
def test_total_uff_forces_match_the_total_energy(molecule):
    """All terms together: the forces are minus the finite-difference gradient of the energy."""
    system, positions = _molecule(*molecule)
    provider = UFFForceProvider()
    result = provider.compute(system, _state(positions))
    assert result.metadata["torsion_count"] > 0
    for atom in range(len(positions)):
        for axis in range(3):
            numerical = _finite_difference_force(system, provider, positions, atom, axis)
            assert result.forces[atom, axis] == pytest.approx(numerical, abs=1.0e-6), (atom, axis)


# --- vectorized nonbonded terms (0.12) -----------------------------------------------------

from itertools import combinations as _combinations
from math import sqrt as _sqrt


def _reference_uff_nonbonded(provider, system, state):
    """The LJ and Coulomb pair loops UFF used before 0.12, kept as the reference."""
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    topology = provider.topology
    policy = provider.nonbonded_exclusions

    def scale_for(pair, one_four):
        if policy in {"exclude_12", "exclude_12_13"} and pair in topology.bonded_pairs:
            return 0.0
        if policy == "exclude_12_13" and pair in topology.angle_pairs:
            return 0.0
        return one_four if pair in topology.one_four_pairs else 1.0

    cutoff = provider.cutoff_angstrom
    lj_energy, coulomb_energy = 0.0, 0.0
    forces = np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r2 = float(np.dot(d, d))
        if cutoff is not None and r2 > cutoff**2:
            continue
        r = _sqrt(r2)
        scale = scale_for((a, b), provider.lj_14_scale)
        if scale:
            pa, pb = _params(topology.atom_types[a]), _params(topology.atom_types[b])
            x = _sqrt(pa.x1 * pb.x1)
            eps = _sqrt(pa.d1_kcal_per_mol * pb.d1_kcal_per_mol) * KCAL_PER_MOL_TO_EV
            pair = eps * ((x / r) ** 12 - 2.0 * (x / r) ** 6)
            if cutoff is not None and provider.lj_cutoff_mode == "shift":
                pair -= eps * ((x / cutoff) ** 12 - 2.0 * (x / cutoff) ** 6)
            lj_energy += scale * pair
            f = scale * 12.0 * eps * (x**12 / r**14 - x**6 / r**8) * d
            forces[a] += f
            forces[b] -= f
        scale = scale_for((a, b), provider.electrostatic_14_scale)
        if scale and provider.electrostatics:
            prefactor = scale * COULOMB_EV_ANGSTROM_PER_E2 * topology.charges[a] * topology.charges[b]
            coulomb_energy += prefactor / r
            f = prefactor * d / (r2 * r)
            forces[a] += f
            forces[b] -= f
    return lj_energy, coulomb_energy, forces


def _ethanol_box():
    """Eight ethanol molecules 7 angstrom apart in a 14 angstrom box, so molecules and pairs
    cross the box faces; random fixed charges."""
    from pathlib import Path

    from gqteaMD.io.xyz import read_xyz

    symbols, single, _ = read_xyz(Path(__file__).resolve().parents[1] / "examples" / "ethanol.xyz")
    single = single - single.mean(axis=0)
    shifts = [np.array([a, b, c]) * 7.0 - 1.0 for a in range(2) for b in range(2) for c in range(2)]
    positions = np.concatenate([single + shift for shift in shifts])
    system = System(symbols * 8, np.ones(len(positions)), Cell(14.0, 14.0, 14.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    charges = np.random.default_rng(3).uniform(-0.4, 0.4, len(positions)).tolist()
    return system, state, charges


@pytest.mark.parametrize(
    "exclusions, lj_14, coulomb_14, mode",
    [("exclude_12_13", 1.0, 1.0, "plain"), ("exclude_12", 0.5, 0.8333, "shift"), ("none", 0.5, 0.5, "plain")],
)
@pytest.mark.parametrize("cutoff, use_list", [(6.5, True), (6.5, False), (None, False)])
def test_vectorized_uff_nonbonded_equals_the_pair_loops(exclusions, lj_14, coulomb_14, mode, cutoff, use_list):
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=cutoff, charges=charges, nonbonded_exclusions=exclusions,
                                lj_14_scale=lj_14, electrostatic_14_scale=coulomb_14,
                                lj_cutoff_mode=mode, use_neighbor_list=use_list)
    result = provider.compute(system, state)  # builds the topology
    lj_forces, coulomb_forces = np.zeros_like(state.positions), np.zeros_like(state.positions)
    lj = provider._compute_lennard_jones(system, state, lj_forces)
    coulomb = provider._compute_electrostatics(system, state, coulomb_forces)
    expected_lj, expected_coulomb, expected_forces = _reference_uff_nonbonded(provider, system, state)
    assert lj == pytest.approx(expected_lj, rel=1e-10, abs=1e-10)
    assert coulomb == pytest.approx(expected_coulomb, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(lj_forces + coulomb_forces, expected_forces, rtol=1e-10, atol=1e-10)
    assert result.metadata["lennard_jones_energy"] == pytest.approx(expected_lj, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_a_uff_pair_exactly_at_the_cutoff_counts(use_neighbor_list):
    """The cutoff is inclusive (r <= cutoff), with and without the neighbor list."""
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    provider = UFFForceProvider(cutoff_angstrom=6.0, atom_types=["H_", "H_"], bonds=[],
                                use_neighbor_list=use_neighbor_list)
    at = State(np.array([[1.0, 1.0, 1.0], [7.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    p = _params("H_")
    x, depth = p.x1, p.d1_kcal_per_mol * KCAL_PER_MOL_TO_EV
    expected = depth * ((x / 6.0) ** 12 - 2.0 * (x / 6.0) ** 6)
    assert provider.compute(system, at).metadata["lennard_jones_energy"] == pytest.approx(expected, rel=1e-12)
    beyond = State(np.array([[1.0, 1.0, 1.0], [7.0001, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    assert provider.compute(system, beyond).metadata["lennard_jones_energy"] == 0.0


def test_uff_builds_its_nonbonded_pairs_once_per_force_call(monkeypatch):
    """LJ and Coulomb share one pair search and one set of displacements."""
    import gqteaMD.forces.nonbonded as nonbonded_module

    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    calls = []
    original = nonbonded_module.pair_displacements
    monkeypatch.setattr(nonbonded_module, "pair_displacements", lambda *a: calls.append(1) or original(*a))
    provider.compute(system, state)
    assert len(calls) == 1


@pytest.mark.parametrize("lj_14, expected", [(0.5, "Lennard-Jones"), (0.0, "Coulomb")])
def test_uff_coincident_one_four_atoms_name_the_term_that_counts_them(lj_14, expected):
    """A 1-4 pair moved onto one atom: the error names LJ if LJ counts the pair, else Coulomb."""
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(charges=charges, lj_14_scale=lj_14, electrostatic_14_scale=0.5,
                                use_neighbor_list=False)
    provider.compute(system, state)  # builds the topology
    a, b = sorted(provider.topology.one_four_pairs)[0]
    positions = state.positions.copy()
    positions[b] = positions[a]
    with pytest.raises(ValueError, match=f"UFF {expected} pair has zero atom-atom distance"):
        provider._nonbonded_pairs(system, state.with_updates(positions=positions))


def _reference_scale(provider, pair, one_four):
    topology = provider.topology
    if provider.nonbonded_exclusions in {"exclude_12", "exclude_12_13"} and pair in topology.bonded_pairs:
        return 0.0
    if provider.nonbonded_exclusions == "exclude_12_13" and pair in topology.angle_pairs:
        return 0.0
    return one_four if pair in topology.one_four_pairs else 1.0


def _reference_dsf(provider, system, state, alpha):
    """Damped shifted-force Coulomb as a plain pair loop (math.erfc)."""
    from math import erfc, exp, pi

    cutoff = provider.cutoff_angstrom
    shift = erfc(alpha * cutoff) / cutoff**2 + 2.0 * alpha / _sqrt(pi) * exp(-((alpha * cutoff) ** 2)) / cutoff
    energy, forces = 0.0, np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r = _sqrt(float(np.dot(d, d)))
        scale = _reference_scale(provider, (a, b), provider.electrostatic_14_scale)
        if r > cutoff or scale == 0.0:
            continue
        k = scale * COULOMB_EV_ANGSTROM_PER_E2 * provider.topology.charges[a] * provider.topology.charges[b]
        energy += k * (erfc(alpha * r) / r - erfc(alpha * cutoff) / cutoff + shift * (r - cutoff))
        radial = k * (erfc(alpha * r) / r**2 + 2.0 * alpha / _sqrt(pi) * exp(-((alpha * r) ** 2)) / r - shift)
        forces[a] += radial / r * d
        forces[b] -= radial / r * d
    return energy, forces


@pytest.mark.parametrize("exclusions, coulomb_14", [("exclude_12_13", 1.0), ("exclude_12", 0.8333)])
@pytest.mark.parametrize("use_list", [True, False])
def test_uff_dsf_equals_a_pair_loop(exclusions, coulomb_14, use_list):
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, nonbonded_exclusions=exclusions,
                                electrostatic_14_scale=coulomb_14, coulomb="dsf", dsf_alpha_per_angstrom=0.25,
                                use_neighbor_list=use_list)
    result = provider.compute(system, state)
    forces = np.zeros_like(state.positions)
    energy = provider._compute_electrostatics(system, state, forces)
    expected_energy, expected_forces = _reference_dsf(provider, system, state, 0.25)
    assert energy == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    assert result.metadata["electrostatic_energy"] == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(forces, expected_forces, rtol=1e-10, atol=1e-10)


def test_uff_coulomb_options_are_checked_and_reported():
    with pytest.raises(ValueError, match=r"UFF coulomb must be one of \['dsf', 'plain'\]"):
        UFFForceProvider(cutoff_angstrom=6.0, coulomb="ewald")
    with pytest.raises(ValueError, match='UFF coulomb = "dsf" requires cutoff_angstrom'):
        UFFForceProvider(coulomb="dsf")
    with pytest.raises(ValueError, match="UFF dsf_alpha_per_angstrom must be non-negative"):
        UFFForceProvider(cutoff_angstrom=6.0, coulomb="dsf", dsf_alpha_per_angstrom=-0.1)
    system, state, charges = _ethanol_box()
    metadata = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, coulomb="dsf",
                                dsf_alpha_per_angstrom=0.3).compute(system, state).metadata
    assert metadata["coulomb"] == "dsf" and metadata["dsf_alpha_per_angstrom"] == 0.3
    assert UFFForceProvider().coulomb == "plain"


def test_toml_uff_coulomb_keys():
    from gqteaMD.cli import _build_uff_force_provider

    provider = _build_uff_force_provider({"type": "uff", "cutoff_angstrom": 6.0, "coulomb": "DSF",
                                          "dsf_alpha_per_angstrom": 0.15})
    assert provider.coulomb == "dsf" and provider.dsf_alpha_per_angstrom == 0.15
    default = _build_uff_force_provider({"type": "uff"})
    assert default.coulomb == "plain" and default.dsf_alpha_per_angstrom == 0.2


def _water_box(seed=0):
    """27 randomly rotated waters on a 3 x 3 x 3 grid (3.4 angstrom) in a 10.2 angstrom box, with
    TIP3P-like charges and explicit O-H bonds. Each rotation is redrawn until no atom is within
    2.2 angstrom (minimum image) of an atom already placed."""
    from pathlib import Path

    from gqteaMD.core.masses import masses_for_symbols
    from gqteaMD.io.xyz import read_xyz

    symbols, water, _ = read_xyz(Path(__file__).resolve().parents[1] / "examples" / "water.xyz")
    assert symbols == ["O", "H", "H"]
    water = water - water[0]
    rng = np.random.default_rng(seed)
    box = 10.2
    cell = Cell(box, box, box)
    blocks = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                centre = (np.array([a, b, c]) + 0.5) * 3.4
                for _attempt in range(2000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    block = centre + water @ q.T
                    placed = np.concatenate(blocks) if blocks else np.zeros((0, 3))
                    shortest = min(
                        (_sqrt(float(np.dot(d, d)))
                         for p in block for d in (cell.minimum_image_displacement(p - o) for o in placed)),
                        default=np.inf,
                    )
                    if shortest > 2.2:
                        break
                else:
                    raise RuntimeError("no clash-free rotation for the water box")
                blocks.append(block)
    positions = np.concatenate(blocks)
    system = System(symbols * 27, np.array(masses_for_symbols(symbols * 27)), cell)
    kwargs = {
        "atom_types": ["O_3", "H_", "H_"] * 27,
        "bonds": [pair for m in range(27) for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2))],
        "charges": [-0.834, 0.417, 0.417] * 27,
    }
    return system, positions, kwargs


def _nve_total_energy_range(coulomb):
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator

    system, positions, kwargs = _water_box()
    provider = UFFForceProvider(cutoff_angstrom=5.0, coulomb=coulomb, dsf_alpha_per_angstrom=0.2,
                                lj_cutoff_mode="shift", **kwargs)
    state = State(positions, initial_velocities(system, positions, 300.0, seed=4), np.zeros_like(positions))
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(0.5)
    totals = []
    for _ in range(300):
        state = integrator.step(system, state, provider)
        totals.append(state.kinetic_energy(system.masses) + state.energy)
    return float(np.ptp(totals))


def test_dsf_conserves_energy_far_better_than_a_plain_coulomb_cutoff():
    """A 27-water box, 5.0 angstrom cutoff, 150 fs NVE: plain Coulomb jumps whenever a pair
    crosses the cutoff; DSF goes smoothly to zero there."""
    plain, dsf = _nve_total_energy_range("plain"), _nve_total_energy_range("dsf")
    assert dsf < 0.2 * plain
    assert dsf < 0.2  # eV; an exploding fixture would fail here


def test_uff_electrostatics_without_charges_is_refused_when_built():
    with pytest.raises(ValueError, match="UFF electrostatics requires per-atom charges"):
        UFFForceProvider(electrostatics=True)
    assert UFFForceProvider(electrostatics=False).electrostatics is False
    assert UFFForceProvider().electrostatics is False  # no charges: off by default


def _ethanol_ethene_box():
    """Four ethanol and four ethene molecules 7 angstrom apart in a 14 angstrom box (molecules and
    pairs cross the box faces), with random fixed charges: bonds, angles, torsions, inversions,
    Lennard-Jones and Coulomb all present."""
    from pathlib import Path

    from gqteaMD.io.xyz import read_xyz

    examples = Path(__file__).resolve().parents[1] / "examples"
    ethanol_symbols, ethanol, _ = read_xyz(examples / "ethanol.xyz")
    ethene_symbols, ethene, _ = read_xyz(examples / "ethene.xyz")
    symbols, blocks = [], []
    jiggle = np.random.default_rng(9)  # off-planar ethene: a nonzero inversion energy
    for n, shift in enumerate(np.array([a, b, c]) * 7.0 - 1.0 for a in range(2) for b in range(2) for c in range(2)):
        molecule_symbols, molecule = (ethanol_symbols, ethanol) if n % 2 == 0 else (ethene_symbols, ethene)
        symbols += molecule_symbols
        blocks.append(molecule - molecule.mean(axis=0) + shift + jiggle.normal(0.0, 0.05, molecule.shape))
    positions = np.concatenate(blocks)
    system = System(symbols, np.ones(len(positions)), Cell(14.0, 14.0, 14.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    charges = np.random.default_rng(8).uniform(-0.3, 0.3, len(positions)).tolist()
    return system, state, charges


@pytest.mark.parametrize("coulomb", ["plain", "dsf"])
def test_uff_virial_matches_the_box_strain_derivative(coulomb):
    from virial_checks import strain_virial_diagonal

    system, state, charges = _ethanol_ethene_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, coulomb=coulomb)
    result = provider.compute(system, state)
    for term in ("bond", "angle", "torsion", "inversion", "lennard_jones", "electrostatic"):
        assert result.metadata[f"{term}_energy"] != 0.0  # every term type is in the check
    np.testing.assert_allclose(
        np.diag(result.virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(result.virial, result.virial.T, atol=1e-9)


def test_uff_molecule_bonds_are_its_topology_bonds():
    system, state, charges = _ethanol_ethene_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    with pytest.raises(ValueError, match="built on the first force call"):
        provider.molecule_bonds()
    provider.compute(system, state)
    assert provider.molecule_bonds() == list(provider.topology.bonds)


def test_uff_tail_correction_adds_its_energy_and_pressure():
    from gqteaMD.forces.pair_kernels import lj_tail_correction
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    system, state, charges = _ethanol_box()
    plain = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    tailed = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, tail_correction=True)
    a, b = plain.compute(system, state), tailed.compute(system, state)
    atom_types = tailed.topology.atom_types
    kinds = sorted(set(atom_types))
    counts = np.array([atom_types.count(t) for t in kinds])
    x = np.array([_params(t).x1 for t in kinds])
    depth = np.array([_params(t).d1_kcal_per_mol for t in kinds]) * KCAL_PER_MOL_TO_EV
    sigma = np.sqrt(np.outer(x, x)) / 2.0 ** (1.0 / 6.0)
    energy, pressure = lj_tail_correction(counts, np.sqrt(np.outer(depth, depth)), sigma, 6.5, system.cell.volume)
    assert b.energy - a.energy == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(b.virial - a.virial, pressure * system.cell.volume * np.eye(3), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="UFF tail_correction requires cutoff_angstrom"):
        UFFForceProvider(tail_correction=True)
    with pytest.raises(ValueError, match='UFF tail_correction cannot be combined with lj_cutoff_mode = "shift"'):
        UFFForceProvider(cutoff_angstrom=6.5, tail_correction=True, lj_cutoff_mode="shift")


def test_toml_tail_correction_keys():
    from gqteaMD.cli import _build_classical_force_provider, _build_uff_force_provider

    assert _build_uff_force_provider({"type": "uff", "cutoff_angstrom": 6.0, "tail_correction": True}).tail_correction
    assert not _build_uff_force_provider({"type": "uff"}).tail_correction
    classical = _build_classical_force_provider(
        {"force_provider": {"type": "classical", "cutoff_angstrom": 8.0, "tail_correction": True}}, ["Ar"]
    )
    assert classical.tail_correction
