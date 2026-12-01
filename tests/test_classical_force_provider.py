"""Tests for the classical bonded and Lennard-Jones force provider."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType


def _state(positions):
    """Create a minimal state for classical force tests."""
    positions = np.array(positions, dtype=float)
    return State(
        positions=positions,
        velocities=np.zeros_like(positions),
        forces=np.zeros_like(positions),
    )


def test_harmonic_bond_energy_and_forces():
    """A stretched harmonic bond should produce restoring forces."""
    system = System(["A", "A"], np.array([1.0, 1.0]), Cell(10.0, 10.0, 10.0))
    provider = ClassicalForceProvider(
        atom_types=["A", "A"],
        bonds=[HarmonicBond(atom_i=0, atom_j=1, k_ev_per_angstrom2=2.0, r0_angstrom=1.0)],
    )

    result = provider.compute(system, _state([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))

    assert result.energy == pytest.approx(0.25)
    assert result.metadata["bond_energy"] == pytest.approx(0.25)
    assert result.forces[0] == pytest.approx([1.0, 0.0, 0.0])
    assert result.forces[1] == pytest.approx([-1.0, 0.0, 0.0])


def test_lennard_jones_energy_and_forces():
    """A Lennard-Jones pair should produce finite energy and opposite forces."""
    system = System(["A", "A"], np.array([1.0, 1.0]), Cell(10.0, 10.0, 10.0))
    provider = ClassicalForceProvider(
        atom_types=["A", "A"],
        lennard_jones={"A": LennardJonesType(epsilon_ev=0.5, sigma_angstrom=1.0)},
    )

    result = provider.compute(system, _state([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))

    assert result.energy == pytest.approx(-0.03076171875)
    assert result.metadata["lennard_jones_energy"] == pytest.approx(-0.03076171875)
    assert result.forces[0] == pytest.approx([0.0908203125, 0.0, 0.0])
    assert result.forces[1] == pytest.approx([-0.0908203125, 0.0, 0.0])


def test_lennard_jones_uses_minimum_image():
    """Nonbonded distances should use periodic minimum-image convention."""
    system = System(["A", "A"], np.array([1.0, 1.0]), Cell(10.0, 10.0, 10.0))
    provider = ClassicalForceProvider(
        atom_types=["A", "A"],
        lennard_jones={"A": LennardJonesType(epsilon_ev=0.5, sigma_angstrom=1.0)},
    )

    wrapped = provider.compute(system, _state([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]]))
    near = provider.compute(system, _state([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

    assert wrapped.energy == pytest.approx(near.energy)
    assert wrapped.forces == pytest.approx(near.forces)


def test_bonded_pairs_are_excluded_from_lennard_jones_by_default():
    """Bonded atom pairs should not also receive Lennard-Jones interactions."""
    system = System(["A", "A"], np.array([1.0, 1.0]), Cell(10.0, 10.0, 10.0))
    provider = ClassicalForceProvider(
        atom_types=["A", "A"],
        bonds=[HarmonicBond(atom_i=0, atom_j=1, k_ev_per_angstrom2=2.0, r0_angstrom=1.0)],
        lennard_jones={"A": LennardJonesType(epsilon_ev=0.5, sigma_angstrom=1.0)},
    )

    result = provider.compute(system, _state([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))

    assert result.metadata["lennard_jones_energy"] == pytest.approx(0.0)


def test_cutoff_beyond_half_the_box_is_refused():
    """A Lennard-Jones cutoff longer than L/2 would silently miss periodic images."""
    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    state = _state([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lj = {"Ar": LennardJonesType(epsilon_ev=0.0104, sigma_angstrom=3.4)}

    ClassicalForceProvider(["Ar", "Ar"], [], lj, cutoff_angstrom=10.0).compute(system, state)
    with pytest.raises(ValueError, match="classical cutoff_angstrom of 12 angstrom exceeds half"):
        ClassicalForceProvider(["Ar", "Ar"], [], lj, cutoff_angstrom=12.0).compute(system, state)


# --- vectorized Lennard-Jones and the neighbor list (0.12) --------------------------------

from itertools import combinations as _combinations
from math import sqrt as _sqrt


def _reference_classical_lj(provider, system, state):
    """The pair loop the provider used before 0.12, kept as the reference."""
    bonded = {tuple(sorted((b.atom_i, b.atom_j))) for b in provider.bonds}
    energy, forces = 0.0, np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        if provider.exclude_bonded and (a, b) in bonded:
            continue
        type_a, type_b = provider.atom_types[a], provider.atom_types[b]
        if type_a not in provider.lennard_jones or type_b not in provider.lennard_jones:
            continue
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r2 = float(np.dot(d, d))
        if provider.cutoff_angstrom is not None and r2 > provider.cutoff_angstrom**2:
            continue
        pa, pb = provider.lennard_jones[type_a], provider.lennard_jones[type_b]
        eps = _sqrt(pa.epsilon_ev * pb.epsilon_ev)
        sig = 0.5 * (pa.sigma_angstrom + pb.sigma_angstrom)
        s6 = (sig * sig / r2) ** 3
        energy += 4.0 * eps * (s6 * s6 - s6)
        f = 24.0 * eps * (2.0 * s6 * s6 - s6) / r2 * d
        forces[a] += f
        forces[b] -= f
    return energy, forces


def _mixed_box(seed=0):
    """125 atoms of Ar, Kr and an LJ-less type X on a jittered grid filling an 18 angstrom box,
    so pairs cross every face, with three bonds."""
    from gqteaMD.forces.classical import HarmonicBond, LennardJonesType

    rng = np.random.default_rng(seed)
    grid = np.array([[a, b, c] for a in range(5) for b in range(5) for c in range(5)], dtype=float)
    positions = (grid + 0.5) * 3.6 + rng.uniform(-0.3, 0.3, grid.shape)
    types = [("Ar", "Kr", "X")[k % 3] for k in range(len(positions))]
    system = System(types, np.full(len(positions), 39.948), Cell(18.0, 18.0, 18.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    lj = {"Ar": LennardJonesType(0.0104, 3.40), "Kr": LennardJonesType(0.0141, 3.65)}
    bonds = [HarmonicBond(0, 1, 2.0, 3.6), HarmonicBond(5, 6, 2.0, 3.6), HarmonicBond(30, 31, 2.0, 3.6)]
    return system, state, types, lj, bonds


@pytest.mark.parametrize("exclude_bonded", [True, False])
@pytest.mark.parametrize("cutoff", [None, 8.5])
@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_vectorized_lennard_jones_equals_the_pair_loop(exclude_bonded, cutoff, use_neighbor_list):
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    provider = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=cutoff, exclude_bonded=exclude_bonded,
                                      use_neighbor_list=use_neighbor_list)
    forces = np.zeros_like(state.positions)
    energy = provider._compute_lennard_jones(system, state, forces)
    expected_energy, expected_forces = _reference_classical_lj(provider, system, state)
    assert energy == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(forces, expected_forces, rtol=1e-10, atol=1e-10)


def test_the_neighbor_list_is_kept_between_calls_and_matches_all_pairs_after_motion():
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    listed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5)
    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=False)
    rng = np.random.default_rng(1)
    for _ in range(4):
        state = state.with_updates(positions=state.positions + rng.normal(0.0, 0.15, state.positions.shape))
        a, b = listed.compute(system, state), plain.compute(system, state)
        assert a.energy == pytest.approx(b.energy, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(a.forces, b.forces, rtol=1e-10, atol=1e-10)
    assert listed._neighbor_list.rebuilds < 4


def test_classical_lj_parameters_and_skin_are_checked_at_construction():
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    with pytest.raises(ValueError, match="epsilon values must be non-negative"):
        ClassicalForceProvider(["Ar"], [], {"Ar": LennardJonesType(-1.0, 3.4)})
    with pytest.raises(ValueError, match="sigma values must be positive"):
        ClassicalForceProvider(["Ar"], [], {"Ar": LennardJonesType(0.01, 0.0)})
    with pytest.raises(ValueError, match="neighbor_skin_angstrom must be non-negative"):
        ClassicalForceProvider(["Ar"], [], {}, cutoff_angstrom=5.0, neighbor_skin_angstrom=-1.0)


def test_coincident_lj_atoms_are_still_an_error():
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    state = State(np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    provider = ClassicalForceProvider(["Ar", "Ar"], [], {"Ar": LennardJonesType(0.01, 3.4)}, cutoff_angstrom=8.0)
    with pytest.raises(ValueError, match="zero atom-atom distance"):
        provider.compute(system, state)


def test_toml_classical_neighbor_list_keys():
    from gqteaMD.cli import _build_classical_force_provider

    config = {"force_provider": {"type": "classical", "cutoff_angstrom": 8.0, "use_neighbor_list": False,
                                 "neighbor_skin_angstrom": 1.5,
                                 "lennard_jones": {"Ar": {"epsilon_ev": 0.0104, "sigma_angstrom": 3.4}}}}
    provider = _build_classical_force_provider(config, ["Ar", "Ar"])
    assert provider.use_neighbor_list is False and provider.neighbor_skin_angstrom == 1.5
    default = _build_classical_force_provider({"force_provider": {"type": "classical", "cutoff_angstrom": 8.0}}, ["Ar"])
    assert default.use_neighbor_list is True and default.neighbor_skin_angstrom == 2.0


def test_classical_metadata_reports_the_neighbor_list():
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    listed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, neighbor_skin_angstrom=1.5)
    metadata = listed.compute(system, state).metadata
    assert metadata["use_neighbor_list"] is True and metadata["neighbor_skin_angstrom"] == 1.5
    assert metadata["neighbor_list_rebuilds"] == 1
    assert 0 < metadata["neighbor_pair_count"] < system.natoms * (system.natoms - 1) // 2

    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=False)
    metadata = plain.compute(system, state).metadata
    assert metadata["neighbor_list_rebuilds"] == 0
    assert metadata["neighbor_pair_count"] == system.natoms * (system.natoms - 1) // 2


@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_a_classical_pair_exactly_at_the_cutoff_counts(use_neighbor_list):
    """The cutoff is inclusive (r <= cutoff), with and without the neighbor list."""
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    lj = {"Ar": LennardJonesType(0.0104, 3.40)}
    provider = ClassicalForceProvider(["Ar", "Ar"], [], lj, cutoff_angstrom=8.5, use_neighbor_list=use_neighbor_list)
    at = State(np.array([[1.0, 1.0, 1.0], [9.5, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    s6 = (3.40 / 8.5) ** 6
    assert provider.compute(system, at).energy == pytest.approx(4.0 * 0.0104 * (s6 * s6 - s6), rel=1e-12)
    beyond = State(np.array([[1.0, 1.0, 1.0], [9.5001, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    assert provider.compute(system, beyond).energy == 0.0


@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_classical_virial_matches_the_box_strain_derivative(use_neighbor_list):
    """Bonds and Lennard-Jones, molecules and pairs across the box faces."""
    from virial_checks import strain_virial_diagonal

    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    provider = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=use_neighbor_list)
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def test_classical_molecule_bonds_are_its_bonds():
    from gqteaMD.forces.classical import ClassicalForceProvider

    _system, _state, types, lj, bonds = _mixed_box()
    assert ClassicalForceProvider(types, bonds, lj).molecule_bonds() == [(b.atom_i, b.atom_j) for b in bonds]


def test_classical_tail_correction_adds_its_energy_and_pressure():
    from gqteaMD.forces.classical import ClassicalForceProvider
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    system, state, types, lj, bonds = _mixed_box()
    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5).compute(system, state)
    tailed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, tail_correction=True).compute(system, state)
    counts = np.array([types.count("Ar"), types.count("Kr")])
    eps = np.sqrt(np.outer([0.0104, 0.0141], [0.0104, 0.0141]))
    sigma = 0.5 * np.add.outer([3.40, 3.65], [3.40, 3.65])
    volume = system.cell.volume
    energy, pressure = lj_tail_correction(counts, eps, sigma, 8.5, volume)
    assert tailed.energy - plain.energy == pytest.approx(energy, rel=1e-12)
    assert tailed.metadata["tail_energy"] == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(tailed.virial - plain.virial, pressure * volume * np.eye(3), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="Classical tail_correction requires cutoff_angstrom"):
        ClassicalForceProvider(types, bonds, lj, tail_correction=True)
