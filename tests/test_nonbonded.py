"""The nonbonded pair pipeline shared by the classical and UFF providers."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.forces.nonbonded import (
    coulomb_energy,
    excluded_pairs,
    one_four_pairs,
    pair_keys,
    select_pairs,
)
from gqteaMD.forces.pair_kernels import coulomb_plain


def _chain(natoms=5, spacing=1.5):
    positions = np.array([[1.0 + spacing * k, 2.0 + 0.3 * (k % 2), 3.0] for k in range(natoms)])
    i, j = np.triu_indices(natoms, k=1)
    return positions, i, j


def test_pair_keys_are_sorted_unordered_and_unique():
    assert pair_keys([(3, 1), (1, 3), (0, 2)], 5).tolist() == [0 * 5 + 2, 1 * 5 + 3]


def test_exclusion_policies():
    bonds, angles = [(0, 1), (1, 2)], [(0, 1, 2)]
    assert excluded_pairs("none", bonds, angles) == set()
    assert excluded_pairs("exclude_12", bonds, angles) == {(0, 1), (1, 2)}
    assert excluded_pairs("exclude_12_13", bonds, angles) == {(0, 1), (1, 2), (0, 2)}
    with pytest.raises(ValueError, match="nonbonded_exclusions must be one of"):
        excluded_pairs("all", bonds, angles)


def test_one_four_pairs_come_from_the_torsion_ends():
    assert one_four_pairs([(3, 1, 2, 0), (0, 1, 2, 4)]) == {(0, 3), (0, 4)}


def test_select_pairs_scales_and_masks():
    """Chain 0-1-2-3-4: 1-2 and 1-3 excluded, 1-4 scaled, the rest full; atom 4 has no LJ."""
    positions, i, j = _chain()
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4)]
    angles = [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    excluded = pair_keys(excluded_pairs("exclude_12_13", bonds, angles), 5)
    one_four = pair_keys({(0, 3), (1, 4)}, 5)
    lj_atoms = np.array([True, True, True, True, False])
    pairs = select_pairs(Cell(30.0, 30.0, 30.0), positions, i, j, excluded_keys=excluded, one_four_keys=one_four,
                         lj_14_scale=0.5, coulomb_14_scale=0.25, electrostatics=True, cutoff=None,
                         label="Test", lj_atoms=lj_atoms)
    got = {(int(a), int(b)): (float(l), float(c)) for a, b, l, c in zip(pairs.i, pairs.j, pairs.lj_scale, pairs.coulomb_scale)}
    assert got == {(0, 3): (0.5, 0.25), (0, 4): (0.0, 1.0), (1, 4): (0.0, 0.25)}


def test_select_pairs_refuses_coincident_atoms_with_the_label():
    positions = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="Test Lennard-Jones pair has zero atom-atom distance"):
        select_pairs(Cell(10.0, 10.0, 10.0), positions, np.array([0]), np.array([1]),
                     excluded_keys=np.array([], dtype=np.int64), one_four_keys=np.array([], dtype=np.int64),
                     lj_14_scale=1.0, coulomb_14_scale=1.0, electrostatics=False, cutoff=None, label="Test")


def test_coulomb_energy_sums_the_scaled_plain_pairs():
    positions, i, j = _chain()
    charges = np.array([0.4, -0.4, 0.3, -0.2, -0.1])
    pairs = select_pairs(Cell(30.0, 30.0, 30.0), positions, i, j, excluded_keys=np.array([], dtype=np.int64),
                         one_four_keys=pair_keys({(0, 3)}, 5), lj_14_scale=1.0, coulomb_14_scale=0.5,
                         electrostatics=True, cutoff=None, label="Test")
    energy, forces, virial = coulomb_energy(5, pairs, charges, "plain", 0.2, None)
    expected = 0.0
    for a, b in zip(i, j):
        scale = 0.5 if (a, b) == (0, 3) else 1.0
        e, _f = coulomb_plain((positions[a] - positions[b])[None, :], np.array([scale * charges[a] * charges[b]]))
        expected += float(e[0])
    assert energy == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)
