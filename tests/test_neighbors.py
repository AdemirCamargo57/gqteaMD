"""Pair search and the Verlet neighbor list, also under box rescaling."""

from itertools import combinations

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.forces.neighbors import VerletList, minimum_image_pairs


def _brute(cell, positions, radius):
    found = set()
    for a, b in combinations(range(len(positions)), 2):
        d = cell.minimum_image_displacement(positions[a] - positions[b])
        if float(np.dot(d, d)) <= radius * radius:
            found.add((a, b))
    return found


def _listed(i, j):
    return set(zip(i.tolist(), j.tolist()))


def _random_box(n=120, box=14.0, seed=0):
    rng = np.random.default_rng(seed)
    return Cell(box, box * 1.1, box * 0.9), rng.uniform(0.0, box, (n, 3))


def test_minimum_image_pairs_equals_brute_force():
    cell, positions = _random_box()
    i, j = minimum_image_pairs(cell, positions, 5.0)
    assert _listed(i, j) == _brute(cell, positions, 5.0)
    assert np.all(i < j) and i.dtype == np.intp


def test_radius_past_half_the_box_and_a_non_periodic_axis():
    cell = Cell(10.0, 10.0, 10.0, periodic=(True, False, True))
    positions = np.random.default_rng(1).uniform(0.0, 10.0, (40, 3))
    i, j = minimum_image_pairs(cell, positions, 7.5)
    assert _listed(i, j) == _brute(cell, positions, 7.5)


def test_row_blocks_give_the_same_pairs_in_the_same_order(monkeypatch):
    import gqteaMD.forces.neighbors as neighbors

    cell, positions = _random_box(n=60)
    whole = minimum_image_pairs(cell, positions, 6.0)
    monkeypatch.setattr(neighbors, "_BLOCK_PAIRS", 100)  # many small row blocks
    blocked = minimum_image_pairs(cell, positions, 6.0)
    np.testing.assert_array_equal(whole[0], blocked[0])
    np.testing.assert_array_equal(whole[1], blocked[1])


def test_no_pairs():
    cell = Cell(10.0, 10.0, 10.0)
    for positions in (np.zeros((1, 3)), np.zeros((0, 3)), np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])):
        i, j = minimum_image_pairs(cell, positions, 1.0)
        assert i.size == 0 and j.size == 0


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="cutoff"):
        VerletList(0.0, 1.0)
    with pytest.raises(ValueError, match="skin"):
        VerletList(4.0, -1.0)


def test_the_list_is_reused_until_an_atom_moves_half_the_skin():
    cell, positions = _random_box()
    neighbor_list = VerletList(4.0, 1.0)
    neighbor_list.pairs(cell, positions)
    assert neighbor_list.rebuilds == 1
    moved = positions.copy()
    moved[0, 0] += 0.49
    neighbor_list.pairs(cell, moved)
    assert neighbor_list.rebuilds == 1
    moved[0, 0] += 0.02
    neighbor_list.pairs(cell, moved)
    assert neighbor_list.rebuilds == 2
    neighbor_list.pairs(cell, moved[:-1])  # another atom count
    assert neighbor_list.rebuilds == 3


def test_the_list_follows_box_rescaling():
    """Scaling box and atoms together moves no atom relative to the box but brings far pairs
    closer: the list must be rebuilt exactly when (cutoff + skin) * s < cutoff (here s < 0.8)."""
    cell, positions = _random_box()
    neighbor_list = VerletList(4.0, 1.0)
    neighbor_list.pairs(cell, positions)
    for scale, rebuilds in ((1.05, 1), (0.85, 1), (0.79, 2)):
        scaled_cell = Cell(*(cell.lengths * scale))
        i, j = neighbor_list.pairs(scaled_cell, positions * scale)
        assert neighbor_list.rebuilds == rebuilds
        assert _brute(scaled_cell, positions * scale, 4.0) <= _listed(i, j)


def test_the_list_never_misses_a_pair_under_random_motion_and_rescaling():
    rng = np.random.default_rng(7)
    cell, positions = _random_box(n=80, box=12.0)
    neighbor_list = VerletList(3.5, 1.0)
    for _ in range(60):
        positions = positions + rng.normal(0.0, 0.08, positions.shape)
        scale = float(np.exp(rng.normal(0.0, 0.01)))
        cell, positions = Cell(*(cell.lengths * scale)), positions * scale
        i, j = neighbor_list.pairs(cell, positions)
        assert _brute(cell, positions, 3.5) <= _listed(i, j)
    assert 1 < neighbor_list.rebuilds < 60


def test_listed_pairs_are_read_only():
    """Callers get the list's own arrays; writing into them would corrupt the cached list."""
    cell, positions = _random_box()
    i, j = VerletList(4.0, 1.0).pairs(cell, positions)
    with pytest.raises(ValueError):
        i[0] = 1
    with pytest.raises(ValueError):
        j[0] = 1
