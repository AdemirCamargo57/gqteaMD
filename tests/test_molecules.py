"""Molecules from bonds, rebuilt in one piece across periodic box faces."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.molecules import Molecules


def test_molecules_are_the_connected_pieces_of_the_bonds():
    molecules = Molecules(6, [(0, 1), (2, 1), (5, 4)])
    assert molecules.count == 3
    assert molecules.index.tolist() == [0, 0, 0, 1, 2, 2]


def test_a_molecule_across_a_box_face_comes_out_in_one_piece():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [1.2, 5.0, 5.0], [4.0, 4.0, 4.0]])
    molecules = Molecules(4, [(0, 1), (1, 2)])
    local = molecules.local_positions(cell, positions, check=True)
    np.testing.assert_allclose(local[:3, 0], [9.6, 10.4, 11.2])
    np.testing.assert_allclose(local[3], positions[3])
    masses = np.array([1.0, 1.0, 2.0, 5.0])
    centers = molecules.centers(masses, local)
    np.testing.assert_allclose(centers[0], [(9.6 + 10.4 + 2 * 11.2) / 4, 5.0, 5.0])
    np.testing.assert_allclose(molecules.masses(masses), [4.0, 5.0])


def test_center_velocities_are_mass_weighted():
    molecules = Molecules(3, [(0, 1)])
    masses = np.array([1.0, 3.0, 2.0])
    velocities = np.array([[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(molecules.center_velocities(masses, velocities), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_a_molecule_half_as_wide_as_the_box_is_refused_only_when_checked():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[float(k), 5.0, 5.0] for k in range(6)])  # spans 5.0 = half of 10
    molecules = Molecules(6, [(k, k + 1) for k in range(5)])
    molecules.local_positions(cell, positions)  # no check: fine
    with pytest.raises(ValueError, match="at least half the cell length"):
        molecules.local_positions(cell, positions, check=True)


def test_a_ring_through_the_box_is_refused():
    cell = Cell(3.0, 10.0, 10.0)
    positions = np.array([[0.0, 5.0, 5.0], [1.0, 5.0, 5.0], [2.0, 5.0, 5.0]])
    molecules = Molecules(3, [(0, 1), (1, 2), (2, 0)])  # 2-0 closes through the face: an endless chain
    with pytest.raises(ValueError, match="bonded to its own periodic image"):
        molecules.local_positions(cell, positions, check=True)


def test_bonds_are_checked():
    with pytest.raises(ValueError, match="Invalid bond 0-3"):
        Molecules(3, [(0, 3)])
    with pytest.raises(ValueError, match="Invalid bond 1-1"):
        Molecules(3, [(1, 1)])
