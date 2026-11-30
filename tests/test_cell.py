"""Tests for periodic cell wrapping and minimum-image distances."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell


def test_wrap_tracks_image_shifts():
    """Wrapping should return both wrapped coordinates and image shifts."""
    cell = Cell(10.0, 20.0, 30.0)
    positions = np.array([[11.0, -1.0, 31.0]])
    wrapped, images = cell.wrap(positions)
    np.testing.assert_allclose(wrapped, [[1.0, 19.0, 1.0]])
    np.testing.assert_array_equal(images, [[1, -1, 1]])


def test_minimum_image_displacement():
    """Displacements should fold to the nearest periodic image."""
    cell = Cell(10.0, 10.0, 10.0)
    displacement = np.array([6.0, -6.0, 4.0])
    np.testing.assert_allclose(cell.minimum_image_displacement(displacement), [-4.0, 4.0, 4.0])


def test_max_minimum_image_cutoff_is_half_the_shortest_periodic_side():
    """Only periodic axes limit the cutoff; without any, there is no limit."""
    assert Cell(20.0, 30.0, 40.0).max_minimum_image_cutoff == 10.0
    assert Cell(20.0, 30.0, 40.0, periodic=(False, True, True)).max_minimum_image_cutoff == 15.0
    assert Cell(20.0, 30.0, 40.0, periodic=(False, False, False)).max_minimum_image_cutoff == float("inf")


def test_check_cutoff_accepts_up_to_half_the_box_and_rejects_beyond():
    """A cutoff equal to L/2 is allowed; a longer one is refused with the limit in the message."""
    cell = Cell(20.0, 20.0, 20.0)
    cell.check_cutoff(None, "No cutoff")
    cell.check_cutoff(10.0, "The cutoff")
    with pytest.raises(ValueError, match=r"The cutoff of 10\.5 angstrom exceeds half .*\(10 angstrom"):
        cell.check_cutoff(10.5, "The cutoff")
