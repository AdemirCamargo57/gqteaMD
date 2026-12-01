"""Vectorized harmonic bonds and angles: energy, analytic forces, virial."""

import numpy as np
import pytest
from virial_checks import strain_virial_diagonal

from gqteaMD.core.cell import Cell
from gqteaMD.forces.geometry import harmonic_angles, harmonic_bonds

CELL = Cell(12.0, 12.0, 12.0)
# two bent triatomics; the second straddles the x = 0 / x = 12 face
POSITIONS = np.array([
    [3.00, 4.00, 5.00], [3.95, 4.10, 5.05], [4.20, 5.00, 5.40],
    [11.70, 6.00, 6.00], [0.55, 6.20, 6.10], [0.80, 7.10, 5.70],
])
BOND_I, BOND_J = np.array([0, 1, 3, 4]), np.array([1, 2, 4, 5])
BOND_K, BOND_R0 = np.array([40.0, 35.0, 40.0, 35.0]), np.array([1.0, 1.1, 1.0, 1.1])
ANG_I, ANG_J, ANG_K = np.array([0, 3]), np.array([1, 4]), np.array([2, 5])
ANG_KC, ANG_T0 = np.array([3.0, 4.0]), np.radians([104.5, 109.0])


def _energy(positions, kind):
    if kind == "bonds":
        return harmonic_bonds(CELL, positions, BOND_I, BOND_J, BOND_K, BOND_R0)[0]
    return harmonic_angles(CELL, positions, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0)[0]


@pytest.mark.parametrize("kind", ["bonds", "angles"])
def test_forces_are_minus_the_energy_gradient(kind):
    _e, forces, _w = (harmonic_bonds(CELL, POSITIONS, BOND_I, BOND_J, BOND_K, BOND_R0) if kind == "bonds"
                      else harmonic_angles(CELL, POSITIONS, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0))
    h = 1.0e-6
    numeric = np.zeros_like(POSITIONS)
    for a in range(len(POSITIONS)):
        for axis in range(3):
            plus, minus = POSITIONS.copy(), POSITIONS.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            numeric[a, axis] = -(_energy(plus, kind) - _energy(minus, kind)) / (2 * h)
    np.testing.assert_allclose(forces, numeric, rtol=1e-6, atol=1e-7)


def test_angle_energy_is_half_k_delta_squared():
    positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) + 5.0
    energy, forces, _w = harmonic_angles(CELL, positions, np.array([0]), np.array([1]), np.array([2]),
                                         np.array([2.0]), np.radians([100.0]))
    assert energy == pytest.approx(0.5 * 2.0 * np.radians(10.0) ** 2, rel=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize("kind", ["bonds", "angles"])
def test_virial_matches_the_box_strain_derivative(kind):
    class _Provider:
        def compute(self, system, state):
            class _R:
                pass
            r = _R()
            r.energy = (harmonic_bonds(system.cell, state.positions, BOND_I, BOND_J, BOND_K, BOND_R0)[0] if kind == "bonds"
                        else harmonic_angles(system.cell, state.positions, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0)[0])
            return r

    from gqteaMD.core.state import State, System

    system = System(["A"] * 6, np.ones(6), CELL)
    state = State(POSITIONS, np.zeros_like(POSITIONS), np.zeros_like(POSITIONS))
    virial = (harmonic_bonds(CELL, POSITIONS, BOND_I, BOND_J, BOND_K, BOND_R0) if kind == "bonds"
              else harmonic_angles(CELL, POSITIONS, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0))[2]
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(_Provider(), system, state), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def test_empty_term_lists_give_zero():
    none = np.array([], dtype=int)
    for energy, forces, virial in (harmonic_bonds(CELL, POSITIONS, none, none, np.array([]), np.array([])),
                                   harmonic_angles(CELL, POSITIONS, none, none, none, np.array([]), np.array([]))):
        assert energy == 0.0 and not forces.any() and not virial.any()


def test_coincident_atoms_are_an_error():
    positions = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="Classical bond has zero atom-atom distance"):
        harmonic_bonds(CELL, positions, np.array([0]), np.array([1]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="Classical angle has zero atom-atom distance"):
        harmonic_angles(CELL, positions, np.array([2]), np.array([0]), np.array([1]), np.array([1.0]), np.array([1.0]))
