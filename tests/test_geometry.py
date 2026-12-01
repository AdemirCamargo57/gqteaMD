"""Vectorized harmonic bonds and angles: energy, analytic forces, virial."""

from types import SimpleNamespace

import numpy as np
import pytest
from virial_checks import strain_virial_diagonal

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.geometry import dihedral_angles, harmonic_angles, harmonic_bonds, periodic_torsions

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
            energy = (harmonic_bonds(system.cell, state.positions, BOND_I, BOND_J, BOND_K, BOND_R0)[0] if kind == "bonds"
                      else harmonic_angles(system.cell, state.positions, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0)[0])
            return SimpleNamespace(energy=energy)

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


DIHEDRAL_POSITIONS = np.array([
    [3.0, 4.0, 5.0], [3.9, 4.3, 5.2], [4.6, 5.2, 4.8], [5.7, 5.0, 5.3],   # one chain
    [11.6, 6.0, 6.0], [0.45, 6.3, 6.2], [1.2, 7.1, 5.6], [2.1, 7.0, 6.4],  # straddles x = 0 / 12
])
QUADS = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [3, 2, 1, 0]])


def test_dihedral_angles_match_the_uff_scalar_form():
    from gqteaMD.forces.uff import _dihedral_gradient_scalar_reference as reference

    phi, gradient, valid = dihedral_angles(CELL, DIHEDRAL_POSITIONS, *QUADS.T)
    system = System(["A"] * 8, np.ones(8), CELL)
    assert valid.all()
    for row, quad in enumerate(QUADS):
        ref_phi, ref_gradient = reference(system, DIHEDRAL_POSITIONS, tuple(quad))
        assert phi[row] == pytest.approx(ref_phi, abs=1e-12)
        np.testing.assert_allclose(gradient[row], ref_gradient, atol=1e-12)
    assert phi[2] == pytest.approx(phi[0], abs=1e-12)  # i-j-k-l and l-k-j-i: same angle


def test_trans_is_pi_and_cis_is_zero():
    trans = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, -1.0, 0.0]]) + 5.0
    cis = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.0, 0.0]]) + 5.0
    one = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    assert abs(dihedral_angles(CELL, trans, *one)[0][0]) == pytest.approx(np.pi, abs=1e-12)
    assert dihedral_angles(CELL, cis, *one)[0][0] == pytest.approx(0.0, abs=1e-12)


def _torsion_energy(positions):
    i, j, k, l = (np.repeat(QUADS[:2, c], 2) for c in range(4))  # two terms per dihedral
    k_const = np.array([0.05, -0.02, 0.03, 0.01])
    n = np.array([1, 3, 2, 3])
    phase = np.radians([0.0, 180.0, 180.0, 30.0])
    return periodic_torsions(CELL, positions, i, j, k, l, k_const, n, phase)


def test_torsion_forces_are_minus_the_energy_gradient():
    _e, forces, _w = _torsion_energy(DIHEDRAL_POSITIONS)
    h = 1.0e-6
    numeric = np.zeros_like(DIHEDRAL_POSITIONS)
    for a in range(len(DIHEDRAL_POSITIONS)):
        for axis in range(3):
            plus, minus = DIHEDRAL_POSITIONS.copy(), DIHEDRAL_POSITIONS.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            numeric[a, axis] = -(_torsion_energy(plus)[0] - _torsion_energy(minus)[0]) / (2 * h)
    np.testing.assert_allclose(forces, numeric, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


def test_torsion_virial_matches_the_box_strain_derivative():
    provider = SimpleNamespace(compute=lambda system, state: SimpleNamespace(energy=_torsion_energy_in(system, state)))
    system = System(["A"] * 8, np.ones(8), CELL)
    state = State(DIHEDRAL_POSITIONS, np.zeros_like(DIHEDRAL_POSITIONS), np.zeros_like(DIHEDRAL_POSITIONS))
    virial = _torsion_energy(DIHEDRAL_POSITIONS)[2]
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def _torsion_energy_in(system, state):
    i, j, k, l = (np.repeat(QUADS[:2, c], 2) for c in range(4))
    return periodic_torsions(system.cell, state.positions, i, j, k, l, np.array([0.05, -0.02, 0.03, 0.01]),
                             np.array([1, 3, 2, 3]), np.radians([0.0, 180.0, 180.0, 30.0]))[0]


def test_collinear_atoms_give_no_force_and_no_nan():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 1.0, 0.0]]) + 5.0
    one = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    _phi, gradient, valid = dihedral_angles(CELL, line, *one)
    assert not valid[0] and not gradient.any()
    energy, forces, virial = periodic_torsions(CELL, line, *one, np.array([0.1]), np.array([3]), np.array([0.0]))
    assert np.isfinite(energy) and not forces.any() and not virial.any()


def test_zero_central_bond_is_an_error():
    bad = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]) + 5.0
    with pytest.raises(ValueError, match="Classical dihedral has zero central-bond distance"):
        dihedral_angles(CELL, bad, np.array([0]), np.array([1]), np.array([2]), np.array([3]))


def test_empty_torsion_list_gives_zero():
    none = np.array([], dtype=int)
    energy, forces, virial = periodic_torsions(CELL, DIHEDRAL_POSITIONS, none, none, none, none,
                                               np.array([]), np.array([], dtype=int), np.array([]))
    assert energy == 0.0 and not forces.any() and not virial.any()


def test_angles_near_linear_keep_their_precision():
    """theta = 179.999 degrees: the atan2 form gives it to ~1e-12 rad (arccos loses ~1e-8)."""
    theta = np.radians(179.999)
    positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [np.cos(theta), np.sin(theta), 0.0]]) + 5.0
    k_const, theta0 = np.array([2.0]), np.array([np.radians(170.0)])
    energy = harmonic_angles(CELL, positions, np.array([0]), np.array([1]), np.array([2]), k_const, theta0)[0]
    assert energy == pytest.approx(0.5 * 2.0 * (theta - theta0[0]) ** 2, rel=1e-10)
