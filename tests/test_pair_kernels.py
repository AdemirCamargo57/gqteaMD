"""Vectorized pair kernels: forces are minus the energy gradient, and reduce_pairs sums correctly."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2
from gqteaMD.forces.pair_kernels import (
    coulomb_plain,
    lennard_jones_12_6,
    pair_displacements,
    reduce_pairs,
    uff_lennard_jones,
)


def _vectors(n=25, seed=3, low=2.6, high=8.0):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return directions * rng.uniform(low, high, n)[:, None]


def _assert_force_is_minus_gradient(kernel, d, *params):
    _energy, force = kernel(d, *params)
    h = 1.0e-6
    for axis in range(3):
        up, down = d.copy(), d.copy()
        up[:, axis] += h
        down[:, axis] -= h
        numeric = -(kernel(up, *params)[0] - kernel(down, *params)[0]) / (2.0 * h)
        np.testing.assert_allclose(force[:, axis], numeric, rtol=1e-6, atol=1e-9)


def test_kernel_forces_are_minus_the_energy_gradient():
    d = _vectors()
    n = len(d)
    rng = np.random.default_rng(4)
    _assert_force_is_minus_gradient(lennard_jones_12_6, d, rng.uniform(0.005, 0.02, n), rng.uniform(3.0, 3.8, n))
    _assert_force_is_minus_gradient(uff_lennard_jones, d, rng.uniform(3.0, 4.0, n), rng.uniform(0.002, 0.01, n))
    _assert_force_is_minus_gradient(uff_lennard_jones, d, rng.uniform(3.0, 4.0, n), rng.uniform(0.002, 0.01, n), 9.0)
    _assert_force_is_minus_gradient(coulomb_plain, d, rng.uniform(-0.5, 0.5, n))


def test_kernels_at_their_known_points():
    sigma, epsilon = 3.4, 0.0104
    minimum = np.array([[2.0 ** (1.0 / 6.0) * sigma, 0.0, 0.0]])
    energy, force = lennard_jones_12_6(minimum, np.array([epsilon]), np.array([sigma]))
    assert energy[0] == pytest.approx(-epsilon) and np.allclose(force, 0.0, atol=1e-15)

    x, depth = 3.85, 0.0045
    energy, force = uff_lennard_jones(np.array([[0.0, x, 0.0]]), np.array([x]), np.array([depth]))
    assert energy[0] == pytest.approx(-depth) and np.allclose(force, 0.0, atol=1e-15)
    at_cutoff = uff_lennard_jones(np.array([[0.0, 0.0, 9.0]]), np.array([x]), np.array([depth]), 9.0)[0]
    assert at_cutoff[0] == pytest.approx(0.0, abs=1e-15)

    energy, force = coulomb_plain(np.array([[0.0, 0.0, 5.0]]), np.array([-1.0]))
    assert energy[0] == pytest.approx(-COULOMB_EV_ANGSTROM_PER_E2 / 5.0)
    assert force[0, 2] == pytest.approx(-COULOMB_EV_ANGSTROM_PER_E2 / 25.0)  # attraction pulls i toward j


def test_reduce_pairs_matches_a_loop():
    rng = np.random.default_rng(5)
    natoms = 7
    i, j = np.triu_indices(natoms, k=1)
    d = rng.normal(size=(i.size, 3))
    pair_energy = rng.normal(size=i.size)
    pair_force = rng.normal(size=(i.size, 3))
    energy, forces, virial = reduce_pairs(natoms, i, j, d, pair_energy, pair_force)

    expected_forces = np.zeros((natoms, 3))
    expected_virial = np.zeros((3, 3))
    for p in range(i.size):
        expected_forces[i[p]] += pair_force[p]
        expected_forces[j[p]] -= pair_force[p]
        expected_virial += np.outer(d[p], pair_force[p])
    assert energy == pytest.approx(float(np.sum(pair_energy)))
    np.testing.assert_allclose(forces, expected_forces, atol=1e-14)
    np.testing.assert_allclose(virial, expected_virial, atol=1e-13)


def test_reduce_pairs_without_pairs():
    empty = np.zeros(0, dtype=np.intp)
    energy, forces, virial = reduce_pairs(4, empty, empty, np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    assert energy == 0.0 and forces.shape == (4, 3) and not forces.any() and not virial.any()


def test_pair_displacements_use_the_minimum_image():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]])
    d = pair_displacements(cell, positions, np.array([0]), np.array([1]))
    np.testing.assert_allclose(d, [[1.0, 0.0, 0.0]])


def test_dsf_force_is_minus_the_energy_gradient():
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    d = _vectors(high=8.5)
    charge_products = np.random.default_rng(6).uniform(-0.5, 0.5, len(d))
    _assert_force_is_minus_gradient(coulomb_dsf, d, charge_products, 0.2, 9.0)
    _assert_force_is_minus_gradient(coulomb_dsf, d, charge_products, 0.0, 9.0)


def test_dsf_energy_and_force_vanish_at_the_cutoff():
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    energy, force = coulomb_dsf(np.array([[0.0, 9.0, 0.0]]), np.array([0.7]), 0.25, 9.0)
    assert energy[0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(force, 0.0, atol=1e-12)
    inside, _ = coulomb_dsf(np.array([[0.0, 8.99, 0.0]]), np.array([0.7]), 0.25, 9.0)
    assert abs(inside[0]) < 1e-5  # the energy approaches zero quadratically


def test_dsf_without_damping_is_shifted_force_coulomb():
    """alpha = 0: E = k q_i q_j (1/r - 1/R_c + (r - R_c)/R_c^2)."""
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    r, cutoff = 4.0, 9.0
    energy, force = coulomb_dsf(np.array([[r, 0.0, 0.0]]), np.array([-0.8]), 0.0, cutoff)
    k = COULOMB_EV_ANGSTROM_PER_E2 * -0.8
    assert energy[0] == pytest.approx(k * (1.0 / r - 1.0 / cutoff + (r - cutoff) / cutoff**2), rel=1e-12)
    assert force[0, 0] == pytest.approx(k * (1.0 / r**2 - 1.0 / cutoff**2), rel=1e-12)


def test_tail_correction_matches_the_single_type_formulas():
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    n, eps, sigma, cutoff, volume = 256, 0.0104, 3.40, 10.0, 12000.0
    energy, pressure = lj_tail_correction(np.array([n]), np.array([[eps]]), np.array([[sigma]]), cutoff, volume)
    rho, x3 = n / volume, (sigma / cutoff) ** 3
    assert energy == pytest.approx(8.0 / 3.0 * np.pi * n * rho * eps * sigma**3 * (x3**3 / 3.0 - x3), rel=1e-12)
    assert pressure == pytest.approx(16.0 / 3.0 * np.pi * rho**2 * eps * sigma**3 * (2.0 / 3.0 * x3**3 - x3), rel=1e-12)


def test_tail_correction_of_two_identical_types_is_that_of_one():
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    one = lj_tail_correction(np.array([100]), np.array([[0.01]]), np.array([[3.4]]), 9.0, 8000.0)
    two = lj_tail_correction(np.array([60, 40]), np.full((2, 2), 0.01), np.full((2, 2), 3.4), 9.0, 8000.0)
    assert two == pytest.approx(one, rel=1e-12)
