"""Tests for electronic-amplitude propagation and hopping probabilities."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.nonadiabatic.amplitudes import (
    LocalDiabatizationPropagator,
    NACVectorPropagator,
    propagate_amplitudes,
)
from gqteaMD.nonadiabatic.models import TullyModelProvider


def test_propagation_conserves_norm():
    """The TDSE propagator is unitary, so the amplitude norm is preserved."""
    rng = np.random.default_rng(0)
    amplitudes = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    amplitudes /= np.linalg.norm(amplitudes)
    energies = np.array([-1.0, 0.2, 1.3])
    coupling = rng.standard_normal((3, 3))
    sigma = coupling - coupling.T  # antisymmetric

    propagated, _ = propagate_amplitudes(
        amplitudes, 0, energies, energies, sigma, sigma, dt_fs=0.5, substeps=200
    )
    np.testing.assert_allclose(np.linalg.norm(propagated), 1.0, atol=1e-8)


def test_constant_coupling_gives_rabi_oscillation():
    """Two degenerate states with constant coupling Rabi-oscillate analytically."""
    omega = 0.3
    sigma = np.array([[0.0, omega], [-omega, 0.0]])
    energies = np.zeros(2)
    amplitudes = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    dt = 1.7

    propagated, _ = propagate_amplitudes(
        amplitudes, 0, energies, energies, sigma, sigma, dt_fs=dt, substeps=400
    )
    np.testing.assert_allclose(abs(propagated[0]) ** 2, np.cos(omega * dt) ** 2, atol=1e-6)
    np.testing.assert_allclose(abs(propagated[1]) ** 2, np.sin(omega * dt) ** 2, atol=1e-6)


def test_hopping_probability_is_non_negative_and_zero_on_active():
    """Fewest-switches probabilities are non-negative with no self-hop term."""
    omega = 0.5
    sigma = np.array([[0.0, omega], [-omega, 0.0]])
    energies = np.array([0.0, 0.1])
    amplitudes = np.array([1.0 + 0.0j, 0.0 + 0.0j])

    _, probabilities = propagate_amplitudes(
        amplitudes, 0, energies, energies, sigma, sigma, dt_fs=0.2, substeps=100
    )
    assert probabilities[0] == 0.0
    assert np.all(probabilities >= 0.0)
    assert probabilities[1] > 0.0


def test_propagators_agree_on_smooth_region():
    """NAC-vector and local-diabatization schemes agree away from a crossing."""
    provider = TullyModelProvider("tully1")
    system = System(["X"], np.array([1.0]), Cell(200.0, 200.0, 200.0, periodic=(False, False, False)))
    velocity = np.array([[0.02, 0.0, 0.0]])
    dt = 0.5

    previous = provider.compute_electronic(system, State(np.array([[-1.5, 0.0, 0.0]]), velocity, np.zeros((1, 3))))
    current_position = np.array([[-1.5 + velocity[0, 0] * dt, 0.0, 0.0]])
    current = provider.compute_electronic(system, State(current_position, velocity, np.zeros((1, 3))))

    amplitudes = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    nac_result, _ = NACVectorPropagator(200).propagate(amplitudes, 0, previous, current, velocity, velocity, dt)
    ld_result, _ = LocalDiabatizationPropagator(200).propagate(amplitudes, 0, previous, current, velocity, velocity, dt)

    np.testing.assert_allclose(np.abs(nac_result) ** 2, np.abs(ld_result) ** 2, atol=5e-3)
