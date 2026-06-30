"""Tests for the analytic Tully model electronic providers."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.nonadiabatic.models import (
    TullyModelProvider,
    dual_avoided_crossing,
    extended_coupling,
    single_avoided_crossing,
)


def _single_atom_system() -> System:
    """One inert atom in a large non-periodic box for gas-phase model dynamics."""
    return System(["X"], np.array([1.0]), Cell(200.0, 200.0, 200.0, periodic=(False, False, False)))


def _state_at(x: float, active_state: int = 0, velocity_x: float = 0.0) -> State:
    """Build a state with the atom at coordinate ``x`` along the first axis."""
    return State(
        positions=np.array([[x, 0.0, 0.0]]),
        velocities=np.array([[velocity_x, 0.0, 0.0]]),
        forces=np.zeros((1, 3)),
        active_state=active_state,
    )


def test_model_energies_match_diabatic_eigenvalues():
    """Adiabatic energies should equal the eigenvalues of the diabatic matrix."""
    system = _single_atom_system()
    for model, builder in (
        ("tully1", single_avoided_crossing),
        ("tully2", dual_avoided_crossing),
        ("tully3", extended_coupling),
    ):
        provider = TullyModelProvider(model)
        for x in (-3.0, -0.5, 0.0, 0.5, 3.0):
            result = provider.compute_electronic(system, _state_at(x))
            expected = np.sort(np.linalg.eigvalsh(builder(x)))
            np.testing.assert_allclose(result.energies, expected, atol=1e-12)
            assert result.energies[0] <= result.energies[1]


def test_single_avoided_crossing_gap_and_symmetry():
    """Tully I has a symmetric gap of 2C at the crossing center."""
    provider = TullyModelProvider("tully1")
    result = provider.compute_electronic(_single_atom_system(), _state_at(0.0))
    gap = result.energies[1] - result.energies[0]
    np.testing.assert_allclose(gap, 2 * 0.005, atol=1e-9)
    np.testing.assert_allclose(result.energies.sum(), 0.0, atol=1e-9)


def test_force_matches_energy_finite_difference():
    """The reported active-state force equals minus the energy gradient."""
    provider = TullyModelProvider("tully1")
    system = _single_atom_system()
    x = 0.4
    step = 1e-4
    energy_plus = provider.compute_electronic(system, _state_at(x + step)).energies[0]
    energy_minus = provider.compute_electronic(system, _state_at(x - step)).energies[0]
    expected_force = -(energy_plus - energy_minus) / (2 * step)
    force = provider.compute_electronic(system, _state_at(x)).forces[0, 0]
    np.testing.assert_allclose(force, expected_force, atol=1e-4)


def test_coupling_peaks_near_the_crossing():
    """The nonadiabatic coupling is largest at the avoided crossing."""
    provider = TullyModelProvider("tully1")
    system = _single_atom_system()
    coupling_center = abs(provider.compute_electronic(system, _state_at(0.0)).nac_vector(0, 1)[0, 0])
    coupling_far = abs(provider.compute_electronic(system, _state_at(4.0)).nac_vector(0, 1)[0, 0])
    assert coupling_center > 10.0 * coupling_far


def test_force_adapter_reports_active_state_energy():
    """The ForceProvider adapter exposes the active surface and caches the result."""
    provider = TullyModelProvider("tully2")
    system = _single_atom_system()
    lower = provider.compute(system, _state_at(0.0, active_state=0))
    upper = provider.compute(system, _state_at(0.0, active_state=1))
    assert upper.energy > lower.energy
    assert provider.last_result is not None
    assert provider.last_result.active_state == 1
