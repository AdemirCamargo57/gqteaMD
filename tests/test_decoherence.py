"""Tests for the surface-hopping decoherence corrections."""

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.nonadiabatic.base import ElectronicResult
from gqteaMD.nonadiabatic.decoherence import NoDecoherence, ODCDecoherence, SDMDecoherence


def _system() -> System:
    """Single moving atom so the kinetic energy is non-zero for decoherence times."""
    return System(["X"], np.array([1.0]), Cell(50.0, 50.0, 50.0, periodic=(False, False, False)))


def _state(velocity: float = 0.05) -> State:
    """A moving state carrying equal-weight coherent amplitudes on two states."""
    amplitudes = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    return State(
        positions=np.zeros((1, 3)),
        velocities=np.array([[velocity, 0.0, 0.0]]),
        forces=np.zeros((1, 3)),
        active_state=0,
        amplitudes=amplitudes,
    )


def _electronic() -> ElectronicResult:
    """Two well-separated states with a placeholder self-overlap diagonal for ODC."""
    return ElectronicResult(
        energies=np.array([-0.5, 0.5]),
        forces=np.zeros((1, 3)),
        active_state=0,
        metadata={"self_overlap_diagonal": np.array([0.99, 0.99])},
    )


def test_no_decoherence_is_identity():
    """The null correction returns the amplitudes unchanged."""
    state = _state()
    result = NoDecoherence().apply(state.amplitudes, 0, _electronic(), _system(), state, dt_fs=0.5)
    np.testing.assert_array_equal(result, state.amplitudes)


def test_sdm_damps_inactive_state_and_preserves_norm():
    """SDM shrinks the inactive amplitude and keeps the total norm at one."""
    system, state, electronic = _system(), _state(), _electronic()
    correction = SDMDecoherence()

    amplitudes = state.amplitudes
    inactive_before = abs(amplitudes[1])
    for _ in range(50):
        amplitudes = correction.apply(amplitudes, 0, electronic, system, state.with_updates(amplitudes=amplitudes), 0.5)

    assert abs(amplitudes[1]) < inactive_before
    np.testing.assert_allclose(np.sum(np.abs(amplitudes) ** 2), 1.0, atol=1e-10)


def test_sdm_active_population_grows_toward_one():
    """Repeated SDM steps drive the active-state population toward unity."""
    system, state, electronic = _system(), _state(), _electronic()
    correction = SDMDecoherence()
    amplitudes = state.amplitudes
    for _ in range(200):
        amplitudes = correction.apply(amplitudes, 0, electronic, system, state.with_updates(amplitudes=amplitudes), 0.5)
    assert abs(amplitudes[0]) ** 2 > 0.99


def test_odc_overlap_gating_slows_decoherence():
    """ODC with a small diagonal overlap decoheres slower than plain SDM."""
    system, state = _system(), _state()
    sdm_electronic = _electronic()
    odc_electronic = ElectronicResult(
        energies=np.array([-0.5, 0.5]),
        forces=np.zeros((1, 3)),
        active_state=0,
        metadata={"self_overlap_diagonal": np.array([0.2, 0.2])},
    )

    sdm_amplitude = SDMDecoherence().apply(state.amplitudes, 0, sdm_electronic, system, state, 0.5)
    odc_amplitude = ODCDecoherence().apply(state.amplitudes, 0, odc_electronic, system, state, 0.5)

    # Smaller overlap -> longer decoherence time -> inactive amplitude damped less.
    assert abs(odc_amplitude[1]) > abs(sdm_amplitude[1])
