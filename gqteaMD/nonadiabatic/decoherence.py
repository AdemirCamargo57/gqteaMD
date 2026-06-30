"""Decoherence corrections for fewest-switches surface hopping.

Pure FSSH propagates a single coherent electronic wavefunction along the whole
trajectory, which overestimates coherence between states that have physically
separated onto different surfaces. The corrections here damp the amplitudes of
the inactive states toward zero with a state-pair decoherence time and rescale
the active amplitude to preserve the total norm, following Granucci and Persico,
J. Chem. Phys. 126, 134114 (2007). Two variants are offered, matching the
options exposed by Newton-X:

* :class:`SDMDecoherence` -- simplified decay of mixing; the decoherence time
  depends on the energy gap and the nuclear kinetic energy.
* :class:`ODCDecoherence` -- the same energy-gap time, additionally gated by the
  instantaneous wavefunction overlap so that decoherence is suppressed while
  states are strongly mixed near a crossing.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import HBAR_EV_FS
from gqteaMD.nonadiabatic.base import ElectronicResult

# Granucci-Persico decoherence constant C = 0.1 hartree, expressed in eV.
DEFAULT_DECOHERENCE_C_EV = 0.1 * 27.211386245988


class DecoherenceCorrection(Protocol):
    """Interface for damping electronic coherences each nuclear step."""

    def apply(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        electronic: ElectronicResult,
        system: System,
        state: State,
        dt_fs: float,
    ) -> np.ndarray:
        """Return amplitudes with inter-state coherences damped."""


class NoDecoherence:
    """Identity correction: leave the amplitudes untouched (pure FSSH)."""

    def apply(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        electronic: ElectronicResult,
        system: System,
        state: State,
        dt_fs: float,
    ) -> np.ndarray:
        """Return the amplitudes unchanged."""
        return np.asarray(amplitudes, dtype=complex)


def _decay_of_mixing(
    amplitudes: np.ndarray,
    active_state: int,
    decoherence_times: np.ndarray,
    dt_fs: float,
) -> np.ndarray:
    """Damp inactive amplitudes by ``exp(-dt/tau)`` and renormalize the active one."""
    coefficients = np.asarray(amplitudes, dtype=complex).copy()
    active_population = float(np.abs(coefficients[active_state]) ** 2)
    if active_population <= 0.0:
        return coefficients

    inactive_population = 0.0
    for state_index in range(coefficients.shape[0]):
        if state_index == active_state:
            continue
        scale = np.exp(-dt_fs / decoherence_times[state_index])
        coefficients[state_index] *= scale
        inactive_population += float(np.abs(coefficients[state_index]) ** 2)

    remaining = 1.0 - inactive_population
    if remaining <= 0.0:
        return coefficients
    coefficients[active_state] *= np.sqrt(remaining / active_population)
    return coefficients


class SDMDecoherence:
    """Granucci-Persico simplified decay of mixing (SDM)."""

    def __init__(self, c_ev: float = DEFAULT_DECOHERENCE_C_EV):
        """Store the decoherence energy constant ``C`` in electronvolts."""
        self.c_ev = float(c_ev)

    def _decoherence_times(
        self,
        active_state: int,
        electronic: ElectronicResult,
        kinetic_energy_ev: float,
    ) -> np.ndarray:
        """Return tau_aj = (hbar/|dE|)(1 + C/E_kin) for each inactive state."""
        energies = np.asarray(electronic.energies, dtype=float)
        gaps = np.abs(energies - energies[active_state])
        times = np.full(energies.shape[0], np.inf)
        if kinetic_energy_ev <= 0.0:
            return times
        prefactor = 1.0 + self.c_ev / kinetic_energy_ev
        for state_index in range(energies.shape[0]):
            if state_index == active_state or gaps[state_index] == 0.0:
                continue
            times[state_index] = (HBAR_EV_FS / gaps[state_index]) * prefactor
        return times

    def apply(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        electronic: ElectronicResult,
        system: System,
        state: State,
        dt_fs: float,
    ) -> np.ndarray:
        """Damp coherences using energy-gap and kinetic-energy decoherence times."""
        kinetic = state.kinetic_energy(system.masses)
        times = self._decoherence_times(active_state, electronic, kinetic)
        return _decay_of_mixing(amplitudes, active_state, times, dt_fs)


class ODCDecoherence(SDMDecoherence):
    """Overlap-driven decoherence: SDM gated by the wavefunction overlap.

    The energy-gap decoherence time is divided by the diagonal time-overlap of
    each inactive state, so decoherence slows (longer time) wherever a state is
    losing its identity across the step (small diagonal overlap, i.e. near a
    crossing) and proceeds at the SDM rate where states are well separated.
    """

    def apply(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        electronic: ElectronicResult,
        system: System,
        state: State,
        dt_fs: float,
    ) -> np.ndarray:
        """Damp coherences using overlap-gated energy-gap decoherence times."""
        kinetic = state.kinetic_energy(system.masses)
        times = self._decoherence_times(active_state, electronic, kinetic)
        overlap = electronic.metadata.get("self_overlap_diagonal")
        if overlap is not None:
            diagonal = np.clip(np.abs(np.asarray(overlap, dtype=float)), 1e-3, 1.0)
            times = times / diagonal
        return _decay_of_mixing(amplitudes, active_state, times, dt_fs)
