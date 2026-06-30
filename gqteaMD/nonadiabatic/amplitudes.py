"""Electronic-amplitude propagators for fewest-switches surface hopping.

Both schemes reduce the step to the same task: build the real, antisymmetric
time-derivative coupling matrix ``sigma_jk = <phi_j|d/dt|phi_k>`` at the start
and end of the nuclear step, then integrate the electronic Schrodinger equation

    c_dot = -(i/hbar) E * c - sigma @ c

across a number of electronic sub-steps with a fourth-order Runge-Kutta scheme,
accumulating the fewest-switches flux into each target state. They differ only in
how ``sigma`` is obtained:

* :class:`NACVectorPropagator` contracts explicit nonadiabatic coupling vectors
  ``d_jk`` with the nuclear velocities (the classic Tully 1990 prescription).
* :class:`LocalDiabatizationPropagator` derives ``sigma`` from orthonormalized
  wavefunction time-overlap matrices, ``sigma ~= (S - S^T) / (2 dt)``. Because it
  never touches the individual coupling vectors -- which diverge at conical
  intersections -- it stays numerically stable through surface crossings, which
  is why Newton-X adopts it as the default.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from gqteaMD.core.units import HBAR_EV_FS
from gqteaMD.nonadiabatic.base import ElectronicResult


def _inverse_sqrt_spd(matrix: np.ndarray) -> np.ndarray:
    """Return ``matrix**(-1/2)`` for a symmetric positive-definite ``matrix``."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    return (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T


def propagate_amplitudes(
    amplitudes: np.ndarray,
    active_state: int,
    energies_start: np.ndarray,
    energies_end: np.ndarray,
    sigma_start: np.ndarray,
    sigma_end: np.ndarray,
    dt_fs: float,
    substeps: int,
    hbar_ev_fs: float = HBAR_EV_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the electronic TDSE over one nuclear step.

    Energies and couplings are linearly interpolated between the supplied
    start and end values. Returns the propagated amplitudes and the
    non-negative fewest-switches hopping probabilities ``g[j]`` for a hop from
    ``active_state`` to each state ``j`` (with ``g[active_state] = 0``).
    """
    coefficients = np.asarray(amplitudes, dtype=complex).copy()
    n_states = coefficients.shape[0]
    energies_start = np.asarray(energies_start, dtype=float)
    energies_end = np.asarray(energies_end, dtype=float)
    sigma_start = np.asarray(sigma_start, dtype=float)
    sigma_end = np.asarray(sigma_end, dtype=float)

    initial_active_population = float(np.abs(coefficients[active_state]) ** 2)
    flux = np.zeros(n_states)
    sub_dt = dt_fs / substeps

    def interpolate(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
        return (1.0 - fraction) * start + fraction * end

    def derivative(state_vector: np.ndarray, energies: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        return -(1j / hbar_ev_fs) * energies * state_vector - sigma @ state_vector

    for sub in range(substeps):
        f0 = sub / substeps
        f_mid = (sub + 0.5) / substeps
        f1 = (sub + 1) / substeps

        energies_0 = interpolate(energies_start, energies_end, f0)
        energies_mid = interpolate(energies_start, energies_end, f_mid)
        energies_1 = interpolate(energies_start, energies_end, f1)
        sigma_0 = interpolate(sigma_start, sigma_end, f0)
        sigma_mid = interpolate(sigma_start, sigma_end, f_mid)
        sigma_1 = interpolate(sigma_start, sigma_end, f1)

        k1 = derivative(coefficients, energies_0, sigma_0)
        k2 = derivative(coefficients + 0.5 * sub_dt * k1, energies_mid, sigma_mid)
        k3 = derivative(coefficients + 0.5 * sub_dt * k2, energies_mid, sigma_mid)
        k4 = derivative(coefficients + sub_dt * k3, energies_1, sigma_1)
        coefficients_next = coefficients + (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Trapezoidal flux into each state from the active state across the
        # sub-step: b_{a->j} = 2 sigma_aj Re(conj(c_a) c_j).
        coefficients_avg = 0.5 * (coefficients + coefficients_next)
        active_amplitude = np.conj(coefficients_avg[active_state])
        flux += 2.0 * sigma_mid[active_state, :] * np.real(active_amplitude * coefficients_avg) * sub_dt
        coefficients = coefficients_next

    if initial_active_population > 0.0:
        hop_probabilities = np.maximum(flux / initial_active_population, 0.0)
    else:
        hop_probabilities = np.zeros(n_states)
    hop_probabilities[active_state] = 0.0
    return coefficients, hop_probabilities


class AmplitudePropagator(Protocol):
    """Interface for one-step electronic amplitude propagation."""

    def propagate(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        previous: ElectronicResult,
        current: ElectronicResult,
        velocities_start: np.ndarray,
        velocities_end: np.ndarray,
        dt_fs: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return propagated amplitudes and fewest-switches hopping probabilities."""


class NACVectorPropagator:
    """Propagate amplitudes using explicit nonadiabatic coupling vectors."""

    def __init__(self, substeps: int = 50):
        """Store the number of electronic sub-steps per nuclear step."""
        if substeps <= 0:
            raise ValueError("Electronic substeps must be a positive integer")
        self.substeps = int(substeps)

    def _sigma(self, electronic: ElectronicResult, velocities: np.ndarray) -> np.ndarray:
        """Build sigma_jk = v . d_jk from coupling vectors and velocities."""
        n_states = electronic.n_states
        sigma = np.zeros((n_states, n_states))
        for i in range(n_states):
            for j in range(i + 1, n_states):
                coupling = electronic.nac_vector(i, j)
                value = float(np.sum(velocities * coupling))
                sigma[i, j] = value
                sigma[j, i] = -value
        return sigma

    def propagate(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        previous: ElectronicResult,
        current: ElectronicResult,
        velocities_start: np.ndarray,
        velocities_end: np.ndarray,
        dt_fs: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate amplitudes with velocity-projected coupling vectors."""
        sigma_start = self._sigma(previous, velocities_start)
        sigma_end = self._sigma(current, velocities_end)
        return propagate_amplitudes(
            amplitudes,
            active_state,
            previous.energies,
            current.energies,
            sigma_start,
            sigma_end,
            dt_fs,
            self.substeps,
        )


class LocalDiabatizationPropagator:
    """Propagate amplitudes from orthonormalized wavefunction time-overlaps."""

    def __init__(self, substeps: int = 50):
        """Store the number of electronic sub-steps per nuclear step."""
        if substeps <= 0:
            raise ValueError("Electronic substeps must be a positive integer")
        self.substeps = int(substeps)

    @staticmethod
    def overlap_matrix(previous: ElectronicResult, current: ElectronicResult) -> np.ndarray:
        """Return the Loewdin-orthonormalized, sign-corrected time-overlap S.

        ``S_jk = <phi_j(t)|phi_k(t+dt)>`` is built from the adiabatic
        eigenvector matrices of the two steps, its column signs are aligned so
        the diagonal is positive (tracking states across the step), and it is
        orthonormalized to remove incomplete-basis noise.
        """
        if previous.eigenvectors is None or current.eigenvectors is None:
            raise ValueError(
                "Local diabatization requires adiabatic eigenvectors; the electronic "
                "provider did not supply wavefunction overlap information."
            )
        overlap = previous.eigenvectors.T @ current.eigenvectors
        signs = np.sign(np.diag(overlap))
        signs[signs == 0.0] = 1.0
        overlap = overlap * signs[np.newaxis, :]
        orthonormalized = overlap @ _inverse_sqrt_spd(overlap.T @ overlap)
        return orthonormalized

    def propagate(
        self,
        amplitudes: np.ndarray,
        active_state: int,
        previous: ElectronicResult,
        current: ElectronicResult,
        velocities_start: np.ndarray,
        velocities_end: np.ndarray,
        dt_fs: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate amplitudes using overlap-derived time-derivative couplings."""
        overlap = self.overlap_matrix(previous, current)
        sigma = (overlap - overlap.T) / (2.0 * dt_fs)
        return propagate_amplitudes(
            amplitudes,
            active_state,
            previous.energies,
            current.energies,
            sigma,
            sigma,
            dt_fs,
            self.substeps,
        )
