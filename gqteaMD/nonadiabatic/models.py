"""Analytic two-state model Hamiltonians for validating surface hopping.

These are Tully's three standard one-dimensional scattering problems
(J. Chem. Phys. 93, 1061 (1990)): a single avoided crossing, a dual avoided
crossing, and an extended coupling region with reflection. A single atom moves
along ``x`` (the first Cartesian axis); the other coordinates are inert. Each
model supplies exact adiabatic energies and eigenvectors, while the active-state
force and the nonadiabatic coupling are obtained by finite differences of the
diabatic potential, giving a fully self-contained, dependency-free electronic
provider for tests.

Tully's dimensionless parameter values are used directly in the engine's
internal units (energies in eV, lengths in Angstrom); the dynamics are
self-consistent, so the qualitative physics -- branching ratios versus momentum,
hops localized at the crossings, and energy conservation -- is reproduced.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.nonadiabatic.base import BaseElectronicProvider, ElectronicResult

DiabaticMatrix = Callable[[float], np.ndarray]


def single_avoided_crossing(x: float, a: float = 0.01, b: float = 1.6, c: float = 0.005, d: float = 1.0) -> np.ndarray:
    """Return Tully model I (single avoided crossing) diabatic 2x2 matrix."""
    if x >= 0.0:
        v11 = a * (1.0 - np.exp(-b * x))
    else:
        v11 = -a * (1.0 - np.exp(b * x))
    v12 = c * np.exp(-d * x * x)
    return np.array([[v11, v12], [v12, -v11]], dtype=float)


def dual_avoided_crossing(
    x: float,
    a: float = 0.10,
    b: float = 0.28,
    c: float = 0.015,
    d: float = 0.06,
    e0: float = 0.05,
) -> np.ndarray:
    """Return Tully model II (dual avoided crossing) diabatic 2x2 matrix."""
    v22 = -a * np.exp(-b * x * x) + e0
    v12 = c * np.exp(-d * x * x)
    return np.array([[0.0, v12], [v12, v22]], dtype=float)


def extended_coupling(x: float, a: float = 6.0e-4, b: float = 0.10, c: float = 0.90) -> np.ndarray:
    """Return Tully model III (extended coupling with reflection) diabatic matrix."""
    if x < 0.0:
        v12 = b * np.exp(c * x)
    else:
        v12 = b * (2.0 - np.exp(-c * x))
    return np.array([[a, v12], [v12, -a]], dtype=float)


TULLY_MODELS: dict[str, DiabaticMatrix] = {
    "tully1": single_avoided_crossing,
    "tully2": dual_avoided_crossing,
    "tully3": extended_coupling,
}


def _aligned_eigvecs(diabatic: np.ndarray, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize and phase-align eigenvectors to a reference for smoothness."""
    energies, eigenvectors = np.linalg.eigh(diabatic)
    if reference is not None:
        for column in range(eigenvectors.shape[1]):
            if float(np.dot(eigenvectors[:, column], reference[:, column])) < 0.0:
                eigenvectors[:, column] *= -1.0
    return energies, eigenvectors


class TullyModelProvider(BaseElectronicProvider):
    """Electronic provider backed by an analytic two-state model Hamiltonian."""

    def __init__(self, model: str = "tully1", finite_difference_step: float = 1.0e-3):
        """Select one of the named Tully models and the finite-difference step."""
        if model not in TULLY_MODELS:
            raise ValueError(f"Unknown Tully model: {model}. Choose from {sorted(TULLY_MODELS)}")
        self.model = model
        self.diabatic = TULLY_MODELS[model]
        self.h = float(finite_difference_step)

    def _eigensystem(self, x: float, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return adiabatic energies and aligned eigenvectors at coordinate ``x``."""
        return _aligned_eigvecs(self.diabatic(x), reference)

    def compute_electronic(self, system: System, state: State) -> ElectronicResult:
        """Return energies, active-state force, coupling, and eigenvectors at ``x``."""
        # These models are gas-phase and non-periodic, so use continuous
        # unwrapped coordinates rather than the cell-wrapped positions.
        x = float(state.unwrapped_positions(system.cell)[0, 0])
        active = int(state.active_state)
        step = self.h

        energies, eigenvectors = self._eigensystem(x)
        energies_plus, eigenvectors_plus = self._eigensystem(x + step, eigenvectors)
        energies_minus, eigenvectors_minus = self._eigensystem(x - step, eigenvectors)

        # Active-state force: F_x = -dE_active/dx by central difference.
        force_x = -(energies_plus[active] - energies_minus[active]) / (2.0 * step)
        forces = np.zeros_like(state.positions)
        forces[0, 0] = force_x

        # Scalar coupling d_01 = <phi_0 | d phi_1 / dx> by central difference.
        d_phi1 = (eigenvectors_plus[:, 1] - eigenvectors_minus[:, 1]) / (2.0 * step)
        coupling_x = float(np.dot(eigenvectors[:, 0], d_phi1))
        nac_vectors = {(0, 1): np.array([[coupling_x, 0.0, 0.0]], dtype=float)}

        return ElectronicResult(
            energies=energies,
            forces=forces,
            active_state=active,
            nac_vectors=nac_vectors,
            eigenvectors=eigenvectors,
            metadata={"provider": "tully_model", "model": self.model},
        )
