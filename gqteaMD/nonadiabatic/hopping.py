"""Tully fewest-switches surface-hopping driver.

:class:`SurfaceHopper` is the surface-hopping analogue of a thermostat: the
engine calls it once per nuclear step, after the integrator has advanced the
active surface. Each call propagates the electronic amplitudes across the step,
draws a single random number to decide a fewest-switches hop, rescales the
velocities to conserve total energy when a hop is accepted (rejecting or
reversing otherwise), and applies the configured decoherence correction. It
keeps the previous step's electronic snapshot internally so it always has the
energies and couplings at both ends of the step.
"""

from __future__ import annotations

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
from gqteaMD.nonadiabatic.amplitudes import AmplitudePropagator
from gqteaMD.nonadiabatic.base import BaseElectronicProvider, ElectronicResult
from gqteaMD.nonadiabatic.decoherence import DecoherenceCorrection, NoDecoherence


class SurfaceHopper:
    """Drive fewest-switches surface hopping over the electronic amplitudes."""

    def __init__(
        self,
        propagator: AmplitudePropagator,
        decoherence: DecoherenceCorrection | None = None,
        rescaling: str = "nac",
        frustrated: str = "reject",
        seed: int | None = None,
    ):
        """Configure the propagator, decoherence, and velocity-rescaling policy."""
        if rescaling not in {"nac", "isotropic"}:
            raise ValueError("rescaling must be 'nac' or 'isotropic'")
        if frustrated not in {"reject", "reverse"}:
            raise ValueError("frustrated must be 'reject' or 'reverse'")
        self.propagator = propagator
        self.decoherence = decoherence if decoherence is not None else NoDecoherence()
        self.rescaling = rescaling
        self.frustrated = frustrated
        self._rng = np.random.default_rng(seed)
        self._previous: ElectronicResult | None = None
        self.last_hop_probabilities: np.ndarray | None = None
        self.last_event: str = "none"

    def prime(self, electronic: ElectronicResult) -> None:
        """Seed the hopper with the initial-step electronic snapshot."""
        self._previous = electronic

    @staticmethod
    def initial_amplitudes(n_states: int, active_state: int) -> np.ndarray:
        """Return a unit amplitude vector localized on the initial active state."""
        amplitudes = np.zeros(n_states, dtype=complex)
        amplitudes[active_state] = 1.0
        return amplitudes

    def step(
        self,
        system: System,
        previous_state: State,
        new_state: State,
        provider: BaseElectronicProvider,
    ) -> State:
        """Propagate amplitudes, decide a hop, and return the updated state."""
        current = provider.last_result
        if current is None:
            raise RuntimeError("The electronic provider has no cached result for surface hopping")
        previous = self._previous
        if previous is None:
            # No prior snapshot to integrate against; record and carry on.
            self._previous = current
            return new_state

        active = previous_state.active_state
        amplitudes = previous_state.amplitudes
        if amplitudes is None:
            amplitudes = self.initial_amplitudes(current.n_states, active)
        dt_fs = new_state.time_fs - previous_state.time_fs

        amplitudes, hop_probabilities = self.propagator.propagate(
            amplitudes,
            active,
            previous,
            current,
            previous_state.velocities,
            new_state.velocities,
            dt_fs,
        )
        self.last_hop_probabilities = hop_probabilities

        target = self._select_hop(active, hop_probabilities)
        velocities = new_state.velocities
        new_active = active
        self.last_event = "none"
        if target is not None:
            velocities, new_active = self._resolve_hop(system, new_state, current, active, target)

        forces = current.forces
        if new_active != active:
            # The integrator left forces for the old surface; recompute the new
            # surface's gradient at the current geometry for the next step.
            updated_for_force = new_state.with_updates(velocities=velocities, active_state=new_active)
            current = provider.compute_electronic(system, updated_for_force)
            provider.last_result = current
            forces = current.forces

        amplitudes = self.decoherence.apply(
            amplitudes,
            new_active,
            current,
            system,
            new_state.with_updates(velocities=velocities),
            dt_fs,
        )

        self._previous = current
        updated = new_state.with_updates(
            velocities=velocities,
            forces=forces,
            active_state=new_active,
            amplitudes=amplitudes,
            energy=float(current.energies[new_active]),
        )
        return updated.with_updates(
            total_energy=updated.kinetic_energy(system.masses) + float(current.energies[new_active])
        )

    def _select_hop(self, active_state: int, hop_probabilities: np.ndarray) -> int | None:
        """Return the target state of a fewest-switches hop, or None."""
        draw = float(self._rng.random())
        cumulative = 0.0
        for state_index in range(hop_probabilities.shape[0]):
            if state_index == active_state:
                continue
            cumulative += float(hop_probabilities[state_index])
            if draw < cumulative:
                return state_index
        return None

    def _resolve_hop(
        self,
        system: System,
        state: State,
        electronic: ElectronicResult,
        active_state: int,
        target_state: int,
    ) -> tuple[np.ndarray, int]:
        """Rescale velocities for an accepted hop, or apply the frustrated policy."""
        delta_energy = float(electronic.energies[target_state] - electronic.energies[active_state])

        if self.rescaling == "isotropic":
            return self._resolve_isotropic(system, state, active_state, target_state, delta_energy)
        return self._resolve_along_nac(system, state, electronic, active_state, target_state, delta_energy)

    def _resolve_isotropic(
        self,
        system: System,
        state: State,
        active_state: int,
        target_state: int,
        delta_energy: float,
    ) -> tuple[np.ndarray, int]:
        """Uniformly scale all velocities to conserve energy across the hop."""
        kinetic = state.kinetic_energy(system.masses)
        new_kinetic = kinetic - delta_energy
        if kinetic <= 0.0 or new_kinetic < 0.0:
            self.last_event = "frustrated"
            return state.velocities, active_state
        scale = np.sqrt(new_kinetic / kinetic)
        self.last_event = f"hop {active_state}->{target_state}"
        return state.velocities * scale, target_state

    def _resolve_along_nac(
        self,
        system: System,
        state: State,
        electronic: ElectronicResult,
        active_state: int,
        target_state: int,
        delta_energy: float,
    ) -> tuple[np.ndarray, int]:
        """Rescale the velocity component along the coupling vector for the hop."""
        direction = electronic.nac_vector(active_state, target_state)
        masses = system.masses[:, np.newaxis]
        conversion = EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2

        a_coefficient = 0.5 * float(np.sum(direction * direction / masses)) / conversion
        b_coefficient = float(np.sum(state.velocities * direction)) / conversion
        if a_coefficient == 0.0:
            self.last_event = "frustrated"
            return state.velocities, active_state

        discriminant = b_coefficient * b_coefficient - 4.0 * a_coefficient * delta_energy
        if discriminant < 0.0:
            self.last_event = "frustrated"
            if self.frustrated == "reverse":
                reversed_velocities = state.velocities - (b_coefficient / a_coefficient) * direction / masses
                return reversed_velocities, active_state
            return state.velocities, active_state

        root = np.sqrt(discriminant)
        gamma_plus = (-b_coefficient + root) / (2.0 * a_coefficient)
        gamma_minus = (-b_coefficient - root) / (2.0 * a_coefficient)
        gamma = gamma_plus if abs(gamma_plus) < abs(gamma_minus) else gamma_minus
        new_velocities = state.velocities + gamma * direction / masses
        self.last_event = f"hop {active_state}->{target_state}"
        return new_velocities, target_state
