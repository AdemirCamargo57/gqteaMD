"""Bussi-Donadio-Parrinello (CSVR) thermostat.

Canonical sampling through velocity rescaling, following Bussi, Donadio, and
Parrinello, J. Chem. Phys. 126, 014101 (2007). The thermostat rescales all
velocities by a single stochastic factor each step so the kinetic energy
evolves toward the canonical target while sampling the correct NVT fluctuations.
"""

from __future__ import annotations

import json
import math

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K
from gqteaMD.thermostats.base import check_restart_kind


class BussiThermostat:
    """Stochastic velocity-rescaling (CSVR) thermostat for canonical sampling."""

    def __init__(
        self,
        target_temperature_K: float,
        tau_fs: float,
        timestep_fs: float,
        seed: int | list[int] | None = None,
    ):
        """Store the target temperature, relaxation time, and timestep."""
        if target_temperature_K < 0.0:
            raise ValueError("Bussi thermostat target_temperature_K must be non-negative")
        if tau_fs <= 0.0:
            raise ValueError("Bussi thermostat tau_fs must be positive")
        if timestep_fs <= 0.0:
            raise ValueError("Bussi thermostat timestep_fs must be positive")
        self.target_temperature_K = float(target_temperature_K)
        self.tau_fs = float(tau_fs)
        self.timestep_fs = float(timestep_fs)
        self._rng = np.random.default_rng(seed)
        self.heat_eV = 0.0  # energy the thermostat has taken from the system so far

    def conserved_energy_term(self) -> float:
        """The energy taken from the system so far: K + V + this stays constant (Bussi's effective energy)."""
        return self.heat_eV

    def restart_state(self) -> dict[str, np.ndarray]:
        """The heat exchanged so far and the random-number generator's state.

        The generator state holds 128-bit integers, which an npz file cannot store without pickle,
        so it is saved as JSON text.
        """
        return {
            "kind": np.array("bussi"),
            "heat_eV": np.array(self.heat_eV),
            "rng": np.array(json.dumps(self._rng.bit_generator.state)),
        }

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue the heat sum and the random-number stream (the saved stream replaces the seed)."""
        check_restart_kind(saved, "bussi")
        self.heat_eV = float(saved["heat_eV"])
        self._rng.bit_generator.state = json.loads(str(saved["rng"]))

    def apply(self, system: System, state: State) -> State:
        """Rescale velocities toward the canonical target temperature."""
        masses = system.masses
        ndeg = system.degrees_of_freedom  # 3N - 3, minus one per bond constraint
        if ndeg <= 0:
            return state
        kinetic = state.kinetic_energy(masses)
        if kinetic <= 0.0:
            return state

        sigma = 0.5 * ndeg * BOLTZMANN_EV_PER_K * self.target_temperature_K
        new_kinetic = self._resample_kinetic_energy(kinetic, sigma, ndeg)
        alpha = math.sqrt(max(new_kinetic, 0.0) / kinetic)

        updated = state.with_updates(velocities=state.velocities * alpha)
        self.heat_eV += kinetic - updated.kinetic_energy(masses)
        potential = 0.0 if updated.energy is None else updated.energy
        return updated.with_updates(total_energy=updated.kinetic_energy(masses) + potential)

    def _resample_kinetic_energy(self, kinetic: float, sigma: float, ndeg: int) -> float:
        """Return a new kinetic energy drawn from the CSVR propagator."""
        c1 = math.exp(-self.timestep_fs / self.tau_fs)
        r1 = float(self._rng.standard_normal())
        sum_noises = self._sum_squared_noises(ndeg - 1)
        return (
            kinetic
            + (1.0 - c1) * (sigma * (sum_noises + r1 * r1) / ndeg - kinetic)
            + 2.0 * r1 * math.sqrt(kinetic * sigma / ndeg * (1.0 - c1) * c1)
        )

    def _sum_squared_noises(self, count: int) -> float:
        """Return the sum of ``count`` squared standard-normal samples."""
        if count <= 0:
            return 0.0
        return float(self._rng.chisquare(count))
