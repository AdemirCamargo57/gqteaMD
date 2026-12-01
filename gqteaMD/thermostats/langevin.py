"""Langevin thermostat.

Langevin dynamics adds friction and a random force to Newton's equations:

    m dv/dt = F - (m/tau) v + sqrt(2 m kT / tau) eta(t),

with tau = 1/gamma the friction time and eta white noise. After every velocity-Verlet step the
thermostat applies the exact solution of the friction-and-noise part over one time step (an
Ornstein-Uhlenbeck step):

    v <- c v + sqrt((1 - c^2) kT / m) xi,        c = exp(-dt / tau),   xi ~ N(0, 1),

so the run follows the OBABO splitting of Bussi and Parrinello, Phys. Rev. E 75 (2007) 056707
(two half-step O's in a row are one full step). Unlike the Bussi and Nose-Hoover thermostats,
which scale all velocities by one factor, the noise acts on every atom, so each atom is
thermalized on its own.

The noise is drawn in the space the temperature is defined in: its center-of-mass part is removed
(free noise would let the molecule's center of mass wander and heat it), and with bond
constraints the new velocities are projected onto them (RATTLE). The step is then an exact
Ornstein-Uhlenbeck process on the System.degrees_of_freedom = 3N - 3 - N_constraints degrees of
freedom. The heat the thermostat takes from the system is summed, and K + V + heat is conserved up
to the integration error, as for the Bussi thermostat.
"""

from __future__ import annotations

import json
import math

import numpy as np

from gqteaMD.core.constraints import Rattle
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K, EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
from gqteaMD.core.velocities import remove_center_of_mass_velocity
from gqteaMD.thermostats.base import check_restart_kind


class LangevinThermostat:
    """Stochastic, local canonical sampling: friction and noise on every atom."""

    def __init__(
        self,
        target_temperature_K: float,
        tau_fs: float,
        timestep_fs: float,
        seed: int | list[int] | None = None,
    ):
        """Store the target temperature, friction time tau = 1/gamma, and time step."""
        if target_temperature_K < 0.0:
            raise ValueError("Langevin target_temperature_K must be non-negative")
        if tau_fs <= 0.0:
            raise ValueError("Langevin tau_fs must be positive")
        if timestep_fs <= 0.0:
            raise ValueError("Langevin timestep_fs must be positive")
        self.target_temperature_K = float(target_temperature_K)
        self.tau_fs = float(tau_fs)
        self.timestep_fs = float(timestep_fs)
        self._rng = np.random.default_rng(seed)
        self.heat_eV = 0.0  # energy the thermostat has taken from the system so far

    def apply(self, system: System, state: State) -> State:
        """Apply one Ornstein-Uhlenbeck step of length timestep_fs to the velocities."""
        masses = system.masses
        damping = math.exp(-self.timestep_fs / self.tau_fs)
        variance = (
            (1.0 - damping * damping)
            * BOLTZMANN_EV_PER_K
            * self.target_temperature_K
            * EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
            / masses
        )
        noise = self._rng.standard_normal(state.velocities.shape) * np.sqrt(variance)[:, None]
        velocities = damping * state.velocities + remove_center_of_mass_velocity(masses, noise)
        if system.constraints:
            velocities = Rattle(system.constraints).apply_velocities(system.cell, masses, state.positions, velocities)

        kinetic_before = state.kinetic_energy(masses)
        updated = state.with_updates(velocities=velocities)
        kinetic_after = updated.kinetic_energy(masses)
        self.heat_eV += kinetic_before - kinetic_after
        potential = 0.0 if updated.energy is None else updated.energy
        return updated.with_updates(total_energy=kinetic_after + potential)

    def conserved_energy_term(self) -> float:
        """The energy taken from the system so far: K + V + this stays constant."""
        return self.heat_eV

    def restart_state(self) -> dict[str, np.ndarray]:
        """The heat exchanged so far and the random-number generator's state (as JSON text)."""
        return {
            "kind": np.array("langevin"),
            "heat_eV": np.array(self.heat_eV),
            "rng": np.array(json.dumps(self._rng.bit_generator.state)),
        }

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue the heat sum and the random-number stream (the saved stream replaces the seed)."""
        check_restart_kind(saved, "langevin")
        self.heat_eV = float(saved["heat_eV"])
        self._rng.bit_generator.state = json.loads(str(saved["rng"]))
