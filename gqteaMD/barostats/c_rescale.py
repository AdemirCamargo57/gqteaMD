"""Stochastic cell rescaling (C-rescale) barostat.

Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), isotropic. Their eps equation uses the
full kinetic energy; gqteaMD's P is the molecular pressure, whose kinetic part comes from the
centers of mass with the total momentum held at zero (velocities start without center-of-mass
motion, and the Bussi, Nose-Hoover and Langevin thermostats keep it so), and averages
(N_mol - 1) kT/V. The kT/V term supplies the missing translation: the Ito stationary
distribution of the equation below is then exactly P(V) ~ V^N_mol exp(-P_0 V / kT). Do not
remove it; tests/test_barostat.py checks <V> = (N + 1) kT / P_0 on an ideal gas.

With eps = ln V,

    d eps = -(beta_T / tau_p) (P_0 - P - kT/V) dt + sqrt(2 kT beta_T / (V tau_p)) dW,

with P the instantaneous molecular pressure, P_0 the target, beta_T the compressibility (only
beta_T / tau_p matters) and kT from the target temperature. Every ``interval`` steps the box
lengths and each molecule's center of mass are scaled by mu = exp(d eps / 3), each molecule's
center-of-mass velocity by 1/mu, with molecular shapes and internal velocities unchanged (so bond
constraints stay satisfied); the forces are recomputed and the energy change -(dK + dU + P_0 dV)
is added to ``heat_eV``. K + V + P_0 V + heat_eV then changes only by the integration error.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.molecules import Molecules
from gqteaMD.core.pressure import PressureCalculator
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K, EV_PER_ANGSTROM3_TO_BAR
from gqteaMD.forces.base import ForceProvider
from gqteaMD.thermostats.base import check_restart_kind


class CRescaleBarostat:
    """Isotropic NPT through stochastic rescaling of the box and the molecular centers of mass."""

    def __init__(
        self,
        pressure_bar: float,
        temperature_K: float,
        tau_fs: float,
        compressibility_per_bar: float,
        timestep_fs: float,
        interval: int = 10,
        seed: int | list[int] | None = None,
    ):
        """Store the target pressure and temperature, the coupling and how often to act."""
        if temperature_K <= 0.0:
            raise ValueError("C-rescale temperature_K must be positive")
        if tau_fs <= 0.0:
            raise ValueError("C-rescale tau_fs must be positive")
        if compressibility_per_bar <= 0.0:
            raise ValueError("C-rescale compressibility_per_bar must be positive")
        if timestep_fs <= 0.0:
            raise ValueError("C-rescale timestep_fs must be positive")
        if int(interval) != interval or interval < 1:
            raise ValueError("C-rescale interval must be a positive integer")
        self.pressure_bar = float(pressure_bar)
        self.temperature_K = float(temperature_K)
        self.tau_fs = float(tau_fs)
        self.compressibility_per_bar = float(compressibility_per_bar)
        self.timestep_fs = float(timestep_fs)
        self.interval = int(interval)
        self._target_pressure = self.pressure_bar / EV_PER_ANGSTROM3_TO_BAR  # eV/angstrom^3
        self._compressibility = self.compressibility_per_bar * EV_PER_ANGSTROM3_TO_BAR  # angstrom^3/eV
        self._kt = BOLTZMANN_EV_PER_K * self.temperature_K
        self._rng = np.random.default_rng(seed)
        self._calculator: PressureCalculator | None = None
        self.heat_eV = 0.0

    def conserved_energy_term(self, system: System) -> float:
        """P_0 V + the heat the barostat exchanged: K + V + this is conserved (with the thermostat's term)."""
        return self._target_pressure * system.cell.volume + self.heat_eV

    def apply(self, system: System, state: State, force_provider: ForceProvider) -> tuple[System, State]:
        """One barostat move every ``interval`` steps; between moves, the inputs unchanged."""
        if state.step % self.interval != 0:
            return system, state
        if not all(system.cell.periodic):
            raise ValueError("The barostat needs a cell periodic along x, y and z")
        if self._calculator is None:
            self._calculator = PressureCalculator.for_provider(system, force_provider, "The barostat")
        if state.energy is None or state.virial is None:
            raise ValueError("The barostat needs the energy and virial of the current state")
        volume = system.cell.volume
        pressure = self._calculator.pressure(system, state)
        dt = self.interval * self.timestep_fs
        drift = -(self._compressibility / self.tau_fs) * (self._target_pressure - pressure - self._kt / volume) * dt
        noise = np.sqrt(2.0 * self._kt * self._compressibility * dt / (volume * self.tau_fs)) * float(
            self._rng.standard_normal()
        )
        mu = float(np.exp((drift + noise) / 3.0))
        new_system, moved = self.scale(system, state, mu, self._calculator.molecules)
        try:
            result = force_provider.compute(new_system, moved)
        except ValueError as error:
            a, b, c = new_system.cell.lengths
            raise ValueError(f"The barostat resized the box to {a:.3f} x {b:.3f} x {c:.3f} angstrom: {error}") from error
        kinetic_before = state.kinetic_energy(system.masses)
        kinetic_after = moved.kinetic_energy(system.masses)
        self.heat_eV -= (
            (kinetic_after - kinetic_before)
            + (result.energy - state.energy)
            + self._target_pressure * (new_system.cell.volume - volume)
        )
        updated = moved.with_updates(
            forces=result.forces, energy=result.energy, virial=result.virial, total_energy=kinetic_after + result.energy
        )
        return new_system, updated

    @staticmethod
    def scale(system: System, state: State, mu: float, molecules: Molecules) -> tuple[System, State]:
        """Scale the box and the molecular centers of mass by mu, the center-of-mass velocities by 1/mu.

        Works on unwrapped coordinates (each molecule rebuilt in one piece) and recomputes the
        wrapped positions and image flags in the new box, so unwrapped trajectories stay continuous.
        A molecule whose atoms are not in one piece in the unwrapped coordinates (inconsistent
        image flags) is rebuilt in one piece, so those atoms move by whole box lengths.
        """
        masses = system.masses
        local = molecules.local_positions(system.cell, state.unwrapped_positions(system.cell))
        centers = molecules.centers(masses, local)[molecules.index]
        scaled = mu * centers + (local - centers)
        center_velocities = molecules.center_velocities(masses, state.velocities)[molecules.index]
        velocities = state.velocities + (1.0 / mu - 1.0) * center_velocities
        cell = Cell(*(system.cell.lengths * mu), periodic=system.cell.periodic)
        positions, images = cell.wrap(scaled)
        return replace(system, cell=cell), state.with_updates(positions=positions, image_flags=images, velocities=velocities)

    def restart_state(self) -> dict[str, np.ndarray]:
        """The heat exchanged so far and the random-number generator's state (as JSON text)."""
        return {
            "kind": np.array("c-rescale"),
            "heat_eV": np.array(self.heat_eV),
            "rng": np.array(json.dumps(self._rng.bit_generator.state)),
        }

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue the heat sum and the random-number stream (the saved stream replaces the seed)."""
        check_restart_kind(saved, "c-rescale")
        self.heat_eV = float(saved["heat_eV"])
        self._rng.bit_generator.state = json.loads(str(saved["rng"]))
