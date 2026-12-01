"""Nose-Hoover chain thermostat.

Martyna, Klein and Tuckerman, J. Chem. Phys. 97 (1992) 2635: the velocities are coupled to a
chain of M thermostat variables (positions xi_i, momenta p_i, masses Q_i). The first one scales
the particle velocities, each further one thermostats the one before it:

    dv/dt   = F/m - (p_1/Q_1) v
    dp_1/dt = (2K - N_f kT) - p_1 p_2/Q_2
    dp_i/dt = (p_{i-1}^2/Q_{i-1} - kT) - p_i p_{i+1}/Q_{i+1}        (the last one has no p_{i+1})
    dxi_i/dt = p_i/Q_i

with N_f the kinetic degrees of freedom (System.degrees_of_freedom). The masses follow the usual
choice Q_1 = N_f kT tau^2, Q_i = kT tau^2, with tau the thermostat time constant. Unlike the
Bussi thermostat it is deterministic, and it conserves

    H' = K + V + sum p_i^2/(2 Q_i) + N_f kT xi_1 + kT sum_{i>1} xi_i,

which the engine logs as ``conserved_eV``. The chain is advanced with the time-reversible
factorization of Martyna, Tuckerman, Tobias and Klein, Mol. Phys. 87 (1996) 1117, using the
third-order Suzuki-Yoshida weights, by one time step after every velocity-Verlet step.
"""

from __future__ import annotations

import math

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K
from gqteaMD.thermostats.base import check_restart_kind

# third-order Suzuki-Yoshida weights
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
YOSHIDA_WEIGHTS = (_W1, 1.0 - 2.0 * _W1, _W1)


class NoseHooverChainThermostat:
    """Deterministic canonical sampling with a Nose-Hoover chain."""

    def __init__(
        self,
        target_temperature_K: float,
        tau_fs: float,
        timestep_fs: float,
        chain_length: int = 3,
    ):
        """Store the target temperature, time constant, time step and chain length."""
        if target_temperature_K <= 0.0:
            raise ValueError("Nose-Hoover target_temperature_K must be positive")
        if tau_fs <= 0.0:
            raise ValueError("Nose-Hoover tau_fs must be positive")
        if timestep_fs <= 0.0:
            raise ValueError("Nose-Hoover timestep_fs must be positive")
        if int(chain_length) != chain_length or chain_length < 1:
            raise ValueError("Nose-Hoover chain_length must be a positive integer")
        self.target_temperature_K = float(target_temperature_K)
        self.tau_fs = float(tau_fs)
        self.timestep_fs = float(timestep_fs)
        self.chain_length = int(chain_length)
        self.positions = np.zeros(self.chain_length)  # xi_i, dimensionless
        self.momenta = np.zeros(self.chain_length)  # p_i, eV fs
        self._masses: np.ndarray | None = None  # Q_i, eV fs^2 (set on first use, needs N_f)
        self._dof: int | None = None

    def _setup(self, dof: int) -> None:
        if dof <= 0:
            raise ValueError("The Nose-Hoover thermostat needs at least one degree of freedom")
        kt = BOLTZMANN_EV_PER_K * self.target_temperature_K
        masses = np.full(self.chain_length, kt * self.tau_fs**2)
        masses[0] *= dof
        self._masses, self._dof = masses, dof

    def apply(self, system: System, state: State) -> State:
        """Advance the chain by one time step and scale the velocities accordingly."""
        if self._masses is None or self._dof != system.degrees_of_freedom:
            self._setup(system.degrees_of_freedom)
        assert self._masses is not None and self._dof is not None
        q, p, xi = self._masses, self.momenta, self.positions
        kt = BOLTZMANN_EV_PER_K * self.target_temperature_K
        dof_kt = self._dof * kt
        kinetic = state.kinetic_energy(system.masses)
        if kinetic <= 0.0 and not np.any(p):
            return state  # nothing moves yet: no temperature to control
        last = self.chain_length - 1
        total_scale = 1.0

        def force(i: int, kinetic_now: float) -> float:
            return (2.0 * kinetic_now - dof_kt) if i == 0 else (p[i - 1] ** 2 / q[i - 1] - kt)

        for weight in YOSHIDA_WEIGHTS:
            delta = weight * self.timestep_fs
            # thermostat momenta, from the end of the chain to the start
            p[last] += 0.5 * delta * force(last, kinetic)
            for i in range(last - 1, -1, -1):
                damping = math.exp(-0.25 * delta * p[i + 1] / q[i + 1])
                p[i] = (p[i] * damping + 0.5 * delta * force(i, kinetic)) * damping
            # particle velocities and thermostat positions
            scale = math.exp(-delta * p[0] / q[0])
            total_scale *= scale
            kinetic *= scale * scale
            xi += delta * p / q
            # thermostat momenta again, from the start of the chain to the end
            for i in range(last):
                damping = math.exp(-0.25 * delta * p[i + 1] / q[i + 1])
                p[i] = (p[i] * damping + 0.5 * delta * force(i, kinetic)) * damping
            p[last] += 0.5 * delta * force(last, kinetic)

        updated = state.with_updates(velocities=state.velocities * total_scale)
        potential = 0.0 if updated.energy is None else updated.energy
        return updated.with_updates(total_energy=updated.kinetic_energy(system.masses) + potential)

    def conserved_energy_term(self) -> float:
        """The chain's energy: K + V + this is the conserved H' of the Nose-Hoover chain."""
        if self._masses is None or self._dof is None:
            return 0.0
        kt = BOLTZMANN_EV_PER_K * self.target_temperature_K
        chain_kinetic = float(np.sum(self.momenta**2 / (2.0 * self._masses)))
        chain_potential = self._dof * kt * float(self.positions[0]) + kt * float(np.sum(self.positions[1:]))
        return chain_kinetic + chain_potential

    def restart_state(self) -> dict[str, np.ndarray]:
        """The chain's positions and momenta, and N_f (0 before the first step), which fixes the masses."""
        return {
            "kind": np.array("nose-hoover"),
            "positions": self.positions.copy(),
            "momenta": self.momenta.copy(),
            "degrees_of_freedom": np.array(0 if self._dof is None else self._dof),
        }

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue the saved chain; it must have the same length as this one."""
        check_restart_kind(saved, "nose-hoover")
        positions = np.asarray(saved["positions"], dtype=float)
        if positions.shape != (self.chain_length,):
            raise ValueError(
                f"the restart file holds a Nose-Hoover chain of {positions.size}, not of {self.chain_length}"
            )
        self.positions = positions.copy()
        self.momenta = np.asarray(saved["momenta"], dtype=float).copy()
        dof = int(saved["degrees_of_freedom"])
        if dof > 0:
            self._setup(dof)  # so conserved_energy_term is right before the first step
