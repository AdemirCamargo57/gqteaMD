"""Thermostat protocol for temperature control during MD."""

from __future__ import annotations

from typing import Protocol

from gqteaMD.core.state import State, System


class Thermostat(Protocol):
    """Interface implemented by every thermostat backend."""

    def apply(self, system: System, state: State) -> State:
        """Return a new state with velocities adjusted for temperature control."""

    def conserved_energy_term(self) -> float:
        """Energy in eV that, added to K + V, gives the conserved quantity of the thermostatted run.

        The engine logs K + V + this term as ``conserved_eV``: it should stay constant (up to the
        integration error), which checks a thermostatted run the way ``total_eV`` checks NVE.
        """
