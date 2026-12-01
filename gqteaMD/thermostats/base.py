"""Thermostat protocol for temperature control during MD."""

from __future__ import annotations

from typing import Protocol

import numpy as np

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

    def restart_state(self) -> dict[str, np.ndarray]:
        """The thermostat's state as arrays for the restart file, with its ``kind`` as a string array."""

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue from a state ``restart_state`` returned; ValueError if it belongs to another thermostat."""


def check_restart_kind(saved: dict[str, np.ndarray], kind: str) -> None:
    """Refuse a saved thermostat state of another kind than ``kind``."""
    saved_kind = str(saved.get("kind", "unknown"))
    if saved_kind != kind:
        raise ValueError(f"the restart file holds the state of a {saved_kind} thermostat, not of a {kind} one")
