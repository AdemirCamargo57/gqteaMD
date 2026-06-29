"""Thermostat protocol for temperature control during MD."""

from __future__ import annotations

from typing import Protocol

from gqteaMD.core.state import State, System


class Thermostat(Protocol):
    """Interface implemented by every thermostat backend."""

    def apply(self, system: System, state: State) -> State:
        """Return a new state with velocities adjusted for temperature control."""
