"""Barostat protocol for pressure control during MD."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.forces.base import ForceProvider


class Barostat(Protocol):
    """Interface implemented by every barostat."""

    def apply(self, system: System, state: State, force_provider: ForceProvider) -> tuple[System, State]:
        """Return the system (new cell) and state after a barostat step, or both unchanged between steps."""

    def conserved_energy_term(self, system: System) -> float:
        """Energy in eV that, added to K + V (and the thermostat's term), gives the conserved quantity."""

    def restart_state(self) -> dict[str, np.ndarray]:
        """The barostat's state as arrays for the restart file, with its ``kind`` as a string array."""

    def load_restart_state(self, saved: dict[str, np.ndarray]) -> None:
        """Continue from a state ``restart_state`` returned; ValueError if it belongs to another kind."""
