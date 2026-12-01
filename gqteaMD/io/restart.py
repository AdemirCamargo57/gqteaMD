"""Restart file serialization for resumable MD runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.thermostats.base import Thermostat

THERMOSTAT_PREFIX = "thermostat_"
BAROSTAT_PREFIX = "barostat_"


def write_restart(
    path: str | Path,
    system: System,
    state: State,
    thermostat: Thermostat | None = None,
    barostat: object | None = None,
) -> None:
    """Write a restart snapshot with system and state arrays, and the thermostat's and barostat's state if given."""
    extra_arrays = {}
    if thermostat is not None:
        extra_arrays.update({THERMOSTAT_PREFIX + key: value for key, value in thermostat.restart_state().items()})
    if barostat is not None:
        extra_arrays.update({BAROSTAT_PREFIX + key: value for key, value in barostat.restart_state().items()})
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    potential_energy = np.nan if state.energy is None else state.energy
    total_energy = state.total_energy
    if total_energy is None and state.energy is not None:
        total_energy = state.kinetic_energy(system.masses) + state.energy
    with target.open("wb") as handle:
        np.savez(
            handle,
            symbols=np.array(system.symbols, dtype=str),
            masses=system.masses,
            cell_lengths=system.cell.lengths,
            cell_periodic=np.array(system.cell.periodic, dtype=bool),
            positions=state.positions,
            velocities=state.velocities,
            forces=state.forces,
            image_flags=state.image_flags,
            energy=np.array(potential_energy, dtype=float),
            total_energy=np.array(np.nan if total_energy is None else total_energy, dtype=float),
            step=np.array(state.step, dtype=int),
            time_fs=np.array(state.time_fs, dtype=float),
            **extra_arrays,
        )


def read_restart(path: str | Path) -> tuple[System, State]:
    """Read a restart snapshot and reconstruct the system and state."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Restart file not found: {source}")

    with np.load(source, allow_pickle=False) as data:
        symbols = [str(symbol) for symbol in data["symbols"].tolist()]
        cell_lengths = np.asarray(data["cell_lengths"], dtype=float)
        cell_periodic = tuple(bool(value) for value in np.asarray(data["cell_periodic"], dtype=bool).tolist())
        system = System(
            symbols=symbols,
            masses=np.asarray(data["masses"], dtype=float),
            cell=Cell(float(cell_lengths[0]), float(cell_lengths[1]), float(cell_lengths[2]), cell_periodic),
        )
        energy_value = float(np.asarray(data["energy"], dtype=float))
        total_energy_value = float(np.asarray(data["total_energy"], dtype=float)) if "total_energy" in data else np.nan
        state = State(
            positions=np.asarray(data["positions"], dtype=float),
            velocities=np.asarray(data["velocities"], dtype=float),
            forces=np.asarray(data["forces"], dtype=float),
            image_flags=np.asarray(data["image_flags"], dtype=int),
            energy=None if np.isnan(energy_value) else energy_value,
            total_energy=None if np.isnan(total_energy_value) else total_energy_value,
            step=int(np.asarray(data["step"], dtype=int)),
            time_fs=float(np.asarray(data["time_fs"], dtype=float)),
        )

    return system, state


def _read_prefixed(path: str | Path, prefix: str) -> dict[str, np.ndarray] | None:
    with np.load(Path(path), allow_pickle=False) as data:
        saved = {key[len(prefix):]: np.asarray(data[key]) for key in data.files if key.startswith(prefix)}
    return saved or None


def read_thermostat_state(path: str | Path) -> dict[str, np.ndarray] | None:
    """Read the thermostat state saved with a restart snapshot, or None if it has none.

    Restart files written without a thermostat, or by gqteaMD before 0.12, have none.
    """
    return _read_prefixed(path, THERMOSTAT_PREFIX)


def read_barostat_state(path: str | Path) -> dict[str, np.ndarray] | None:
    """Read the barostat state saved with a restart snapshot, or None if it has none."""
    return _read_prefixed(path, BAROSTAT_PREFIX)
