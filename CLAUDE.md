# CLAUDE.md

Guidance for working in the **gqteaMD** repository. For end-user documentation
see [README.md](README.md) and [USER_MANUAL.md](USER_MANUAL.md).

## Overview

gqteaMD is a modular molecular-dynamics driver built around velocity-Verlet
integration and swappable force providers. Force backends: `harmonic` (mock,
for tests/dry runs), `classical` (harmonic bonds + Lennard-Jones), `uff` (a UFF
subset), `xtb` (via xtb-python/ASE or the xTB executable), and `gaussian`
(single-point forces). Temperature control is available via the Bussi (CSVR)
thermostat for NVT; the default is NVE. Excited-state (nonadiabatic) dynamics use
Tully fewest-switches surface hopping (`nonadiabatic/`), driven by a many-state
electronic provider (`tully_model` analytic models, or `gaussian_td` TD-DFT).

Python ≥3.11. Runtime deps: `numpy`, `cclib`. Optional `xtb` extra: `ase`, `xtb`.

## Commands

Run everything from `c:\gqteaMD\venv\src`.

- Install (editable, with dev tools): `python -m pip install -e .[dev]`
- Optional xTB extra: `python -m pip install -e .[xtb]`
- Tests: `python -m pytest` (currently 124 passing)
- Run from TOML: `gqteaMD run <config.toml>`
- Run from XYZ: `gqteaMD run <geom.xyz> --dt-fs 0.5 --time-fs 10 --force-provider uff`
- Reinstall after `pyproject.toml` or entry-point changes (Windows venv):
  `C:\gqteaMD\venv\Scripts\python.exe -m pip install -e .`

## Architecture

Data flow: `cli.py`/`config.py` build a `System` + `State`, then
`simulation/engine.py` runs the loop: each step calls the `Integrator`, which
calls the `ForceProvider`; an optional `SurfaceHopper` and then an optional
`Thermostat` are applied after the step; then outputs/restarts are written.

- `core/`
  - `state.py` — immutable frozen dataclasses `System` (symbols, masses, cell)
    and `State` (positions, velocities, forces, energy, step, image flags).
    Kinetic energy and `temperature` (**3N−3** degrees of freedom).
  - `cell.py` — orthorhombic cell: periodic `wrap` and `minimum_image_displacement`.
  - `units.py` — single source of truth for all unit-conversion constants.
  - `masses.py` — built-in atomic mass table.
  - `velocities.py` — Maxwell-Boltzmann initial velocities + COM-motion removal.
- `forces/` — `base.py` defines the `ForceProvider` Protocol and
  `ForceResult(energy, forces, metadata)`. Implementations: `mock.py`,
  `classical.py`, `uff.py` (+ `uff_parameters.py`), `xtb.py`, `gaussian.py`.
- `integrators/velocity_verlet.py` — the NVE integrator.
- `thermostats/` — `base.py` (`Thermostat` Protocol) + `bussi.py` (CSVR/NVT).
- `nonadiabatic/` — Tully fewest-switches surface hopping. `base.py`
  (`ElectronicResult` + `BaseElectronicProvider` adapting many-state results to
  `ForceProvider`), `amplitudes.py` (pluggable propagators: local diabatization,
  NAC vector), `decoherence.py` (none/SDM/ODC), `hopping.py` (`SurfaceHopper`
  driver), `models.py` (analytic Tully models), `gaussian_td.py` (TD-DFT backend).
  `State` carries `active_state` + complex `amplitudes`.
- `io/` — `xyz.py` (XYZ + GEOMETRY frames), `restart.py` (NumPy `.npz` restart).
- `simulation/engine.py` — `Simulation` loop, logging, restart writing.
- `cli.py` — argparse + `_build_force_provider` / `_build_thermostat` builders.
- `config.py` — thin TOML loader.

## Conventions / invariants

- **Internal units everywhere**: length Å, time fs, mass amu, energy eV,
  force eV/Å, temperature K. Convert only at provider boundaries (e.g. Gaussian
  Hartree/Bohr, xTB).
- `System`/`State` are **frozen** — never mutate; create new snapshots with
  `state.with_updates(...)`.
- **All unit conversions come from `core/units.py`** — never hardcode a constant
  (e.g. use `EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2`, not its literal value).
- A new force backend implements the `ForceProvider` protocol (`compute()`
  returning `ForceResult`) and is wired into the builders in `cli.py`.
- Tests live in `tests/`, mirror module names, and prefer physics-consistency
  checks (analytic-vs-finite-difference forces, energy conservation, temperature
  targets) over hardcoded numbers.

## Gotchas

- Minimum-image convention silently breaks if a cutoff (or cutoff + neighbor
  skin) exceeds half the smallest box length (L/2). There is no guard yet.
- UFF torsion and inversion forces are finite-difference; bonds and angles are
  analytic.
- NVE conserves the logged `total_eV`; NVT (Bussi) deliberately does **not** —
  the thermostat exchanges energy with a heat bath.
- `[dynamics] temperature_K` and the thermostat are ignored when explicit
  velocities are supplied or when resuming from a restart file.

## Related project

`gqteaMDinputBuilder.py` (a Toga GUI) at `C:\AJCamargo\gqteaWinToga\venv\src`
generates gqteaMD TOML input files in a **separate** repo. When the gqteaMD TOML
schema changes (e.g. new `[dynamics]` keys), keep that file's `generate_toml`,
its force-provider widgets, and `MANUAL_SUMMARY` in sync. `toga` is not installed
in the gqteaMD environment, so validate that file with `python -m py_compile`
rather than running it.
