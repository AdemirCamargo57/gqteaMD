# NPT Stage C2: C-rescale Barostat — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** NPT molecular dynamics: a stochastic cell-rescaling (C-rescale) barostat that changes the box during classical and UFF runs, with exact energy bookkeeping (`conserved_eV`), restarts that continue bit for bit, the box in `GEOMETRY` and in the trajectory, two NPT examples (liquid argon, a UFF water box) and the GUI controls.

**Architecture:** A new `gqteaMD/barostats/` package (`base.py` protocol, `c_rescale.py`) mirrors the thermostats. Every `barostat_interval` steps, after the velocity-Verlet step and the thermostat, the barostat reads the molecular pressure (Stage C1's `PressureCalculator`), draws the log-volume change, scales each molecule's center of mass and the box by `mu`, scales center-of-mass velocities by `1/mu`, recomputes the forces, and books the energy change as heat. The engine swaps in the new `System` (cell), logs volume/pressure/density, writes the barostat state to RESTART, the cell to `GEOMETRY` and an extended-XYZ `Lattice=` key to the trajectory.

**Tech Stack:** Python 3.12, NumPy, pytest; WSL, conda env `gqteamd-dev`.

**Spec:** [design/2026-12-01-npt-barostat-design.md](2026-12-01-npt-barostat-design.md), section "Stage C" (C-rescale barostat, Input/output/restarts, Testing). Stage C1 (merged) provides the virial, `Molecules`, `PressureCalculator`, `density_g_cm3`, the tail correction and the pressure log columns.

## Global Constraints

- Run everything in WSL. Test command (from Windows), used below as `PYTEST <args>`:
  `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && python -m pytest -p no:cacheprovider <args>'`
- Never run `python`/`python3` on the Windows side (no project Python there; it opens an interactive interpreter or a Store stub). Git for this repo: the Bash tool with Windows paths (`cd /c/gqteaMD/venv/src && git ...`).
- Internal units: angstrom, fs, amu, eV; pressure eV/angstrom^3 internally, bar at the interface (`EV_PER_ANGSTROM3_TO_BAR`); all constants in `gqteaMD/core/units.py`.
- `System` and `State` are frozen dataclasses: create new ones (`dataclasses.replace`, `state.with_updates`); never modify an array a provider returned in place (State aliases the provider's virial and forces).
- Spec, verbatim: `d eps = -(beta_T / tau_p) (P_0 - P - kT/V) dt + sqrt(2 kT beta_T / (V tau_p)) dW` with `eps = ln V`; every `barostat_interval` steps after the step and the thermostat, `dt_p = barostat_interval * timestep_fs`; `mu = exp(d eps / 3)`; box `L <- mu L`; each molecule's center of mass `R <- mu R` with its internal geometry unchanged; its center-of-mass velocity `V <- V / mu` with internal velocities unchanged; recompute forces, energy and virial; `heat += -(dK + dU + P_0 dV)`; `conserved_energy_term() = P_0 V + heat`.
- Spec parameters (`[dynamics]`): `barostat` (`"none"` default, `"c-rescale"`), `pressure_bar` (1.0), `barostat_tau_fs` (2000.0), `barostat_compressibility_per_bar` (4.5e-5), `barostat_interval` (10); the noise uses `seed`.
- Spec requirements, each a clear error: a thermostat and `temperature_K` (no NPH); a provider that returns a virial; all three axes periodic; a nonbonded cutoff; a box compressed below twice the cutoff names the barostat.
- Spec outputs: RESTART stores the barostat state as `barostat_*` arrays (restored on resume like the thermostat, same notes when it starts fresh); `GEOMETRY` comments gain `cell=a,b,c` and `resume_from_GEOMETRY` uses it (falls back to `[cell]` for older files); barostat runs add `Lattice="a 0 0 0 b 0 0 0 c"` to trajectory frame comments, other runs write frames as before.
- Default behavior unchanged: no barostat -> same results, same log columns, same trajectory frames (GEOMETRY comment gains the `cell=` key only).
- `.gitattributes` forces LF. Branch `npt-stage-c2`; commit after each task; merging needs the owner's OK. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (an implementer whose harness requires its own model name may use that and say so).

## Spec deviations (decided while planning)

1. No command-line barostat for XYZ runs (`--barostat`, `--pressure-bar`, `--barostat-tau-fs`): quick runs offer only harmonic, UFF without a cutoff option, xTB and Gaussian, none of which can satisfy the barostat's cutoff/virial requirements. NPT is TOML-only.
2. Image flags after a barostat step are recomputed from the scaled unwrapped coordinates, so unwrapped trajectories stay continuous (the spec does not mention image flags).
3. From the Stage C1 final review: a shared `PressureCalculator.for_provider` factory and a fail-fast `require_virial` check (Task 1) before the first, possibly expensive, force call.

## File Structure

- Modify `gqteaMD/core/pressure.py` (`require_virial`, `PressureCalculator.for_provider`), `gqteaMD/simulation/engine.py`, `gqteaMD/io/restart.py`, `gqteaMD/cli.py`.
- Create `gqteaMD/barostats/__init__.py`, `gqteaMD/barostats/base.py`, `gqteaMD/barostats/c_rescale.py`.
- Create `tools/make_argon_box.py`, `tools/make_water_box.py`, `examples/argon_box.xyz`, `examples/classical_argon_npt.toml`, `examples/water_box.xyz`, `examples/uff_water_box_npt.toml`.
- Tests: `tests/test_pressure.py` (append), new `tests/test_barostat.py`, new `tests/test_examples_npt.py`.
- Docs (Task 7): `USER_MANUAL.md` (+ regenerated site files), `README.md`, `docs/index.html`, `docs/student-guide.html`, `CHANGELOG.md`, `CLAUDE.md`; companion GUI.

---

### Task 0: Branch (controller)

- [ ] `cd /c/gqteaMD/venv/src && git checkout main && git checkout -b npt-stage-c2`

---

### Task 1: Fail fast on providers without a virial; a shared calculator factory

**Files:**
- Modify: `gqteaMD/core/pressure.py`, `gqteaMD/simulation/engine.py` (`run`, `_pressure_bar`)
- Test: `tests/test_pressure.py` (append)

**Interfaces:**
- Produces: `require_virial(provider, purpose: str) -> None` (raises `ValueError(f"{purpose} needs a force provider that computes the virial (classical or uff)")` when the provider has no `molecule_bonds`); `PressureCalculator.for_provider(system, provider, purpose) -> PressureCalculator`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_pressure.py`)

```python
def test_a_provider_without_a_virial_is_refused_before_any_force_call():
    from gqteaMD.forces.base import ForceResult
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation

    class Counting:
        calls = 0

        def compute(self, system, state):
            Counting.calls += 1
            return ForceResult(energy=0.0, forces=np.zeros_like(state.positions))

    system, state = _argon_box()
    simulation = Simulation(system, state, VelocityVerletIntegrator(1.0), Counting(), log_pressure=True)
    with pytest.raises(ValueError, match=r"\[output\] log_pressure needs a force provider that computes the virial"):
        simulation.run(1, log_path=None)
    assert Counting.calls == 0


def test_a_pressure_calculator_for_a_provider():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    bonds = [HarmonicBond(0, 1, 1.0, 4.2)]
    provider = ClassicalForceProvider(["Ar"] * system.natoms, bonds, {"Ar": ARGON}, cutoff_angstrom=8.0)
    calculator = PressureCalculator.for_provider(system, provider, "The barostat")
    assert calculator.molecules.count == system.natoms - 1
    with pytest.raises(ValueError, match="The barostat needs a force provider that computes the virial"):
        PressureCalculator.for_provider(system, object(), "The barostat")
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_pressure.py -q -k "before_any_force_call or for_a_provider"` → the first fails with `assert 1 == 0` (the error comes only after a force call), the second with `AttributeError: ... has no attribute 'for_provider'`.

- [ ] **Step 3: Implement**

`gqteaMD/core/pressure.py`: add above the class

```python
def require_virial(provider: object, purpose: str) -> None:
    """Refuse a force provider without a virial (only classical and UFF have one), before any force call."""
    if getattr(provider, "molecule_bonds", None) is None:
        raise ValueError(f"{purpose} needs a force provider that computes the virial (classical or uff)")
```

and in `PressureCalculator`:

```python
    @classmethod
    def for_provider(cls, system: System, provider: object, purpose: str) -> "PressureCalculator":
        """A calculator whose molecules come from the provider's bonds (call after its first force call)."""
        require_virial(provider, purpose)
        return cls(system, provider.molecule_bonds())
```

`gqteaMD/simulation/engine.py`:
- import `require_virial` with `PressureCalculator`;
- in `run`, after the argument checks and before the `if self.state.energy is None or ...` block: `if self.log_pressure: require_virial(self.force_provider, "[output] log_pressure")`;
- `_pressure_bar` becomes:

```python
    def _pressure_bar(self) -> float:
        """The molecular pressure of the current state (molecules from the provider's bonds)."""
        if self._pressure is None:
            self._pressure = PressureCalculator.for_provider(self.system, self.force_provider, "[output] log_pressure")
        return self._pressure.pressure_bar(self.system, self.state)
```

- [ ] **Step 4: Run the tests and watch them pass** — `PYTEST tests/test_pressure.py -q` → pass (the C1 test `test_log_pressure_needs_a_provider_with_a_virial` still passes); `PYTEST -q` → 321 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/core/pressure.py gqteaMD/simulation/engine.py tests/test_pressure.py
git commit -m "Refuse providers without a virial before the first force call; PressureCalculator.for_provider

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: The C-rescale barostat

**Files:**
- Create: `gqteaMD/barostats/__init__.py`, `gqteaMD/barostats/base.py`, `gqteaMD/barostats/c_rescale.py`
- Test: `tests/test_barostat.py` (new)

**Interfaces:**
- Consumes: `PressureCalculator.for_provider` (Task 1), `Molecules` (`.index`, `.local_positions`, `.centers`, `.center_velocities`), `check_restart_kind` (`gqteaMD/thermostats/base.py`).
- Produces: `Barostat` protocol (`apply(system, state, force_provider) -> tuple[System, State]`, `conserved_energy_term(system) -> float`, `restart_state() -> dict[str, np.ndarray]`, `load_restart_state(saved)`); `CRescaleBarostat(pressure_bar, temperature_K, tau_fs, compressibility_per_bar, timestep_fs, interval=10, seed=None)` with attributes `pressure_bar`, `temperature_K`, `tau_fs`, `compressibility_per_bar`, `timestep_fs`, `interval`, `heat_eV`, and the static method `scale(system, state, mu, molecules) -> tuple[System, State]`.

Behavior: `apply` returns `(system, state)` unchanged (the same objects) unless `state.step % interval == 0`; on a barostat step it needs `state.energy` and `state.virial` (the engine always has them after a step). Validation messages (exact): `C-rescale temperature_K must be positive`, `C-rescale tau_fs must be positive`, `C-rescale compressibility_per_bar must be positive`, `C-rescale timestep_fs must be positive`, `C-rescale interval must be a positive integer`, `The barostat needs a cell periodic along x, y and z`; a failing force call after scaling is re-raised as `The barostat shrank the box to A x B x C angstrom: <original message>`; restart kind `"c-rescale"`.

- [ ] **Step 1: Write the failing tests** (`tests/test_barostat.py`)

```python
"""The C-rescale barostat: scaling, energy bookkeeping, constraints, restarts and refusals."""

from dataclasses import replace

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint, Rattle
from gqteaMD.core.molecules import Molecules
from gqteaMD.core.state import State, System
from gqteaMD.core.units import EV_PER_ANGSTROM3_TO_BAR
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

ARGON = LennardJonesType(0.0104, 3.40)


def _argon(n_side=2, lattice=5.72, temperature=90.0, seed=1, cutoff=5.0, step=10):
    """An fcc argon box (32 atoms, 11.44 angstrom) with forces, energy and virial, at a barostat step."""
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    positions = np.array(
        [(np.array([i, j, k]) + b) * lattice for i in range(n_side) for j in range(n_side) for k in range(n_side) for b in basis]
    )
    box = n_side * lattice
    system = System(["Ar"] * len(positions), np.full(len(positions), 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * len(positions), [], {"Ar": ARGON}, cutoff_angstrom=cutoff,
                                      tail_correction=True)
    state = State(positions, initial_velocities(system, positions, temperature, seed=seed), np.zeros_like(positions))
    return system, _with_forces(provider, system, state.with_updates(step=step)), provider


def _with_forces(provider, system, state):
    result = provider.compute(system, state)
    return state.with_updates(forces=result.forces, energy=result.energy, virial=result.virial,
                              total_energy=state.kinetic_energy(system.masses) + result.energy)


def _barostat(**overrides):
    from gqteaMD.barostats.c_rescale import CRescaleBarostat

    params = dict(pressure_bar=1.0, temperature_K=90.0, tau_fs=500.0, compressibility_per_bar=2.0e-4,
                  timestep_fs=5.0, interval=10, seed=3)
    params.update(overrides)
    return CRescaleBarostat(**params)


def _conserved(barostat, system, state):
    return state.kinetic_energy(system.masses) + state.energy + barostat.conserved_energy_term(system)


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"temperature_K": 0.0}, "temperature_K must be positive"),
        ({"tau_fs": 0.0}, "tau_fs must be positive"),
        ({"compressibility_per_bar": 0.0}, "compressibility_per_bar must be positive"),
        ({"timestep_fs": 0.0}, "timestep_fs must be positive"),
        ({"interval": 0}, "interval must be a positive integer"),
    ],
)
def test_parameters_are_checked(bad, message):
    with pytest.raises(ValueError, match=message):
        _barostat(**bad)


def test_the_barostat_acts_only_every_interval_steps():
    system, state, provider = _argon(step=7)
    new_system, new_state = _barostat().apply(system, state, provider)
    assert new_system is system and new_state is state


def test_the_conserved_term_is_p0_v_plus_the_heat():
    system, _state, _provider = _argon()
    barostat = _barostat(pressure_bar=250.0)
    assert barostat.conserved_energy_term(system) == pytest.approx(250.0 / EV_PER_ANGSTROM3_TO_BAR * system.cell.volume)


def test_scaling_moves_whole_molecules_and_their_centers():
    """Two diatomics, one across the box face: bonds keep their vectors, centers scale by mu,
    center-of-mass velocities by 1/mu, internal velocities stay, unwrapped coordinates stay continuous."""
    from gqteaMD.barostats.c_rescale import CRescaleBarostat

    cell = Cell(11.44, 11.44, 11.44)
    system = System(["Ar"] * 4, np.array([39.948, 20.0, 39.948, 39.948]), cell)
    positions = np.array([[0.2, 5.0, 5.0], [10.44, 5.0, 5.0], [5.0, 2.0, 3.0], [5.0, 3.5, 3.0]])  # 0-1 across x
    velocities = np.random.default_rng(2).normal(0.0, 0.01, (4, 3))
    state = State(positions, velocities, np.zeros((4, 3)), image_flags=np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -1]]))
    molecules = Molecules(4, [(0, 1), (2, 3)])
    mu = 1.05
    new_system, new_state = CRescaleBarostat.scale(system, state, mu, molecules)
    np.testing.assert_allclose(new_system.cell.lengths, cell.lengths * mu)
    old = molecules.local_positions(cell, state.unwrapped_positions(cell))
    new = new_state.unwrapped_positions(new_system.cell)
    for a, b in ((0, 1), (2, 3)):
        np.testing.assert_allclose(new[a] - new[b], old[a] - old[b], atol=1e-12)  # bond vectors unchanged
    np.testing.assert_allclose(molecules.centers(system.masses, new), mu * molecules.centers(system.masses, old), atol=1e-12)
    old_v = molecules.center_velocities(system.masses, velocities)
    np.testing.assert_allclose(molecules.center_velocities(system.masses, new_state.velocities), old_v / mu, atol=1e-15)
    np.testing.assert_allclose(new_state.velocities[0] - new_state.velocities[1], velocities[0] - velocities[1], atol=1e-15)
    assert np.all((new_state.positions >= 0.0) & (new_state.positions < new_system.cell.lengths))


def test_the_energy_bookkeeping_is_exact():
    system, state, provider = _argon()
    barostat = _barostat(pressure_bar=2000.0)
    before = _conserved(barostat, system, state)
    new_system, new_state = barostat.apply(system, state, provider)
    assert new_system.cell.volume != pytest.approx(system.cell.volume, rel=1e-9)  # the box moved
    assert _conserved(barostat, new_system, new_state) == pytest.approx(before, rel=1e-12, abs=1e-12)
    assert new_state.total_energy == pytest.approx(new_state.kinetic_energy(system.masses) + new_state.energy)


def test_bond_constraints_stay_satisfied():
    system, state, _provider = _argon()
    positions = state.positions.copy()
    for m in range(0, system.natoms, 2):
        positions[m + 1] = positions[m] + np.array([1.8, 0.0, 0.0])
    constraints = tuple(BondConstraint(m, m + 1, 1.8) for m in range(0, system.natoms, 2))
    system = replace(system, constraints=constraints)
    rattle = Rattle(constraints)
    velocities = rattle.apply_velocities(system.cell, system.masses, positions, state.velocities)
    provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=5.0)
    state = _with_forces(provider, system, state.with_updates(positions=positions, velocities=velocities))
    new_system, new_state = _barostat(pressure_bar=5000.0).apply(system, state, provider)
    assert rattle.max_length_error(new_system.cell, new_state.positions) < 1e-12
    projected = rattle.apply_velocities(new_system.cell, system.masses, new_state.positions, new_state.velocities)
    np.testing.assert_allclose(projected, new_state.velocities, atol=1e-12)


def test_a_restored_barostat_continues_exactly():
    system, state, provider = _argon()
    original = _barostat(pressure_bar=500.0)
    original.heat_eV = 0.125
    restored = _barostat(pressure_bar=500.0, seed=99)
    restored.load_restart_state(original.restart_state())
    a = original.apply(system, state, provider)
    b = restored.apply(system, state, provider)
    np.testing.assert_array_equal(a[1].positions, b[1].positions)
    np.testing.assert_array_equal(a[0].cell.lengths, b[0].cell.lengths)
    assert restored.heat_eV == original.heat_eV
    from gqteaMD.thermostats.bussi import BussiThermostat

    with pytest.raises(ValueError, match="c-rescale"):
        restored.load_restart_state(BussiThermostat(90.0, 100.0, 5.0, seed=1).restart_state())


def test_a_box_squeezed_below_twice_the_cutoff_names_the_barostat():
    system, state, provider = _argon(step=1)
    barostat = _barostat(pressure_bar=1.0e5, compressibility_per_bar=1.0e-3, tau_fs=10.0, timestep_fs=1.0, interval=1)
    with pytest.raises(ValueError, match="The barostat shrank the box to"):
        barostat.apply(system, state, provider)


def test_the_barostat_needs_a_virial_and_a_periodic_cell():
    from gqteaMD.forces.base import ForceResult

    class NoVirial:
        def compute(self, system, state):
            return ForceResult(energy=0.0, forces=np.zeros_like(state.positions))

    system, state, provider = _argon()
    with pytest.raises(ValueError, match="The barostat needs a force provider that computes the virial"):
        _barostat().apply(system, state, NoVirial())
    slab = replace(system, cell=Cell(11.44, 11.44, 11.44, periodic=(True, True, False)))
    with pytest.raises(ValueError, match="periodic along x, y and z"):
        _barostat().apply(slab, state, provider)
```

- [ ] **Step 2: Run them and watch them fail** — `PYTEST tests/test_barostat.py -q` → collection error `No module named 'gqteaMD.barostats'`.

- [ ] **Step 3: Implement**

`gqteaMD/barostats/__init__.py`:

```python
"""Barostats for pressure control (NPT) during molecular dynamics."""

from gqteaMD.barostats.base import Barostat
from gqteaMD.barostats.c_rescale import CRescaleBarostat

__all__ = ["Barostat", "CRescaleBarostat"]
```

`gqteaMD/barostats/base.py`:

```python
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
```

`gqteaMD/barostats/c_rescale.py`:

```python
"""Stochastic cell rescaling (C-rescale) barostat.

Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), isotropic. With eps = ln V,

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
        seed: int | None = None,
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
            raise ValueError(f"The barostat shrank the box to {a:.3f} x {b:.3f} x {c:.3f} angstrom: {error}") from error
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
```

- [ ] **Step 4: Run the tests and watch them pass** — `PYTEST tests/test_barostat.py -q` → 13 passed (5 parametrized + 8); `PYTEST -q` → 334 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/barostats tests/test_barostat.py
git commit -m "C-rescale barostat: molecular center-of-mass rescaling with exact energy bookkeeping

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: The engine runs the barostat; restart, trajectory and GEOMETRY carry the box

**Files:**
- Modify: `gqteaMD/io/restart.py`, `gqteaMD/simulation/engine.py`
- Test: `tests/test_barostat.py` (append)

**Interfaces:**
- Consumes: `CRescaleBarostat` / `Barostat` (Task 2), `require_virial` (Task 1).
- Produces: `write_restart(path, system, state, thermostat=None, barostat=None)`; `read_barostat_state(path) -> dict | None` (keys with prefix `barostat_`); `Simulation(..., barostat=None)`: applies the barostat after the thermostat each step, logs the pressure columns whenever a barostat is present, adds `barostat.conserved_energy_term(system)` to `conserved_eV`, writes the barostat state to RESTART, `Lattice="..."` in trajectory comments (barostat runs only), `cell=a,b,c` in every GEOMETRY comment.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_barostat.py`)

```python
def _run_npt(tmp_path, steps=10, barostat=None):
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.langevin import LangevinThermostat

    system, state, provider = _argon(step=0)
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=LangevinThermostat(90.0, 100.0, 5.0, seed=1), barostat=barostat)
    simulation.run(steps, trajectory_path=tmp_path / "traj.xyz", log_path=tmp_path / "md.log",
                   geometry_path=tmp_path / "GEOMETRY", restart_path=tmp_path / "RESTART", restart_interval=steps)
    return simulation


def _comments(path, natoms):
    lines = path.read_text().splitlines()
    return [lines[i] for i in range(1, len(lines), natoms + 2)]


def test_an_npt_run_logs_the_box_and_writes_it_everywhere(tmp_path):
    from gqteaMD.io.restart import read_barostat_state, read_restart

    simulation = _run_npt(tmp_path, barostat=_barostat(interval=2, pressure_bar=500.0))
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    volumes = [float(line.split()[header.index("volume_A3")]) for line in lines[1:]]
    assert len(set(volumes)) > 1
    a, b, c = simulation.system.cell.lengths
    assert volumes[-1] == pytest.approx(a * b * c, rel=1e-8)
    last = _comments(tmp_path / "traj.xyz", simulation.system.natoms)[-1]
    assert f'Lattice="{a:.8f} 0.0 0.0 0.0 {b:.8f} 0.0 0.0 0.0 {c:.8f}"' in last
    assert f"cell={a:.8f},{b:.8f},{c:.8f}" in (tmp_path / "GEOMETRY").read_text().splitlines()[1]
    assert str(read_barostat_state(tmp_path / "RESTART")["kind"]) == "c-rescale"
    np.testing.assert_allclose(read_restart(tmp_path / "RESTART")[0].cell.lengths, simulation.system.cell.lengths)


def test_without_a_barostat_frames_have_no_lattice_and_geometry_has_the_cell(tmp_path):
    from gqteaMD.io.restart import read_barostat_state

    simulation = _run_npt(tmp_path, steps=4)
    assert all("Lattice=" not in comment for comment in _comments(tmp_path / "traj.xyz", simulation.system.natoms))
    assert "cell=11.44000000,11.44000000,11.44000000" in (tmp_path / "GEOMETRY").read_text().splitlines()[1]
    assert read_barostat_state(tmp_path / "RESTART") is None
    assert (tmp_path / "md.log").read_text().splitlines()[0].split()[-1] == "conserved_eV"
    assert "volume_A3" not in (tmp_path / "md.log").read_text().splitlines()[0]


def test_the_logged_conserved_energy_includes_the_barostat(tmp_path):
    """conserved_eV = total_eV + thermostat term + P_0 V + barostat heat."""
    barostat = _barostat(interval=2, pressure_bar=500.0)
    simulation = _run_npt(tmp_path, barostat=barostat)
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    last = [float(v) for v in lines[-1].split()]
    expected = (last[header.index("total_eV")] + simulation.thermostat.conserved_energy_term()
                + barostat.conserved_energy_term(simulation.system))
    assert last[header.index("conserved_eV")] == pytest.approx(expected, abs=2e-8)
```

- [ ] **Step 2: Run them and watch them fail** — `PYTEST tests/test_barostat.py -q -k "npt_run or without_a_barostat or includes_the_barostat"` → fail (`TypeError: ... unexpected keyword argument 'barostat'`, `ImportError: read_barostat_state`).

- [ ] **Step 3: Implement**

`gqteaMD/io/restart.py`:
- Add `BAROSTAT_PREFIX = "barostat_"` next to `THERMOSTAT_PREFIX`.
- `write_restart(path, system, state, thermostat=None, barostat=None)`: build the extra arrays from both (`THERMOSTAT_PREFIX + key` for the thermostat's `restart_state()`, `BAROSTAT_PREFIX + key` for the barostat's) and pass all of them to `np.savez`. (Type the parameter as `object | None` or import the `Barostat` protocol; avoid an import cycle: `gqteaMD.barostats` imports `core.pressure`, which does not import `io.restart`.)
- Factor the reader:

```python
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
```

`gqteaMD/simulation/engine.py`:
- `__init__` gains `barostat=None` (after `log_pressure`); store `self.barostat = barostat`; `self.log_pressure = bool(log_pressure) or barostat is not None`.
- `run`: the fail-fast line becomes `if self.log_pressure: require_virial(self.force_provider, "[output] log_pressure" if self.barostat is None else "The barostat")`. In the step loop, after the thermostat:

```python
            if self.barostat is not None:
                self.system, self.state = self.barostat.apply(self.system, self.state, self.force_provider)
```

- `_logs_conserved_energy`: `return (self.thermostat is not None and hasattr(self.thermostat, "conserved_energy_term")) or self.barostat is not None`.
- `_write_log`, conserved part:

```python
        if self._logs_conserved_energy():
            conserved = total
            if self.thermostat is not None:
                conserved += self.thermostat.conserved_energy_term()
            if self.barostat is not None:
                conserved += self.barostat.conserved_energy_term(self.system)
            line += f" {conserved:16.8f}"
```

- `_write_frame`: after building `comment`, add

```python
        if self.barostat is not None:
            a, b, c = self.system.cell.lengths
            comment += f' Lattice="{a:.8f} 0.0 0.0 0.0 {b:.8f} 0.0 0.0 0.0 {c:.8f}"'
```

- `_write_geometry`: the comment becomes `f"step={...} time_fs={...:.8f} cell={a:.8f},{b:.8f},{c:.8f} units=angstrom,angstrom/fs,eV/angstrom"` with `a, b, c = self.system.cell.lengths`.
- `_write_restart_if_needed`: `write_restart(temporary, self.system, self.state, thermostat=self.thermostat, barostat=self.barostat)`.

- [ ] **Step 4: Run the tests and watch them pass** — `PYTEST tests/test_barostat.py tests/test_thermostat_restart.py tests/test_restart.py tests/test_simulation_output.py tests/test_cli.py -q` → pass; `PYTEST -q` → 337 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/io/restart.py gqteaMD/simulation/engine.py tests/test_barostat.py
git commit -m "Engine runs the barostat: box in the log, RESTART, GEOMETRY and the trajectory (Lattice=)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: TOML input, refusals, restored state, GEOMETRY resume

**Files:**
- Modify: `gqteaMD/cli.py` (`run_config_command`, new `_build_barostat`, generalize `_restore_thermostat`, `_read_output_restart`, `_parse_output_restart_comment`)
- Test: `tests/test_barostat.py` (append)

**Interfaces:**
- Consumes: `CRescaleBarostat` (Task 2), `read_barostat_state`, `Simulation(..., barostat=)` (Task 3), `require_virial` (Task 1).
- Produces: `[dynamics] barostat` (`"none"` default; `"c-rescale"`, also `"crescale"`, `"c_rescale"`), `pressure_bar`, `barostat_tau_fs`, `barostat_compressibility_per_bar`, `barostat_interval`; `_build_barostat(dynamics_config, thermostat, force_provider) -> CRescaleBarostat | None`; `_parse_output_restart_comment(comment) -> tuple[int, float, tuple[float, float, float] | None]`.

Messages (exact): `Unknown barostat: X (use none or c-rescale)`; `The barostat needs a thermostat (NPT): set [dynamics] thermostat`; `The barostat needs [dynamics] temperature_K`; `The barostat needs a force provider that computes the virial (classical or uff)` (via `require_virial`); `The barostat needs a nonbonded cutoff: set [force_provider] cutoff_angstrom`. Resume notes as for the thermostat, with "barostat" in place of "thermostat" (e.g. `RESTART has no barostat state (no barostat, or gqteaMD before 0.12): the barostat starts fresh`).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_barostat.py`)

```python
def _npt_toml(folder, steps, barostat='barostat = "c-rescale"', thermostat='thermostat = "langevin"',
              provider=None, resume=False):
    folder.mkdir(exist_ok=True)
    system, state, _provider = _argon(step=0)
    atoms = "\n".join(f"Ar {x:.10f} {y:.10f} {z:.10f}" for x, y, z in state.positions)
    (folder / "argon.xyz").write_text(f"{system.natoms}\nargon\n{atoms}\n")
    provider = provider or (
        '[force_provider]\ntype = "classical"\ncutoff_angstrom = 5.0\ntail_correction = true\n'
        "[force_provider.lennard_jones.Ar]\nepsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"
    )
    path = folder / "argon.toml"
    path.write_text(
        '[input]\nxyz = "argon.xyz"\n[cell]\na = 11.44\nb = 11.44\nc = 11.44\n'
        f"[dynamics]\ntimestep_fs = 5.0\nsteps = {steps}\ntemperature_K = 90.0\nseed = 4\n{thermostat}\n"
        f"{barostat}\npressure_bar = 300.0\nbarostat_tau_fs = 500.0\nbarostat_compressibility_per_bar = 2e-4\n"
        f"barostat_interval = 5\n{provider}\n"
        f"[restart]\ninterval = 20\nresume_from_RESTART = {'true' if resume else 'false'}\n",
        encoding="utf-8",
    )
    return path


def _log_rows(folder):
    lines = (folder / "argon_gqteaMD.log").read_text().splitlines()
    header = lines[0].split()
    cpu = header.index("CPU_s")
    return header, {int(l.split()[0]): [v for i, v in enumerate(l.split()) if i != cpu] for l in lines[1:]}


def test_a_toml_npt_run_changes_the_box(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_npt_toml(tmp_path, steps=20))
    header, rows = _log_rows(tmp_path)
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    volume = header.index("volume_A3") - 1  # the CPU column was removed before it
    assert len({row[volume] for row in rows.values()}) > 1


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"thermostat": ""}, r"needs a thermostat \(NPT\)"),
        ({"barostat": 'barostat = "berendsen"'}, r"Unknown barostat: berendsen \(use none or c-rescale\)"),
        ({"provider": '[force_provider]\ntype = "harmonic"\n'}, "needs a force provider that computes the virial"),
        ({"provider": '[force_provider]\ntype = "classical"\n[force_provider.lennard_jones.Ar]\n'
                      "epsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"}, "needs a nonbonded cutoff"),
    ],
)
def test_the_barostat_requirements_are_clear(tmp_path, changes, message):
    from gqteaMD.cli import run_config_command

    with pytest.raises(ValueError, match=message):
        run_config_command(_npt_toml(tmp_path, steps=5, **changes))


def test_a_resumed_npt_run_continues_bit_for_bit(tmp_path):
    from gqteaMD.cli import run_config_command
    from gqteaMD.io.restart import read_restart

    run_config_command(_npt_toml(tmp_path / "straight", steps=40))
    run_config_command(_npt_toml(tmp_path / "split", steps=20))
    run_config_command(_npt_toml(tmp_path / "split", steps=20, resume=True))
    straight_system, straight = read_restart(tmp_path / "straight" / "RESTART")
    split_system, split = read_restart(tmp_path / "split" / "RESTART")
    assert straight.step == split.step == 40
    np.testing.assert_array_equal(split_system.cell.lengths, straight_system.cell.lengths)
    np.testing.assert_array_equal(split.positions, straight.positions)
    np.testing.assert_array_equal(split.velocities, straight.velocities)
    _header, straight_rows = _log_rows(tmp_path / "straight")
    _header, split_rows = _log_rows(tmp_path / "split")
    for step in range(20, 41):
        assert split_rows[step] == straight_rows[step]


def test_geometry_resume_takes_the_cell_from_geometry(tmp_path):
    from gqteaMD.cli import _read_output_restart
    from gqteaMD.io.restart import write_restart

    (tmp_path / "GEOMETRY").write_text(
        "1\nstep=7 time_fs=1.25000000 cell=12.00000000,13.00000000,14.00000000 units=angstrom,angstrom/fs,eV/angstrom\n"
        "Ar 1 2 3 0.1 0.2 0.3 -1 -2 -3\n",
        encoding="utf-8",
    )
    write_restart(tmp_path / "RESTART", System(["Ar"], np.array([39.948]), Cell(12.0, 13.0, 14.0)),
                  State(np.ones((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), energy=0.5, step=7, time_fs=1.25))
    system, state = _read_output_restart({"cell": {"a": 10.0, "b": 10.0, "c": 10.0}}, tmp_path, tmp_path / "RESTART")
    np.testing.assert_allclose(system.cell.lengths, [12.0, 13.0, 14.0])
    assert state.step == 7
```

- [ ] **Step 2: Run them and watch them fail** — `PYTEST tests/test_barostat.py -q -k "toml or requirements or resumed or geometry_resume"` → fail (no barostat built: the log has no `volume_A3`; no errors raised; GEOMETRY cell ignored).

- [ ] **Step 3: Implement in `gqteaMD/cli.py`**

- Imports: `from gqteaMD.barostats.c_rescale import CRescaleBarostat`, `from gqteaMD.core.pressure import require_virial`, and `read_barostat_state` from `gqteaMD.io.restart`.
- Add:

```python
C_RESCALE_NAMES = {"c-rescale", "crescale", "c_rescale"}


def _build_barostat(dynamics_config: dict, thermostat: Thermostat | None, force_provider) -> CRescaleBarostat | None:
    """Create the barostat of the TOML [dynamics] section, or None; refuse what NPT cannot run with."""
    name = str(dynamics_config.get("barostat", "none")).strip().lower()
    if name in {"", "none"}:
        return None
    if name not in C_RESCALE_NAMES:
        raise ValueError(f"Unknown barostat: {name} (use none or c-rescale)")
    if thermostat is None:
        raise ValueError("The barostat needs a thermostat (NPT): set [dynamics] thermostat")
    temperature = dynamics_config.get("temperature_K")
    if temperature is None:
        raise ValueError("The barostat needs [dynamics] temperature_K")
    require_virial(force_provider, "The barostat")
    if getattr(force_provider, "cutoff_angstrom", None) is None:
        raise ValueError("The barostat needs a nonbonded cutoff: set [force_provider] cutoff_angstrom")
    seed = dynamics_config.get("seed")
    return CRescaleBarostat(
        pressure_bar=float(dynamics_config.get("pressure_bar", 1.0)),
        temperature_K=float(temperature),
        tau_fs=float(dynamics_config.get("barostat_tau_fs", 2000.0)),
        compressibility_per_bar=float(dynamics_config.get("barostat_compressibility_per_bar", 4.5e-5)),
        timestep_fs=float(dynamics_config["timestep_fs"]),
        interval=int(dynamics_config.get("barostat_interval", 10)),
        seed=None if seed is None else int(seed),
    )
```

  (The thermostat must already be required before `temperature_K` is checked: `_build_thermostat` already refuses a thermostat without `temperature_K`, so the second message is reached only by direct calls.)
- Generalize `_restore_thermostat` into `_restore_state(target, reader, label: str, restart_path: Path, step: int)`: the same logic and messages with `label` in place of the word "thermostat" (e.g. `f"{name} has no {label} state (no {label}, or gqteaMD before 0.12): the {label} starts fresh"`, `f"the {label} state in {name} is from step {restart_step} and the geometry from step {step}: the {label} starts fresh"`, `f"{error}: the {label} starts fresh"`). Keep `_restore_thermostat(thermostat, restart_path, step)` as a one-line wrapper calling `_restore_state(thermostat, read_thermostat_state, "thermostat", restart_path, step)` (existing tests import it indirectly through runs; messages must not change).
- `run_config_command`: after `force_provider = _build_force_provider(...)`:

```python
    barostat = _build_barostat(dynamics_config, thermostat, force_provider)
    if resuming and barostat is not None:
        _restore_state(barostat, read_barostat_state, "barostat", restart_path, state.step)
```

  and pass `barostat=barostat` to `Simulation(...)`.
- `_parse_output_restart_comment(comment)` returns `(step, time_fs, cell)` where `cell` is `tuple(float(x) for x in values["cell"].split(","))` if a `cell` key is present, else `None`; `_read_output_restart` uses `Cell(*cell)` when it is not None, else the TOML `[cell]` as now. Update every caller of `_parse_output_restart_comment` (grep for it).

- [ ] **Step 4: Run the tests and watch them pass** — `PYTEST tests/test_barostat.py tests/test_cli.py tests/test_thermostat_restart.py -q` → pass; `PYTEST -q` → 344 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/cli.py tests/test_barostat.py
git commit -m "[dynamics] barostat = \"c-rescale\": TOML keys, refusals, restored state, GEOMETRY cell on resume

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Physics checks of NPT

**Files:**
- Test: `tests/test_barostat.py` (append)

**Interfaces:** consumes everything above; no production code (a failure here is a finding to investigate, not a tolerance to loosen).

- [ ] **Step 1: Write the tests** (append to `tests/test_barostat.py`)

```python
def _ideal_gas_volumes(n=32, temperature=300.0, mean_volume=2000.0, steps=30000, equilibration=2000):
    """Non-interacting argon (epsilon = 0) under Langevin + C-rescale: the sampled volumes."""
    from gqteaMD.core.units import BOLTZMANN_EV_PER_K
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.langevin import LangevinThermostat

    kt = BOLTZMANN_EV_PER_K * temperature
    pressure_bar = (n + 1) * kt / mean_volume * EV_PER_ANGSTROM3_TO_BAR
    box = mean_volume ** (1.0 / 3.0)
    rng = np.random.default_rng(6)
    positions = rng.uniform(0.0, box, (n, 3))
    system = System(["Ar"] * n, np.full(n, 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * n, [], {"Ar": LennardJonesType(0.0, 3.4)}, cutoff_angstrom=1.0)
    state = State(positions, initial_velocities(system, positions, temperature, seed=7), np.zeros_like(positions))
    barostat = _barostat(pressure_bar=pressure_bar, temperature_K=temperature, tau_fs=500.0,
                         compressibility_per_bar=1.0 / pressure_bar, timestep_fs=5.0, interval=1, seed=8)
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=LangevinThermostat(temperature, 50.0, 5.0, seed=9), barostat=barostat)
    volumes = []
    for _ in range(steps):
        simulation.run(1)
        if simulation.state.step > equilibration:
            volumes.append(simulation.system.cell.volume)
    return np.array(volumes), (n + 1) * kt / (pressure_bar / EV_PER_ANGSTROM3_TO_BAR), n


def test_an_ideal_gas_samples_the_exact_npt_volume_distribution():
    """P(V) ~ V^N exp(-P_0 V / kT): <V> = (N + 1) kT / P_0, Var(V) = (N + 1) (kT / P_0)^2."""
    volumes, mean_expected, n = _ideal_gas_volumes()
    assert np.mean(volumes) == pytest.approx(mean_expected, rel=0.04)
    assert np.var(volumes) == pytest.approx(mean_expected**2 / (n + 1), rel=0.25)


def test_an_npt_lennard_jones_liquid_holds_its_pressure_and_conserves_its_energy(tmp_path):
    """108 argon atoms at 90 K and 1 bar: <P> = P_0 within the statistical error, conserved_eV
    varies only by the integration error while total_eV moves."""
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation
    from gqteaMD.thermostats.bussi import BussiThermostat

    system, state, _provider = _argon(n_side=3, step=0, cutoff=7.5)
    provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=7.5,
                                      tail_correction=True)
    barostat = _barostat(pressure_bar=1.0, tau_fs=1000.0, compressibility_per_bar=2.0e-4, interval=10, seed=11)
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=BussiThermostat(90.0, 100.0, 5.0, seed=12), barostat=barostat)
    simulation.run(12000, log_path=tmp_path / "md.log", log_interval=10)
    lines = (tmp_path / "md.log").read_text().splitlines()
    header = lines[0].split()
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])[200:]  # after 10 ps
    pressure = rows[:, header.index("pressure_bar")]
    density = rows[:, header.index("density_g_cm3")]
    assert abs(np.mean(pressure) - 1.0) < 120.0
    assert 1.25 < np.mean(density) < 1.50
    conserved = rows[:, header.index("conserved_eV")]
    total = rows[:, header.index("total_eV")]
    assert np.ptp(conserved) < 0.1 * np.ptp(total)
```

(`simulation.run(1)` per step in the ideal-gas test writes no files; it reuses the state, so it is the same as one long run.)

- [ ] **Step 2: Run them** — `PYTEST tests/test_barostat.py -q -k "ideal_gas or lennard_jones_liquid" --durations=3`.
Expected: both pass; note the runtimes (target: under 30 s each) and, for the report, the measured `<V>`/expected, `Var(V)`/expected, `<P>`, mean density and the conserved/total ranges (print them with a one-off WSL `python -c` that imports `_ideal_gas_volumes` from `tests/test_barostat.py` with `sys.path` set to `tests/`).
If a test fails, do NOT loosen it or change its parameters: report the numbers (DONE_WITH_CONCERNS) — the controller decides.

- [ ] **Step 3: Full suite** — `PYTEST -q` → 346 passed.

- [ ] **Step 4: Commit**

```bash
git add tests/test_barostat.py
git commit -m "tests: NPT physics — exact ideal-gas volume distribution, LJ liquid pressure and conserved energy

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Examples and measured runs

**Files:**
- Create: `tools/make_argon_box.py`, `tools/make_water_box.py` (each writes its example files), `examples/argon_box.xyz`, `examples/classical_argon_npt.toml`, `examples/water_box.xyz`, `examples/uff_water_box_npt.toml`
- Test: `tests/test_examples_npt.py` (new)

- [ ] **Step 1: Write the failing test** (`tests/test_examples_npt.py`)

```python
"""The NPT examples stay runnable (a few steps, in a copy of the example folder)."""

import shutil
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "toml, xyz, log, steps",
    [
        ("classical_argon_npt.toml", "argon_box.xyz", "argon_npt.log", 20),
        ("uff_water_box_npt.toml", "water_box.xyz", "water_box_npt.log", 10),
    ],
)
def test_an_npt_example_runs(tmp_path, toml, xyz, log, steps):
    from gqteaMD.cli import run_config_command

    shutil.copy(EXAMPLES / xyz, tmp_path / xyz)
    text = (EXAMPLES / toml).read_text(encoding="utf-8")
    lines = [f"steps = {steps}" if line.startswith("steps =") else line for line in text.splitlines()]
    lines = [f"log_interval = 10" if line.startswith("log_interval =") else line for line in lines]
    lines = [f"barostat_interval = 5" if line.startswith("barostat_interval =") else line for line in lines]
    (tmp_path / toml).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_config_command(tmp_path / toml)
    rows = (tmp_path / log).read_text().splitlines()
    header = rows[0].split()
    assert "volume_A3" in header and header[-1] == "conserved_eV"
    volumes = {row.split()[header.index("volume_A3")] for row in rows[1:]}
    assert len(volumes) > 1
```

Run it: `PYTEST tests/test_examples_npt.py -q` → fails (`FileNotFoundError` for the example files).

- [ ] **Step 2: `tools/make_argon_box.py`**

```python
"""Write examples/argon_box.xyz: 256 argon atoms on an fcc lattice at about the density of liquid argon."""

from pathlib import Path

import numpy as np

LATTICE_ANGSTROM = 5.72  # 4 atoms per cubic cell: 1.41 g/cm^3
CELLS = 4  # 4 x 4 x 4 cells, 256 atoms, box 22.88 angstrom


def main() -> None:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    cells = [np.array([i, j, k]) for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)]
    positions = np.array([(cell + b) * LATTICE_ANGSTROM for cell in cells for b in basis])
    positions += np.random.default_rng(0).normal(0.0, 0.05, positions.shape)  # break the perfect lattice
    positions %= CELLS * LATTICE_ANGSTROM
    lines = [str(len(positions)), f"liquid argon start: fcc a = {LATTICE_ANGSTROM} angstrom, box {CELLS * LATTICE_ANGSTROM:.2f} angstrom"]
    lines += [f"Ar {x:12.6f} {y:12.6f} {z:12.6f}" for x, y, z in positions]
    target = Path(__file__).resolve().parents[1] / "examples" / "argon_box.xyz"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
```

`examples/classical_argon_npt.toml`:

```toml
# Liquid argon, 256 atoms, NPT at 87 K and 1 bar: C-rescale barostat, Bussi thermostat,
# Lennard-Jones with the tail correction. 20000 steps of 5 fs = 100 ps. Make the box with
# tools/make_argon_box.py.
[input]
xyz = "argon_box.xyz"

[cell]
a = 22.88
b = 22.88
c = 22.88

[dynamics]
timestep_fs = 5.0
steps = 20000
temperature_K = 87.0
seed = 1
thermostat = "bussi"
thermostat_tau_fs = 500.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 2.0e-4
barostat_interval = 10

[force_provider]
type = "classical"
cutoff_angstrom = 10.0
tail_correction = true

[force_provider.lennard_jones.Ar]
epsilon_ev = 0.0104
sigma_angstrom = 3.40

[output]
trajectory = "argon_npt_traj.xyz"
log = "argon_npt.log"
log_interval = 100

[restart]
interval = 1000
```

- [ ] **Step 3: `tools/make_water_box.py`** — writes `examples/water_box.xyz` and `examples/uff_water_box_npt.toml`:

```python
"""Write examples/water_box.xyz (216 clash-free, randomly oriented waters at 0.72 g/cm^3) and
examples/uff_water_box_npt.toml (UFF, DSF Coulomb, H-bond constraints, NPT at 300 K and 1 bar)."""

from pathlib import Path

import numpy as np

SPACING = 3.5  # angstrom between water centers: 0.72 g/cm^3, so the barostat has to compress
SIDE = 6  # 6 x 6 x 6 = 216 waters, box 21.0 angstrom
MIN_DISTANCE = 2.0  # angstrom between atoms of different waters
CHARGES = (-0.834, 0.417, 0.417)  # TIP3P

TOML = """# A UFF water box, 216 molecules, NPT at 300 K and 1 bar: C-rescale barostat, Bussi thermostat,
# damped shifted-force Coulomb, H-bond constraints (1 fs steps). It starts at 0.72 g/cm^3 and the
# barostat compresses it. UFF is not parameterized for liquid water: the density it reaches is
# UFF's, not water's. Made by tools/make_water_box.py.
[input]
xyz = "water_box.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 5000
temperature_K = 300.0
seed = 1
thermostat = "bussi"
thermostat_tau_fs = 100.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 4.5e-5
barostat_interval = 10

[constraints]
h_bonds = true

[force_provider]
type = "uff"
cutoff_angstrom = 8.0
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
charges = [
{charges}
]

[output]
trajectory = "water_box_npt_traj.xyz"
log = "water_box_npt.log"
log_interval = 50

[restart]
interval = 500
"""


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    water = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])
    box = SIDE * SPACING
    rng = np.random.default_rng(0)
    placed: list[np.ndarray] = []
    for a in range(SIDE):
        for b in range(SIDE):
            for c in range(SIDE):
                center = (np.array([a, b, c]) + 0.5) * SPACING
                for _attempt in range(5000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    molecule = center + (water - water.mean(axis=0)) @ q.T
                    if not placed:
                        break
                    others = np.concatenate(placed)
                    d = molecule[:, None, :] - others[None, :, :]
                    d -= box * np.rint(d / box)
                    if np.min(np.linalg.norm(d, axis=2)) > MIN_DISTANCE:
                        break
                else:
                    raise RuntimeError("no clash-free orientation found")
                placed.append(molecule)
    positions = np.concatenate(placed) % box
    symbols = ["O", "H", "H"] * len(placed)
    lines = [str(len(positions)), f"{len(placed)} waters, box {box:.2f} angstrom, 0.72 g/cm^3"]
    lines += [f"{s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, (x, y, z) in zip(symbols, positions)]
    (root / "examples" / "water_box.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = ["  " + ", ".join(f"{q}" for q in CHARGES) + "," for _ in placed]
    (root / "examples" / "uff_water_box_npt.toml").write_text(
        TOML.format(box=f"{box:.2f}", charges="\n".join(rows)), encoding="utf-8"
    )
    print("wrote examples/water_box.xyz and examples/uff_water_box_npt.toml")


if __name__ == "__main__":
    main()
```

(Check: TOML allows a trailing comma in arrays; `tomllib` accepts it.)

- [ ] **Step 4: Generate and test** — in WSL: `python tools/make_argon_box.py && python tools/make_water_box.py`, then `PYTEST tests/test_examples_npt.py -q --durations=2` → 2 passed (if UFF topology detection makes the water test slow, report its time; it must stay under 60 s). `PYTEST -q` → 348 passed.

- [ ] **Step 5: Measured runs** (for the docs; not committed) — in a scratch copy of `examples/` (`$SCRATCH` = `/mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad`):
  - Argon: run `examples/classical_argon_npt.toml` as is (20000 steps, 100 ps). Report the mean and standard deviation of `density_g_cm3` and `pressure_bar` over the second half, the mean temperature, and the wall time. (Experiment: liquid argon at 87 K, 1 bar: 1.395 g/cm^3.)
  - Water: run `examples/uff_water_box_npt.toml` with `steps = 10000` (10 ps) — start it in the background if it takes longer than your tool timeout. Report the density over the last 5 ps, its trend, and the wall time.
  Write the numbers into the report; Task 7 puts them in the docs.

- [ ] **Step 6: Commit**

```bash
git add tools/make_argon_box.py tools/make_water_box.py examples/argon_box.xyz examples/classical_argon_npt.toml examples/water_box.xyz examples/uff_water_box_npt.toml tests/test_examples_npt.py
git commit -m "NPT examples: liquid argon (classical) and a UFF water box, with their generators

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Docs and companion GUI

**Files:**
- Modify: `USER_MANUAL.md` (+ regenerate `docs/manual.html`, `docs/USER_MANUAL.md`), `README.md`, `docs/index.html`, `docs/student-guide.html`, `CHANGELOG.md`, `CLAUDE.md`
- Modify: `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (branch `gqteamd-barostat`)
- Commit: also `design/2026-12-01-npt-stage-c2-barostat-plan.md`

Use the Task 6 measurements (from the controller): argon density D_AR ± S_AR g/cm^3 at 87 K / 1 bar (experiment 1.395), water box density D_W g/cm^3.

- [ ] **Step 1: Manual** — after the "Thermostat (NVT Temperature Control)" section add a section `### Barostat (NPT Pressure Control)` covering, in prose and a TOML example:
  - what it does: isotropic stochastic cell rescaling (Bernetti and Bussi, J. Chem. Phys. 153, 114107, 2020) holds the pressure at `pressure_bar` by scaling the box and every molecule's center of mass every `barostat_interval` steps; molecules keep their shape, so bond constraints stay satisfied; it samples the NPT ensemble together with the thermostat;
  - the keys with defaults: `barostat` (`"none"`, `"c-rescale"`), `pressure_bar` (1.0), `barostat_tau_fs` (2000.0), `barostat_compressibility_per_bar` (4.5e-5; only the ratio to the coupling time matters, so for another liquid it only changes how fast the box responds), `barostat_interval` (10), `seed`;
  - requirements: a thermostat and `temperature_K`; the classical or UFF provider with `cutoff_angstrom` (the box must stay at least twice the cutoff; the run stops with a message naming the barostat if it shrinks below); recommended `tail_correction = true`; a starting box near the expected density (or a short NVT first);
  - outputs: the log always has `volume_A3`, `pressure_bar`, `density_g_cm3`, and `conserved_eV` = total + the thermostat's term + `P_0 V` + the barostat's heat; trajectory frames carry `Lattice="a 0 0 0 b 0 0 0 c"`; `GEOMETRY` carries `cell=a,b,c`; RESTART carries the box and the barostat state (resumed runs continue exactly);
  - measured: argon example (256 atoms, 87 K, 1 bar, 100 ps): D_AR ± S_AR g/cm^3 against 1.395 for liquid argon; UFF water box: D_W g/cm^3 — UFF's value, not water's (UFF is not parameterized for liquid water);
  - NPT is TOML-only (no command-line flags for XYZ runs).
  Also: in the dynamics paragraph that says "Barostats are a planned extension point and are not implemented yet." replace that sentence with "With a barostat the dynamics sample the isothermal-isobaric (NPT) ensemble; see [Barostat (NPT Pressure Control)](#barostat-npt-pressure-control)."; in "Current Limitations" delete `- Barostats.`; in the `[dynamics]` field list add the barostat keys (one bullet pointing to the new section); in "MD Log" note that a barostat adds the pressure columns and its terms in `conserved_eV`; in the GEOMETRY description mention the `cell=` key. Regenerate the site manual (`python tools/site/make_manual.py`, WSL).
- [ ] **Step 2: README, website, student guide, CHANGELOG**
  - README: where the thermostats are introduced, add one sentence and a TOML snippet: "With `barostat = \"c-rescale\"` (classical or UFF with a cutoff) the box follows `pressure_bar`: NPT."
  - `docs/index.html`: in the features list item about NVE/NVT add NPT with the C-rescale barostat; in the limitations paragraph remove "No barostat (NPT), ".
  - `docs/student-guide.html`: in the workflow paragraph ("A common plan: equilibrate with the thermostat, then ...") add that liquids are usually brought to their density with NPT (`barostat = "c-rescale"`) before production.
  - CHANGELOG, `## Unreleased` → `### Added`, first item: "NPT: a stochastic cell-rescaling barostat, `[dynamics] barostat = \"c-rescale\"` with `pressure_bar`, `barostat_tau_fs`, `barostat_compressibility_per_bar` and `barostat_interval` (classical and UFF with a cutoff, with a thermostat). It scales the box and the molecular centers of mass, keeps constraints, books its energy in `conserved_eV`, and restarts exactly; trajectories carry `Lattice=` and GEOMETRY the cell. Examples: liquid argon (D_AR g/cm^3 at 87 K and 1 bar; experiment 1.395) and a UFF water box."
- [ ] **Step 3: CLAUDE.md** — Overview: "Temperature control is available via ..." add "; the C-rescale barostat gives NPT for classical and UFF runs". Architecture: add `` - `barostats/` — `base.py` (`Barostat` protocol: `apply(system, state, provider) -> (System, State)`, `conserved_energy_term(system)`, restart state), `c_rescale.py` (Bernetti-Bussi C-rescale: molecular COM scaling every `barostat_interval` steps, forces recomputed, heat booked). `` and in the engine bullet "an optional `Thermostat` is applied after the step" → "an optional `Thermostat`, then an optional `Barostat` (which replaces the `System`: new cell), are applied after the step". Gotchas: add "- A barostat changes `System.cell` during the run: code must take the cell from the current system, never cache it; image flags are recomputed after each barostat move so unwrapped coordinates stay continuous." Test count: 348.
- [ ] **Step 4: Companion GUI** (separate repo, Windows Git; CRLF file, keep its line endings)

```bash
cd /c/AJCamargo/gqteaWinToga/venv/src && git checkout main && git checkout -b gqteamd-barostat
```

  - Constant `BAROSTAT_CHOICES = ["none", "c-rescale"]` next to `THERMOSTAT_CHOICES`.
  - `generate_toml`, right after the thermostat lines in `[dynamics]`:

```python
        barostat = (payload.get("barostat", "none") or "none").strip().lower()
        if barostat not in self.BAROSTAT_CHOICES:
            raise ValueError(f"Unsupported barostat: {barostat}")
        if barostat != "none":
            if thermostat == "none":
                raise ValueError("A barostat needs a thermostat (NPT).")
            dynamics_lines.append(f"barostat = {self.toml_string(barostat)}")
            dynamics_lines.append(f"pressure_bar = {self.parse_float(payload.get('pressure_bar', '1.0'), 'Pressure')}")
            dynamics_lines.append(
                f"barostat_tau_fs = {self.parse_float(payload.get('barostat_tau_fs', '2000.0'), 'Barostat tau')}"
            )
            dynamics_lines.append(
                "barostat_compressibility_per_bar = "
                f"{self.parse_float(payload.get('barostat_compressibility', '4.5e-5'), 'Compressibility')}"
            )
            dynamics_lines.append(
                f"barostat_interval = {self.parse_positive_int(payload.get('barostat_interval', '10'), 'Barostat interval')}"
            )
```

    (use the thermostat variable name the method already has; read it there.)
  - UI: after the thermostat row and its label, a "Barostat" row like the thermostat row: a `toga.Selection` of `BAROSTAT_CHOICES` (`self.barostat_selection`, value "none") and `toga.TextInput`s `self.pressure_input` ("1.0", placeholder "bar"), `self.barostat_tau_input` ("2000.0", "tau fs"), `self.barostat_compressibility_input` ("4.5e-5", "1/bar"), `self.barostat_interval_input` ("10", "every N"); a label below: "c-rescale gives NPT (classical or uff with a cutoff, and a thermostat)."
  - Payload: `payload["barostat"]`, `payload["pressure_bar"]`, `payload["barostat_tau_fs"]`, `payload["barostat_compressibility"]`, `payload["barostat_interval"]` from those widgets; the reset method sets them back to the defaults.
  - `MANUAL_SUMMARY`: after the thermostat line add `"- [dynamics] barostat = \"c-rescale\" (needs a thermostat, classical or uff with a cutoff) holds pressure_bar: NPT; barostat_tau_fs, barostat_compressibility_per_bar, barostat_interval.\n"`.
  Check: `py_compile` (WSL) and a stubbed `generate_toml` run (stubs for `toga`, `toga.style`, `toga.style.pack`): a barostat with a thermostat writes the five lines; a barostat without a thermostat raises.
- [ ] **Step 5: Full suite, then commit both repos** — `PYTEST -q` → 348 passed.

```bash
cd /c/gqteaMD/venv/src && git add USER_MANUAL.md docs/manual.html docs/USER_MANUAL.md README.md docs/index.html docs/student-guide.html CHANGELOG.md CLAUDE.md design/2026-12-01-npt-stage-c2-barostat-plan.md
git commit -m "docs: NPT with the C-rescale barostat; Stage C2 plan

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
cd /c/AJCamargo/gqteaWinToga/venv/src && git add gqteaMDinputBuilder.py
git commit -m "gqteaMDinputBuilder: C-rescale barostat (NPT) options

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 6: Ask the owner before merging** `npt-stage-c2` (fast-forward) and `gqteamd-barostat` (`--no-ff`) into their `main`, and before pushing.
