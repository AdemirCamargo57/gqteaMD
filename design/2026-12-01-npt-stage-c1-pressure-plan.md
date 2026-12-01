# NPT Stage C1: Virial, Molecular Pressure, LJ Tail Correction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The classical and UFF providers return the virial; gqteaMD computes the instantaneous molecular pressure and can log volume, pressure and density (`[output] log_pressure = true`); an optional Lennard-Jones tail correction adds the energy and pressure beyond the cutoff. This is the first half of spec Stage C; the C-rescale barostat (C2) builds on it.

**Architecture:** `ForceResult` and `State` gain a 3x3 `virial` (eV), carried by the integrator. Pair terms already compute `sum d (x) f` (Stage A's `reduce_pairs`); bonded terms get theirs generically: a new `core/molecules.py` rebuilds every molecule as one piece across the box faces, and for terms that act within a molecule `W = sum_i x_i (x) F_i` with those unwrapped coordinates `x_i`. A new `core/pressure.py` computes `P = (2 K_com + tr W_mol) / (3 V)`, `W_mol = W - sum_i (x_i - R_mol(i)) (x) F_i`; the engine logs it.

**Tech Stack:** Python 3.12, NumPy, SciPy (`scipy.integrate.quad` in one test), pytest; WSL, conda env `gqteamd-dev`.

**Spec:** [design/2026-12-01-npt-barostat-design.md](2026-12-01-npt-barostat-design.md), section "Stage C" (Virial, Molecular pressure, LJ tail correction, Logging pressure) and its Testing list.

## Global Constraints

- Run everything in WSL. Test command (from Windows), used below as `PYTEST <args>`:
  `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && python -m pytest -p no:cacheprovider <args>'`
- Never run `python` on the Windows side (there is no project Python there; a bare `python -` opens an interactive interpreter that hangs).
- Internal units: angstrom, fs, amu, eV, eV/angstrom; the virial is in eV, pressure internally in eV/angstrom^3, logged in bar. All unit constants live in `gqteaMD/core/units.py`.
- `System` and `State` are frozen dataclasses; never mutate them.
- Virial convention (from Stage A): `W = sum over pairs d_ij (x) f_ij` with `d_ij = r_i - r_j` (minimum image) and `f_ij` the force on atom i; checked against `W_kk = -L_k dU/dL_k` with atoms scaled along axis k.
- Spec, verbatim: "Molecules: connected components of the bond graph (classical `bonds`, UFF topology bonds, bond constraints). An atom with no bonds is its own molecule. Molecule-local coordinates come from walking the graph with minimum-image steps; a molecule wider than half the shortest box side is refused." "`P = (2 K_com + tr W_mol) / (3 V)` with `K_com` the kinetic energy of the molecules' centers of mass and `W_mol = W - sum_i (r_i - R_mol(i)) (x) F_i`."
- Tail correction (spec): `E_tail = (8 pi / (3 V)) sum_ab N_a N_b eps_ab sigma_ab^3 [ (1/3)(sigma_ab/R_c)^9 - (sigma_ab/R_c)^3 ]`, `P_tail = (16 pi / (3 V^2)) sum_ab N_a N_b eps_ab sigma_ab^3 [ (2/3)(sigma_ab/R_c)^9 - (sigma_ab/R_c)^3 ]`; UFF `eps = D`, `sigma = x / 2^(1/6)`; enters the virial as `3 V P_tail` on the trace; `[force_provider] tail_correction = true` (classical and UFF, needs a cutoff; default false); refused with UFF `lj_cutoff_mode = "shift"`.
- Logging (spec): `[output] log_pressure = true` adds `volume_A3`, `pressure_bar`, `density_g_cm3` before `conserved_eV` (which stays last); refused for providers without a virial.
- Default behavior unchanged: existing inputs give the same results and log columns; all existing tests pass.
- `.gitattributes` forces LF. Work on branch `npt-stage-c1`; commit after each task; merging needs the owner's OK.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (an implementer whose harness requires its own model name may use that and say so).

## Spec deviations (decided while planning)

1. Bonded virial: the spec says UFF angles, torsions and inversions each add `sum_a x_a (x) F_a` with the term's atoms chained by minimum-image vectors. The plan computes the same quantity once for all bonded terms (`sum_i x_i (x) F_i^bonded`, molecule-unwrapped `x_i`), exact because every bonded term acts within one molecule (topology validation requires bonded atoms). The strain test still checks every term type.
2. The NVT pressure check against the Johnson-Kolafa-Gubbins equation of state (a 33-parameter fit that cannot be transcribed reliably) is replaced by an exact check: a dilute LJ gas against `Z = (N-1)/N + B2 rho`, with the second virial coefficient `B2` integrated in the test.
3. RESTART does not store the virial: when pressure is logged and the state has none (a resumed run), the engine recomputes the forces first (same positions, identical forces).
4. `log_pressure` is a TOML key only (no XYZ-run command-line flag).

## File Structure

- Modify `gqteaMD/core/units.py` (two constants), `gqteaMD/forces/base.py` (`ForceResult.virial`), `gqteaMD/core/state.py` (`State.virial`), `gqteaMD/integrators/velocity_verlet.py`, `gqteaMD/simulation/engine.py`.
- Create `gqteaMD/core/molecules.py` (`Molecules`), `gqteaMD/core/pressure.py` (`PressureCalculator`, `density_g_cm3`).
- Modify `gqteaMD/forces/classical.py`, `gqteaMD/forces/uff.py`, `gqteaMD/forces/pair_kernels.py` (`lj_tail_correction`), `gqteaMD/cli.py`.
- Tests: `tests/test_velocity_verlet.py`, `tests/test_simulation_output.py`, new `tests/test_molecules.py`, new `tests/virial_checks.py` (helper module, not collected), `tests/test_classical_force_provider.py`, `tests/test_uff.py`, `tests/test_pair_kernels.py`, new `tests/test_pressure.py`.
- Docs (Task 7): `USER_MANUAL.md` (+ regenerated site files), `CHANGELOG.md`, `CLAUDE.md`; companion GUI.

---

### Task 0: Branch (controller)

- [ ] `cd /c/gqteaMD/venv/src && git checkout main && git checkout -b npt-stage-c1`

---

### Task 1: The virial travels with the forces

**Files:**
- Modify: `gqteaMD/core/units.py`, `gqteaMD/forces/base.py`, `gqteaMD/core/state.py`, `gqteaMD/integrators/velocity_verlet.py`, `gqteaMD/simulation/engine.py` (`initialize_forces`)
- Test: `tests/test_velocity_verlet.py`, `tests/test_simulation_output.py` (append)

**Interfaces:**
- Produces: `EV_PER_ANGSTROM3_TO_BAR`, `AMU_PER_ANGSTROM3_TO_G_PER_CM3`; `ForceResult(energy, forces, metadata={}, virial=None)`; `State(..., virial=None)` (a `(3, 3)` float array or `None`); the integrator and `Simulation.initialize_forces` copy `result.virial` into the state.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_velocity_verlet.py`:

```python
class _VirialProvider:
    """Zero forces, and a fixed virial, to see it travel."""

    def compute(self, system, state):
        from gqteaMD.forces.base import ForceResult

        return ForceResult(energy=0.0, forces=np.zeros_like(state.positions), virial=np.diag([1.0, 2.0, 3.0]))


def test_the_integrator_carries_the_providers_virial():
    from gqteaMD.core.cell import Cell
    from gqteaMD.core.state import State, System

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    state = State(np.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    updated = VelocityVerletIntegrator(0.5).step(system, state, _VirialProvider())
    np.testing.assert_array_equal(updated.virial, np.diag([1.0, 2.0, 3.0]))


def test_state_virial_is_optional_and_checked():
    from gqteaMD.core.state import State

    plain = State(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    assert plain.virial is None
    with pytest.raises(ValueError, match=r"Virial must have shape \(3, 3\)"):
        State(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), virial=np.zeros(3))
```

(If `tests/test_velocity_verlet.py` does not import `pytest` or `VelocityVerletIntegrator` at the top, add `import pytest` / `from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator`.)

Append to `tests/test_simulation_output.py`:

```python
def test_initial_forces_carry_the_virial():
    from gqteaMD.core.cell import Cell
    from gqteaMD.core.state import State, System
    from gqteaMD.forces.base import ForceResult
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.simulation.engine import Simulation

    class Provider:
        def compute(self, system, state):
            return ForceResult(energy=0.0, forces=np.zeros_like(state.positions), virial=np.eye(3))

    system = System(["Ar"], np.array([39.948]), Cell(20.0, 20.0, 20.0))
    state = State(np.array([[1.0, 1.0, 1.0]]), np.zeros((1, 3)), np.zeros((1, 3)))
    simulation = Simulation(system, state, VelocityVerletIntegrator(0.5), Provider())
    simulation.initialize_forces()
    np.testing.assert_array_equal(simulation.state.virial, np.eye(3))
```

(Add `import numpy as np` at the top of the file if missing.)

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_velocity_verlet.py tests/test_simulation_output.py -q`
Expected: the three new tests fail (`TypeError: ... unexpected keyword argument 'virial'`).

- [ ] **Step 3: Implement**

`gqteaMD/core/units.py`, append:

```python
# Pressure: 1 eV/angstrom^3 = 160.2176634 GPa = 1.602176634e6 bar
EV_PER_ANGSTROM3_TO_BAR = 1.602176634e6

# Density: 1 amu/angstrom^3 = 1.66053906660 g/cm^3
AMU_PER_ANGSTROM3_TO_G_PER_CM3 = 1.66053906660
```

`gqteaMD/forces/base.py`, `ForceResult`: add after `metadata`:

```python
    virial: np.ndarray | None = None  # 3x3, eV: sum d (x) f; None when the provider does not compute it
```

`gqteaMD/core/state.py`, `State`: add the field after `image_flags`:

```python
    virial: np.ndarray | None = None
```

and in `__post_init__`, before the final `object.__setattr__` calls:

```python
        virial = self.virial
        if virial is not None:
            virial = np.asarray(virial, dtype=float)
            if virial.shape != (3, 3):
                raise ValueError("Virial must have shape (3, 3)")
        object.__setattr__(self, "virial", virial)
```

`gqteaMD/integrators/velocity_verlet.py`, in `step`, the `updated_state = trial_state.with_updates(...)` call gains `virial=result.virial,`.

`gqteaMD/simulation/engine.py`, `initialize_forces`: the `with_updates(...)` call gains `virial=result.virial,`.

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_velocity_verlet.py tests/test_simulation_output.py -q` → pass; then `PYTEST -q` → 293 passed (290 + 3).

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/core/units.py gqteaMD/forces/base.py gqteaMD/core/state.py gqteaMD/integrators/velocity_verlet.py gqteaMD/simulation/engine.py tests/test_velocity_verlet.py tests/test_simulation_output.py
git commit -m "The virial travels with the forces: ForceResult.virial, State.virial

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Molecules, unwrapped across the box faces

**Files:**
- Create: `gqteaMD/core/molecules.py`
- Test: `tests/test_molecules.py`

**Interfaces:**
- Produces: `Molecules(natoms: int, bonds: Iterable[tuple[int, int]])` with attributes `index` (`(natoms,)` molecule number of each atom, molecules numbered by their lowest atom), `count`, `bonds`; methods `local_positions(cell, positions, check=False) -> np.ndarray` (each molecule in one piece; with `check=True` refuses molecules the minimum-image convention cannot follow), `masses(masses) -> (count,)`, `centers(masses, local) -> (count, 3)`, `center_velocities(masses, velocities) -> (count, 3)`.

- [ ] **Step 1: Write the failing tests** (`tests/test_molecules.py`)

```python
"""Molecules from bonds, rebuilt in one piece across periodic box faces."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.molecules import Molecules


def test_molecules_are_the_connected_pieces_of_the_bonds():
    molecules = Molecules(6, [(0, 1), (2, 1), (5, 4)])
    assert molecules.count == 3
    assert molecules.index.tolist() == [0, 0, 0, 1, 2, 2]


def test_a_molecule_across_a_box_face_comes_out_in_one_piece():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[9.6, 5.0, 5.0], [0.4, 5.0, 5.0], [1.2, 5.0, 5.0], [4.0, 4.0, 4.0]])
    molecules = Molecules(4, [(0, 1), (1, 2)])
    local = molecules.local_positions(cell, positions, check=True)
    np.testing.assert_allclose(local[:3, 0], [9.6, 10.4, 11.2])
    np.testing.assert_allclose(local[3], positions[3])
    masses = np.array([1.0, 1.0, 2.0, 5.0])
    centers = molecules.centers(masses, local)
    np.testing.assert_allclose(centers[0], [(9.6 + 10.4 + 2 * 11.2) / 4, 5.0, 5.0])
    np.testing.assert_allclose(molecules.masses(masses), [4.0, 5.0])


def test_center_velocities_are_mass_weighted():
    molecules = Molecules(3, [(0, 1)])
    masses = np.array([1.0, 3.0, 2.0])
    velocities = np.array([[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(molecules.center_velocities(masses, velocities), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_a_molecule_half_as_wide_as_the_box_is_refused_only_when_checked():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[float(k), 5.0, 5.0] for k in range(6)])  # spans 5.0 = half of 10
    molecules = Molecules(6, [(k, k + 1) for k in range(5)])
    molecules.local_positions(cell, positions)  # no check: fine
    with pytest.raises(ValueError, match="at least half the cell length"):
        molecules.local_positions(cell, positions, check=True)


def test_a_ring_through_the_box_is_refused():
    cell = Cell(3.0, 10.0, 10.0)
    positions = np.array([[0.0, 5.0, 5.0], [1.0, 5.0, 5.0], [2.0, 5.0, 5.0]])
    molecules = Molecules(3, [(0, 1), (1, 2), (2, 0)])  # 2-0 closes through the face: an endless chain
    with pytest.raises(ValueError, match="bonded to its own periodic image"):
        molecules.local_positions(cell, positions, check=True)


def test_bonds_are_checked():
    with pytest.raises(ValueError, match="Invalid bond 0-3"):
        Molecules(3, [(0, 3)])
    with pytest.raises(ValueError, match="Invalid bond 1-1"):
        Molecules(3, [(1, 1)])
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_molecules.py -q` → collection error `No module named 'gqteaMD.core.molecules'`.

- [ ] **Step 3: Implement** (`gqteaMD/core/molecules.py`)

```python
"""Molecules: the connected pieces of a bond graph, rebuilt in one piece across periodic box faces."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np

from gqteaMD.core.cell import Cell


class Molecules:
    """Atoms grouped into molecules by bonds; an atom without bonds is its own molecule.

    Molecules are numbered in the order of their lowest atom index. ``local_positions`` places each
    molecule in one piece: from its lowest-index atom it follows the bonds breadth-first, putting
    each atom at the minimum-image vector from the atom it was reached from.
    """

    def __init__(self, natoms: int, bonds: Iterable[tuple[int, int]]):
        """Find the molecules and the breadth-first order that rebuilds them."""
        self.natoms = int(natoms)
        neighbors: list[list[int]] = [[] for _ in range(self.natoms)]
        self.bonds: list[tuple[int, int]] = []
        for atom_a, atom_b in bonds:
            atom_a, atom_b = int(atom_a), int(atom_b)
            if atom_a == atom_b or not (0 <= atom_a < self.natoms and 0 <= atom_b < self.natoms):
                raise ValueError(f"Invalid bond {atom_a}-{atom_b} for {self.natoms} atoms")
            neighbors[atom_a].append(atom_b)
            neighbors[atom_b].append(atom_a)
            self.bonds.append((min(atom_a, atom_b), max(atom_a, atom_b)))

        index = np.full(self.natoms, -1, dtype=np.intp)
        parent = np.full(self.natoms, -1, dtype=np.intp)
        depth = np.zeros(self.natoms, dtype=np.intp)
        count = 0
        for root in range(self.natoms):
            if index[root] >= 0:
                continue
            index[root] = count
            queue = deque([root])
            while queue:
                atom = queue.popleft()
                for other in neighbors[atom]:
                    if index[other] < 0:
                        index[other] = count
                        parent[other] = atom
                        depth[other] = depth[atom] + 1
                        queue.append(other)
            count += 1
        self.index = index
        self.count = count
        # (children, parents) per breadth-first level: each level is placed from the one before
        self._levels = [
            (np.nonzero(depth == level)[0], parent[depth == level]) for level in range(1, int(depth.max(initial=0)) + 1)
        ]

    def local_positions(self, cell: Cell, positions: np.ndarray, check: bool = False) -> np.ndarray:
        """Positions with every molecule in one piece (its first atom stays where it is).

        With ``check``, refuse a molecule bonded to its own periodic image or at least half a
        cell length wide along a periodic axis: the minimum-image convention cannot follow it,
        so intramolecular pair vectors would not match the unwrapped coordinates.
        """
        positions = np.asarray(positions, dtype=float)
        local = positions.copy()
        for children, parents in self._levels:
            local[children] = local[parents] + cell.minimum_image_displacement(positions[children] - positions[parents])
        if check:
            self._check(cell, positions, local)
        return local

    def _check(self, cell: Cell, positions: np.ndarray, local: np.ndarray) -> None:
        if self.bonds:
            atom_a, atom_b = np.array(self.bonds).T
            mismatch = (local[atom_a] - local[atom_b]) - cell.minimum_image_displacement(positions[atom_a] - positions[atom_b])
            if np.any(np.abs(mismatch) > 1.0e-6):
                raise ValueError(
                    "A molecule is bonded to its own periodic image (a chain or ring through the box): "
                    "its pressure is undefined"
                )
        lengths = cell.lengths
        for axis in range(3):
            if not cell.periodic[axis]:
                continue
            low = np.full(self.count, np.inf)
            high = np.full(self.count, -np.inf)
            np.minimum.at(low, self.index, local[:, axis])
            np.maximum.at(high, self.index, local[:, axis])
            width = high - low
            worst = int(np.argmax(width))
            if width[worst] >= 0.5 * lengths[axis]:
                raise ValueError(
                    f"Molecule {worst} spans {width[worst]:.2f} angstrom along {'xyz'[axis]}, at least half the "
                    f"cell length {lengths[axis]:g} angstrom: the minimum-image convention cannot follow it. "
                    "Use a larger cell."
                )

    def masses(self, masses: np.ndarray) -> np.ndarray:
        """Total mass of each molecule."""
        return np.bincount(self.index, weights=np.asarray(masses, dtype=float), minlength=self.count)

    def centers(self, masses: np.ndarray, local: np.ndarray) -> np.ndarray:
        """Centers of mass, from positions with every molecule in one piece."""
        return self._mass_weighted_mean(masses, local)

    def center_velocities(self, masses: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """Center-of-mass velocity of each molecule."""
        return self._mass_weighted_mean(masses, velocities)

    def _mass_weighted_mean(self, masses: np.ndarray, values: np.ndarray) -> np.ndarray:
        masses = np.asarray(masses, dtype=float)
        sums = np.stack(
            [np.bincount(self.index, weights=masses * values[:, k], minlength=self.count) for k in range(3)], axis=1
        )
        return sums / self.masses(masses)[:, None]
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_molecules.py -q` → 6 passed; `PYTEST -q` → 299 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/core/molecules.py tests/test_molecules.py
git commit -m "Molecules: bond-graph pieces rebuilt across periodic box faces

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Classical virial

**Files:**
- Modify: `gqteaMD/forces/classical.py`
- Create: `tests/virial_checks.py` (helper, not a test module)
- Test: `tests/test_classical_force_provider.py` (append)

**Interfaces:**
- Consumes: `reduce_pairs` already returns the pair virial (Stage A).
- Produces: classical `ForceResult.virial` (bonds + LJ); `ClassicalForceProvider.molecule_bonds() -> list[tuple[int, int]]`; `_compute_bonds(system, state, forces, virial=None)` and `_compute_lennard_jones(system, state, forces, virial=None)` (optional accumulators; return types unchanged); test helper `strain_virial_diagonal(provider, system, state, h=1e-6) -> np.ndarray` (3,).

- [ ] **Step 1: Write the helper and the failing tests**

`tests/virial_checks.py`:

```python
"""The virial from the energy: W_kk = -L_k dU/dL_k with the atoms scaled along axis k."""

from dataclasses import replace

import numpy as np

from gqteaMD.core.cell import Cell


def strain_virial_diagonal(provider, system, state, h=1.0e-6):
    """-dU/d(ln L_k) by central differences, for k = x, y, z (the provider's energy must be smooth there)."""
    diagonal = np.zeros(3)
    for axis in range(3):
        energies = []
        for sign in (1.0, -1.0):
            factor = np.ones(3)
            factor[axis] += sign * h
            cell = Cell(*(system.cell.lengths * factor), periodic=system.cell.periodic)
            strained = state.with_updates(positions=state.positions * factor)
            energies.append(provider.compute(replace(system, cell=cell), strained).energy)
        diagonal[axis] = -(energies[0] - energies[1]) / (2.0 * h)
    return diagonal
```

Append to `tests/test_classical_force_provider.py`:

```python
@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_classical_virial_matches_the_box_strain_derivative(use_neighbor_list):
    """Bonds and Lennard-Jones, molecules and pairs across the box faces."""
    from virial_checks import strain_virial_diagonal

    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    provider = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=use_neighbor_list)
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def test_classical_molecule_bonds_are_its_bonds():
    from gqteaMD.forces.classical import ClassicalForceProvider

    _system, _state, types, lj, bonds = _mixed_box()
    assert ClassicalForceProvider(types, bonds, lj).molecule_bonds() == [(b.atom_i, b.atom_j) for b in bonds]
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_classical_force_provider.py -q -k "virial or molecule_bonds"`
Expected: `AttributeError: 'NoneType' object has no attribute ...` / `object has no attribute 'molecule_bonds'`.

- [ ] **Step 3: Implement in `gqteaMD/forces/classical.py`**

- `compute`: create `virial = np.zeros((3, 3))`, pass it: `self._compute_bonds(system, state, forces, virial)`, `self._compute_lennard_jones(system, state, forces, virial)`, and return `ForceResult(..., virial=virial)`.
- `_compute_bonds(self, system, state, forces, virial: np.ndarray | None = None)`: right after `forces[bond.atom_j] -= force` add `if virial is not None: virial += np.outer(displacement, force)` (two lines).
- `_compute_lennard_jones(self, system, state, forces, virial: np.ndarray | None = None)`: rename `_virial` from `reduce_pairs` to `pair_virial` and add `if virial is not None: virial += pair_virial`.
- Add:

```python
    def molecule_bonds(self) -> list[tuple[int, int]]:
        """The bonded atom pairs, which define the molecules for the molecular pressure."""
        return [(bond.atom_i, bond.atom_j) for bond in self.bonds]
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_classical_force_provider.py -q` → pass; `PYTEST -q` → 302 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/classical.py tests/virial_checks.py tests/test_classical_force_provider.py
git commit -m "Classical provider returns the virial (bonds and Lennard-Jones)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: UFF virial

**Files:**
- Modify: `gqteaMD/forces/uff.py`
- Test: `tests/test_uff.py` (append)

**Interfaces:**
- Consumes: `Molecules` (Task 2); `reduce_pairs` virial.
- Produces: UFF `ForceResult.virial` = pair virial (LJ, Coulomb plain or DSF) + `local.T @ bonded_forces` (bonds, angles, torsions, inversions, with `local` from `Molecules(natoms, topology.bonds).local_positions(cell, positions)`, no check); `UFFForceProvider.molecule_bonds() -> list[tuple[int, int]]` (topology bonds; `ValueError("UFF topology is built on the first force call")` before it); `_compute_lennard_jones(system, state, forces, pairs=None, virial=None)` and `_compute_electrostatics(system, state, forces, pairs=None, virial=None)`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_uff.py`)

```python
def _ethanol_ethene_box():
    """Four ethanol and four ethene molecules 7 angstrom apart in a 14 angstrom box (molecules and
    pairs cross the box faces), with random fixed charges: bonds, angles, torsions, inversions,
    Lennard-Jones and Coulomb all present."""
    from pathlib import Path

    from gqteaMD.io.xyz import read_xyz

    examples = Path(__file__).resolve().parents[1] / "examples"
    ethanol_symbols, ethanol, _ = read_xyz(examples / "ethanol.xyz")
    ethene_symbols, ethene, _ = read_xyz(examples / "ethene.xyz")
    symbols, blocks = [], []
    jiggle = np.random.default_rng(9)  # off-planar ethene: a nonzero inversion energy
    for n, shift in enumerate(np.array([a, b, c]) * 7.0 - 1.0 for a in range(2) for b in range(2) for c in range(2)):
        molecule_symbols, molecule = (ethanol_symbols, ethanol) if n % 2 == 0 else (ethene_symbols, ethene)
        symbols += molecule_symbols
        blocks.append(molecule - molecule.mean(axis=0) + shift + jiggle.normal(0.0, 0.05, molecule.shape))
    positions = np.concatenate(blocks)
    system = System(symbols, np.ones(len(positions)), Cell(14.0, 14.0, 14.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    charges = np.random.default_rng(8).uniform(-0.3, 0.3, len(positions)).tolist()
    return system, state, charges


@pytest.mark.parametrize("coulomb", ["plain", "dsf"])
def test_uff_virial_matches_the_box_strain_derivative(coulomb):
    from virial_checks import strain_virial_diagonal

    system, state, charges = _ethanol_ethene_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, coulomb=coulomb)
    result = provider.compute(system, state)
    for term in ("bond", "angle", "torsion", "inversion", "lennard_jones", "electrostatic"):
        assert result.metadata[f"{term}_energy"] != 0.0  # every term type is in the check
    np.testing.assert_allclose(
        np.diag(result.virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(result.virial, result.virial.T, atol=1e-9)


def test_uff_molecule_bonds_are_its_topology_bonds():
    system, state, charges = _ethanol_ethene_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    with pytest.raises(ValueError, match="built on the first force call"):
        provider.molecule_bonds()
    provider.compute(system, state)
    assert provider.molecule_bonds() == list(provider.topology.bonds)
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_uff.py -q -k "strain_derivative or molecule_bonds"` → fail (`virial` is None / no `molecule_bonds`).

- [ ] **Step 3: Implement in `gqteaMD/forces/uff.py`**

- Import: `from gqteaMD.core.molecules import Molecules`.
- `__init__`: `self._molecules: Molecules | None = None` next to `self._pair_tables`.
- `compute`: right after the topology is built (inside the `if self._topology is None:` block, after the `build_uff_topology(...)` call), add `self._molecules = Molecules(system.natoms, self._topology.bonds)`. Then replace the force accumulation block (from `forces = np.zeros_like(state.positions)` through the line computing `energy = ...`) with:

```python
        bonded = np.zeros_like(state.positions)
        bond_energy = self._compute_bonds(system, state, bonded)
        angle_energy = self._compute_angles(system, state, bonded)
        torsion_energy = self._compute_torsions(system, state, bonded)
        inversion_energy = self._compute_inversions(system, state, bonded)
        nonbonded = np.zeros_like(state.positions)
        virial = np.zeros((3, 3))
        pairs = self._nonbonded_pairs(system, state)
        lj_energy = self._compute_lennard_jones(system, state, nonbonded, pairs, virial)
        electrostatic_energy = self._compute_electrostatics(system, state, nonbonded, pairs, virial)
        # every bonded term acts within one molecule: its virial is sum x_i (x) F_i with the
        # molecule in one piece (exact, whatever the origin of each molecule)
        assert self._molecules is not None
        virial += self._molecules.local_positions(system.cell, state.positions).T @ bonded
        forces = bonded + nonbonded
        energy = bond_energy + angle_energy + torsion_energy + inversion_energy + lj_energy + electrostatic_energy
```

  and pass `virial=virial` to the returned `ForceResult(...)`.
- `_compute_lennard_jones(self, system, state, forces, pairs=None, virial=None)` and `_compute_electrostatics(self, system, state, forces, pairs=None, virial=None)`: rename `_virial` from `reduce_pairs` to `pair_virial` and add `if virial is not None: virial += pair_virial` after `forces += pair_forces`.
- Add:

```python
    def molecule_bonds(self) -> list[tuple[int, int]]:
        """The topology bonds, which define the molecules for the molecular pressure."""
        if self._topology is None:
            raise ValueError("UFF topology is built on the first force call")
        return list(self._topology.bonds)
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_uff.py tests/test_cli.py -q` → pass (Stage A/B reference tests included); `PYTEST -q` → 305 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/uff.py tests/test_uff.py
git commit -m "UFF returns the virial: pair terms plus bonded terms from unwrapped molecules

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Lennard-Jones tail correction

**Files:**
- Modify: `gqteaMD/forces/pair_kernels.py` (add `lj_tail_correction`), `gqteaMD/forces/classical.py`, `gqteaMD/forces/uff.py`, `gqteaMD/cli.py` (both builders)
- Test: `tests/test_pair_kernels.py`, `tests/test_classical_force_provider.py`, `tests/test_uff.py` (append)

**Interfaces:**
- Produces: `lj_tail_correction(counts, epsilon, sigma, cutoff, volume) -> tuple[float, float]` (energy in eV, pressure in eV/angstrom^3; `counts` `(T,)`, `epsilon`/`sigma` `(T, T)` over ordered type pairs); classical and UFF `tail_correction: bool = False` (TOML `tail_correction`), metadata `tail_energy`; energy += E_tail, virial += P_tail * V * identity.

Validation messages (exact): `Classical tail_correction requires cutoff_angstrom`; `UFF tail_correction requires cutoff_angstrom`; `UFF tail_correction cannot be combined with lj_cutoff_mode = "shift"`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pair_kernels.py`:

```python
def test_tail_correction_matches_the_single_type_formulas():
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    n, eps, sigma, cutoff, volume = 256, 0.0104, 3.40, 10.0, 12000.0
    energy, pressure = lj_tail_correction(np.array([n]), np.array([[eps]]), np.array([[sigma]]), cutoff, volume)
    rho, x3 = n / volume, (sigma / cutoff) ** 3
    assert energy == pytest.approx(8.0 / 3.0 * np.pi * n * rho * eps * sigma**3 * (x3**3 / 3.0 - x3), rel=1e-12)
    assert pressure == pytest.approx(16.0 / 3.0 * np.pi * rho**2 * eps * sigma**3 * (2.0 / 3.0 * x3**3 - x3), rel=1e-12)


def test_tail_correction_of_two_identical_types_is_that_of_one():
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    one = lj_tail_correction(np.array([100]), np.array([[0.01]]), np.array([[3.4]]), 9.0, 8000.0)
    two = lj_tail_correction(np.array([60, 40]), np.full((2, 2), 0.01), np.full((2, 2), 3.4), 9.0, 8000.0)
    assert two == pytest.approx(one, rel=1e-12)
```

Append to `tests/test_classical_force_provider.py`:

```python
def test_classical_tail_correction_adds_its_energy_and_pressure():
    from gqteaMD.forces.classical import ClassicalForceProvider
    from gqteaMD.forces.pair_kernels import lj_tail_correction

    system, state, types, lj, bonds = _mixed_box()
    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5).compute(system, state)
    tailed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, tail_correction=True).compute(system, state)
    counts = np.array([types.count("Ar"), types.count("Kr")])
    eps = np.sqrt(np.outer([0.0104, 0.0141], [0.0104, 0.0141]))
    sigma = 0.5 * np.add.outer([3.40, 3.65], [3.40, 3.65])
    volume = system.cell.volume
    energy, pressure = lj_tail_correction(counts, eps, sigma, 8.5, volume)
    assert tailed.energy - plain.energy == pytest.approx(energy, rel=1e-12)
    assert tailed.metadata["tail_energy"] == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(tailed.virial - plain.virial, pressure * volume * np.eye(3), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="Classical tail_correction requires cutoff_angstrom"):
        ClassicalForceProvider(types, bonds, lj, tail_correction=True)
```

Append to `tests/test_uff.py`:

```python
def test_uff_tail_correction_adds_its_energy_and_pressure():
    from gqteaMD.forces.pair_kernels import lj_tail_correction
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    system, state, charges = _ethanol_box()
    plain = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    tailed = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, tail_correction=True)
    a, b = plain.compute(system, state), tailed.compute(system, state)
    atom_types = tailed.topology.atom_types
    kinds = sorted(set(atom_types))
    counts = np.array([atom_types.count(t) for t in kinds])
    x = np.array([_params(t).x1 for t in kinds])
    depth = np.array([_params(t).d1_kcal_per_mol for t in kinds]) * KCAL_PER_MOL_TO_EV
    sigma = np.sqrt(np.outer(x, x)) / 2.0 ** (1.0 / 6.0)
    energy, pressure = lj_tail_correction(counts, np.sqrt(np.outer(depth, depth)), sigma, 6.5, system.cell.volume)
    assert b.energy - a.energy == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(b.virial - a.virial, pressure * system.cell.volume * np.eye(3), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="UFF tail_correction requires cutoff_angstrom"):
        UFFForceProvider(tail_correction=True)
    with pytest.raises(ValueError, match='UFF tail_correction cannot be combined with lj_cutoff_mode = "shift"'):
        UFFForceProvider(cutoff_angstrom=6.5, tail_correction=True, lj_cutoff_mode="shift")


def test_toml_tail_correction_keys():
    from gqteaMD.cli import _build_classical_force_provider, _build_uff_force_provider

    assert _build_uff_force_provider({"type": "uff", "cutoff_angstrom": 6.0, "tail_correction": True}).tail_correction
    assert not _build_uff_force_provider({"type": "uff"}).tail_correction
    classical = _build_classical_force_provider(
        {"force_provider": {"type": "classical", "cutoff_angstrom": 8.0, "tail_correction": True}}, ["Ar"]
    )
    assert classical.tail_correction
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_pair_kernels.py tests/test_classical_force_provider.py tests/test_uff.py -q -k "tail"` → fail (ImportError `lj_tail_correction`; unexpected keyword `tail_correction`).

- [ ] **Step 3: Implement**

`gqteaMD/forces/pair_kernels.py`, append:

```python
def lj_tail_correction(
    counts: np.ndarray, epsilon: np.ndarray, sigma: np.ndarray, cutoff: float, volume: float
) -> tuple[float, float]:
    """Energy (eV) and pressure (eV/angstrom^3) of 12-6 Lennard-Jones beyond the cutoff.

    For a homogeneous fluid (g(r) = 1 beyond the cutoff), summed over ordered type pairs:
    E = (8 pi / 3V) sum N_a N_b eps sigma^3 [(1/3)(sigma/R_c)^9 - (sigma/R_c)^3],
    P = (16 pi / 3V^2) sum N_a N_b eps sigma^3 [(2/3)(sigma/R_c)^9 - (sigma/R_c)^3].
    """
    counts = np.asarray(counts, dtype=float)
    epsilon = np.asarray(epsilon, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    ratio3 = (sigma / cutoff) ** 3
    ratio9 = ratio3**3
    weight = np.outer(counts, counts) * epsilon * sigma**3
    energy = 8.0 * np.pi / (3.0 * volume) * float(np.sum(weight * (ratio9 / 3.0 - ratio3)))
    pressure = 16.0 * np.pi / (3.0 * volume**2) * float(np.sum(weight * (2.0 / 3.0 * ratio9 - ratio3)))
    return energy, pressure
```

`gqteaMD/forces/classical.py`:
- Constructor parameter `tail_correction: bool = False` (after `neighbor_skin_angstrom`); `self.tail_correction = bool(tail_correction)`; validation `if self.tail_correction and self.cutoff_angstrom is None: raise ValueError("Classical tail_correction requires cutoff_angstrom")`.
- Precompute in the constructor:

```python
        lj_types = sorted({t for t in self.atom_types if t in self.lennard_jones})
        self._tail_counts = np.array([self.atom_types.count(t) for t in lj_types], dtype=float)
        type_epsilon = np.array([self.lennard_jones[t].epsilon_ev for t in lj_types])
        type_sigma = np.array([self.lennard_jones[t].sigma_angstrom for t in lj_types])
        self._tail_epsilon = np.sqrt(np.outer(type_epsilon, type_epsilon))
        self._tail_sigma = 0.5 * np.add.outer(type_sigma, type_sigma)
```

- `compute`, before building the `ForceResult`:

```python
        tail_energy = 0.0
        if self.tail_correction:
            volume = system.cell.volume
            tail_energy, tail_pressure = lj_tail_correction(
                self._tail_counts, self._tail_epsilon, self._tail_sigma, self.cutoff_angstrom, volume
            )
            virial += tail_pressure * volume * np.eye(3)
        energy = bond_energy + lj_energy + tail_energy
```

  and add `"tail_energy": tail_energy` to the metadata. Import `lj_tail_correction`.

`gqteaMD/forces/uff.py`:
- Constructor parameter `tail_correction: bool = False` (after `dsf_alpha_per_angstrom`); store it; validation at the end of the validation block:

```python
        if self.tail_correction and self.cutoff_angstrom is None:
            raise ValueError("UFF tail_correction requires cutoff_angstrom")
        if self.tail_correction and self.lj_cutoff_mode == "shift":
            raise ValueError('UFF tail_correction cannot be combined with lj_cutoff_mode = "shift"')
```

- `compute`, after the virial of the bonded terms and before `forces = bonded + nonbonded`:

```python
        tail_energy = 0.0
        if self.tail_correction:
            assert self.cutoff_angstrom is not None
            counts, epsilon, sigma = self._tail_tables()
            volume = system.cell.volume
            tail_energy, tail_pressure = lj_tail_correction(counts, epsilon, sigma, self.cutoff_angstrom, volume)
            virial += tail_pressure * volume * np.eye(3)
```

  add `+ tail_energy` to `energy`, and `"tail_correction": self.tail_correction, "tail_energy": tail_energy` to the metadata. Add the method:

```python
    def _tail_tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Atom-type counts and type-pair LJ parameters for the tail correction (eps = D, sigma = x / 2^(1/6))."""
        assert self._topology is not None
        kinds = sorted(set(self._topology.atom_types))
        counts = np.array([self._topology.atom_types.count(t) for t in kinds], dtype=float)
        x = np.array([_params(t).x1 for t in kinds])
        depth = np.array([_params(t).d1_kcal_per_mol for t in kinds]) * KCAL_PER_MOL_TO_EV
        return counts, np.sqrt(np.outer(depth, depth)), np.sqrt(np.outer(x, x)) / 2.0 ** (1.0 / 6.0)
```

  Import `lj_tail_correction`.

`gqteaMD/cli.py`: in both `_build_classical_force_provider` (return call) and `_build_uff_force_provider`, add `tail_correction=_config_bool(provider_config.get("tail_correction", False)),`.

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_pair_kernels.py tests/test_classical_force_provider.py tests/test_uff.py tests/test_cli.py -q` → pass; `PYTEST -q` → 310 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/pair_kernels.py gqteaMD/forces/classical.py gqteaMD/forces/uff.py gqteaMD/cli.py tests/test_pair_kernels.py tests/test_classical_force_provider.py tests/test_uff.py
git commit -m "Lennard-Jones tail correction (energy and pressure) for classical and UFF

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Molecular pressure and the pressure log

**Files:**
- Create: `gqteaMD/core/pressure.py`
- Modify: `gqteaMD/simulation/engine.py` (`Simulation`: `log_pressure`), `gqteaMD/cli.py` (`run_config_command`)
- Test: `tests/test_pressure.py` (new)

**Interfaces:**
- Consumes: `Molecules` (Task 2), `State.virial` (Task 1), `molecule_bonds()` (Tasks 3-4), units (Task 1).
- Produces: `PressureCalculator(system, bonds=())` with `pressure(system, state) -> float` (eV/angstrom^3) and `pressure_bar(system, state) -> float`; `density_g_cm3(system) -> float`; `Simulation(..., log_pressure: bool = False)`; TOML `[output] log_pressure`. Error (exact text): `[output] log_pressure needs a force provider that computes the virial (classical or uff)`.

- [ ] **Step 1: Write the failing tests** (`tests/test_pressure.py`)

```python
"""The molecular pressure from the virial, and the pressure log."""

from dataclasses import replace

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint
from gqteaMD.core.state import State, System
from gqteaMD.core.units import BOLTZMANN_EV_PER_K, EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType

ARGON = LennardJonesType(0.0104, 3.40)


def _argon_box(n_side=4, spacing=4.2, seed=1, temperature=120.0):
    rng = np.random.default_rng(seed)
    grid = np.array([[a, b, c] for a in range(n_side) for b in range(n_side) for c in range(n_side)], dtype=float)
    positions = (grid + 0.5) * spacing + rng.uniform(-0.2, 0.2, grid.shape)
    box = n_side * spacing
    system = System(["Ar"] * len(positions), np.full(len(positions), 39.948), Cell(box, box, box))
    velocities = initial_velocities(system, positions, temperature, seed=seed)
    return system, State(positions, velocities, np.zeros_like(positions))


def _with_forces(provider, system, state):
    result = provider.compute(system, state)
    return state.with_updates(forces=result.forces, energy=result.energy, virial=result.virial)


def _kinetic_twice(system, state):
    return float(np.sum(system.masses[:, None] * state.velocities**2) / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2)


def test_for_atoms_the_molecular_pressure_is_the_atomic_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    state = _with_forces(ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=8.0),
                         system, state)
    expected = (_kinetic_twice(system, state) + np.trace(state.virial)) / (3.0 * system.cell.volume)
    assert PressureCalculator(system).pressure(system, state) == pytest.approx(expected, rel=1e-12)


def test_an_ideal_gas_has_the_kinetic_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    system, state = _argon_box()
    ideal = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": LennardJonesType(0.0, 3.4)}, cutoff_angstrom=8.0)
    state = _with_forces(ideal, system, state)
    expected = _kinetic_twice(system, state) / (3.0 * system.cell.volume)
    assert PressureCalculator(system).pressure(system, state) == pytest.approx(expected, rel=1e-12)


def _diatomics(bond_k, constrained=False):
    """32 Ar2 'molecules' (bond 2.0 angstrom) in a box; LJ between molecules."""
    system, state = _argon_box()
    positions = state.positions.copy()
    for m in range(0, system.natoms, 2):
        positions[m + 1] = positions[m] + np.array([2.0, 0.0, 0.0])
    if constrained:
        constraints = tuple(BondConstraint(m, m + 1, 2.0) for m in range(0, system.natoms, 2))
        system = replace(system, constraints=constraints)
        provider = ClassicalForceProvider(["Ar"] * system.natoms, [], {"Ar": ARGON}, cutoff_angstrom=8.0)
    else:
        bonds = [HarmonicBond(m, m + 1, bond_k, 1.9) for m in range(0, system.natoms, 2)]
        provider = ClassicalForceProvider(["Ar"] * system.natoms, bonds, {"Ar": ARGON}, cutoff_angstrom=8.0)
    return system, _with_forces(provider, system, state.with_updates(positions=positions)), provider


def test_intramolecular_forces_do_not_change_the_molecular_pressure():
    from gqteaMD.core.pressure import PressureCalculator

    soft_system, soft_state, soft = _diatomics(bond_k=1.0)
    stiff_system, stiff_state, stiff = _diatomics(bond_k=50.0)
    assert np.trace(soft_state.virial) != pytest.approx(np.trace(stiff_state.virial))  # the atomic virial differs
    soft_p = PressureCalculator(soft_system, soft.molecule_bonds()).pressure(soft_system, soft_state)
    stiff_p = PressureCalculator(stiff_system, stiff.molecule_bonds()).pressure(stiff_system, stiff_state)
    assert soft_p == pytest.approx(stiff_p, rel=1e-8)


def test_constraints_make_molecules_too():
    """Constrained pairs, with the intramolecular LJ pair not excluded, give the same molecular
    pressure as bonded pairs whose LJ is excluded: intramolecular forces drop out either way."""
    from gqteaMD.core.pressure import PressureCalculator

    bonded_system, bonded_state, bonded = _diatomics(bond_k=1.0)
    constrained_system, constrained_state, constrained = _diatomics(bond_k=0.0, constrained=True)
    a = PressureCalculator(bonded_system, bonded.molecule_bonds()).pressure(bonded_system, bonded_state)
    b = PressureCalculator(constrained_system, constrained.molecule_bonds()).pressure(constrained_system, constrained_state)
    assert b == pytest.approx(a, rel=1e-7)  # large intramolecular terms cancel


def test_density():
    from gqteaMD.core.pressure import density_g_cm3

    system, _state = _argon_box()
    expected = system.natoms * 39.948 / system.cell.volume * 1.66053906660
    assert density_g_cm3(system) == pytest.approx(expected, rel=1e-12)


def _argon_toml(tmp_path, output="", provider_type="classical", thermostat=""):
    system, state = _argon_box(n_side=3, spacing=4.0)
    lines = [f"Ar {x:.6f} {y:.6f} {z:.6f}" for x, y, z in state.positions]
    (tmp_path / "argon.xyz").write_text(f"{system.natoms}\nargon\n" + "\n".join(lines) + "\n")
    provider = (
        '[force_provider]\ntype = "classical"\ncutoff_angstrom = 5.5\n'
        "[force_provider.lennard_jones.Ar]\nepsilon_ev = 0.0104\nsigma_angstrom = 3.40\n"
        if provider_type == "classical"
        else '[force_provider]\ntype = "harmonic"\n'
    )
    path = tmp_path / "argon.toml"
    path.write_text(
        f'[input]\nxyz = "argon.xyz"\n[cell]\na = 12.0\nb = 12.0\nc = 12.0\n'
        f"[dynamics]\ntimestep_fs = 2.0\nsteps = 5\ntemperature_K = 100.0\nseed = 3\n{thermostat}\n"
        f"{provider}\n[output]\n{output}\n",
        encoding="utf-8",
    )
    return path


def test_the_log_gains_volume_pressure_and_density(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_argon_toml(tmp_path, "log_pressure = true", thermostat='thermostat = "langevin"'))
    lines = (tmp_path / "argon_gqteaMD.log").read_text().splitlines()
    header = lines[0].split()
    assert header[-4:] == ["volume_A3", "pressure_bar", "density_g_cm3", "conserved_eV"]
    row = [float(v) for v in lines[-1].split()]
    assert row[header.index("volume_A3")] == pytest.approx(1728.0)
    assert row[header.index("density_g_cm3")] == pytest.approx(27 * 39.948 / 1728.0 * 1.66053906660, rel=1e-6)
    assert np.isfinite(row[header.index("pressure_bar")])


def test_without_log_pressure_the_log_is_unchanged(tmp_path):
    from gqteaMD.cli import run_config_command

    run_config_command(_argon_toml(tmp_path))
    assert (tmp_path / "argon_gqteaMD.log").read_text().splitlines()[0].split()[-1] == "CPU_s"


def test_log_pressure_needs_a_provider_with_a_virial(tmp_path):
    from gqteaMD.cli import run_config_command

    with pytest.raises(ValueError, match=r"log_pressure needs a force provider that computes the virial"):
        run_config_command(_argon_toml(tmp_path, "log_pressure = true", provider_type="harmonic"))


def _lj_gas_compressibility(steps=12000, equilibration=2000, sample_every=5):
    """A dilute Lennard-Jones gas (argon parameters, T* = 1.5, rho* = 0.05, 216 atoms, cutoff 3 sigma
    with the tail correction) under a Langevin thermostat: the measured compressibility factor
    Z = P V / (N kT), and the expected (N - 1)/N + B2 rho (the center of mass is at rest, so the
    kinetic pressure is (N - 1) kT / V; B3 rho^2 ~ 1e-3 is neglected)."""
    from scipy.integrate import quad

    from gqteaMD.core.pressure import PressureCalculator
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
    from gqteaMD.thermostats.langevin import LangevinThermostat

    eps, sigma, n = 0.0104, 3.40, 216
    kt = 1.5 * eps
    temperature = kt / BOLTZMANN_EV_PER_K
    rho = 0.05 / sigma**3
    box = (n / rho) ** (1.0 / 3.0)
    grid = np.array([[a, b, c] for a in range(6) for b in range(6) for c in range(6)], dtype=float)
    positions = (grid + 0.5) * box / 6.0
    system = System(["Ar"] * n, np.full(n, 39.948), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * n, [], {"Ar": LennardJonesType(eps, sigma)},
                                      cutoff_angstrom=3.0 * sigma, tail_correction=True)
    state = _with_forces(provider, system, State(positions, initial_velocities(system, positions, temperature, seed=2),
                                                 np.zeros_like(positions)))
    integrator = VelocityVerletIntegrator(5.0)
    thermostat = LangevinThermostat(temperature, tau_fs=200.0, timestep_fs=5.0, seed=5)
    calculator = PressureCalculator(system)
    samples = []
    for step in range(steps):
        state = thermostat.apply(system, integrator.step(system, state, provider))
        if step >= equilibration and step % sample_every == 0:
            samples.append(calculator.pressure(system, state))
    z = float(np.mean(samples)) * system.cell.volume / (n * kt)

    def mayer(r):
        u = 4.0 * eps * ((sigma / r) ** 12 - (sigma / r) ** 6)
        return (np.exp(-u / kt) - 1.0) * r * r

    b2 = -2.0 * np.pi * (quad(mayer, 1e-6, 3.0 * sigma, limit=200)[0] + quad(mayer, 3.0 * sigma, np.inf, limit=200)[0])
    return z, (n - 1) / n + b2 * rho


def test_a_dilute_lj_gas_follows_the_second_virial_coefficient():
    z, expected = _lj_gas_compressibility()
    assert z == pytest.approx(expected, abs=0.015)
    assert z < 0.975  # the attraction is seen: an ideal gas would give (N-1)/N = 0.995
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_pressure.py -q` → failures with `ModuleNotFoundError: No module named 'gqteaMD.core.pressure'` (and the log tests failing on the missing columns).

- [ ] **Step 3: Implement**

`gqteaMD/core/pressure.py`:

```python
"""The instantaneous molecular pressure from the virial, and the density."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from gqteaMD.core.molecules import Molecules
from gqteaMD.core.state import State, System
from gqteaMD.core.units import (
    AMU_PER_ANGSTROM3_TO_G_PER_CM3,
    EV_PER_ANGSTROM3_TO_BAR,
    EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2,
)


class PressureCalculator:
    """P = (2 K_com + tr W_mol) / (3 V), the molecular pressure.

    Molecules are the connected pieces of the provider's bonds and the bond constraints.
    W_mol = W - sum_i (x_i - R_mol(i)) (x) F_i, with x_i the positions with every molecule in one
    piece and R_mol its center of mass, leaves out every force within a molecule (bonded terms,
    pair terms within a molecule, and the constraint forces, which are not in F); K_com is the
    kinetic energy of the molecules' centers of mass. Its average is the pressure; for atoms
    (no bonds) it is the usual atomic pressure.
    """

    def __init__(self, system: System, bonds: Iterable[tuple[int, int]] = ()):
        """Find the molecules from the bonds plus the constraints of the system."""
        pairs = [tuple(bond) for bond in bonds] + [constraint.pair for constraint in system.constraints]
        self.molecules = Molecules(system.natoms, pairs)

    def pressure(self, system: System, state: State) -> float:
        """The instantaneous molecular pressure in eV/angstrom^3."""
        if state.virial is None:
            raise ValueError("The state has no virial: the force provider does not compute one")
        molecules = self.molecules
        local = molecules.local_positions(system.cell, state.positions, check=True)
        offsets = local - molecules.centers(system.masses, local)[molecules.index]
        molecular_virial = float(np.trace(state.virial)) - float(np.sum(offsets * state.forces))
        center_velocities = molecules.center_velocities(system.masses, state.velocities)
        twice_kinetic = float(
            np.sum(molecules.masses(system.masses)[:, None] * center_velocities**2)
            / EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2
        )
        return (twice_kinetic + molecular_virial) / (3.0 * system.cell.volume)

    def pressure_bar(self, system: System, state: State) -> float:
        """The instantaneous molecular pressure in bar."""
        return self.pressure(system, state) * EV_PER_ANGSTROM3_TO_BAR


def density_g_cm3(system: System) -> float:
    """Mass density of the box in g/cm^3."""
    return float(np.sum(system.masses)) / system.cell.volume * AMU_PER_ANGSTROM3_TO_G_PER_CM3
```

`gqteaMD/simulation/engine.py`:
- Imports: `from gqteaMD.core.pressure import PressureCalculator, density_g_cm3`.
- `__init__` gains `log_pressure: bool = False` (last parameter); store `self.log_pressure = bool(log_pressure)` and `self._pressure: PressureCalculator | None = None`.
- `run`: change `if self.state.energy is None:` to `if self.state.energy is None or (self.log_pressure and self.state.virial is None):` (a resumed run has no virial; recomputing the forces at the same positions gives the same forces).
- `_write_log_header_if_needed`: after the `CPU_s` part and before the `conserved_eV` part add:

```python
        if self.log_pressure:
            header += f" {'volume_A3':>16s} {'pressure_bar':>16s} {'density_g_cm3':>16s}"
```

- `_write_log`: before the `conserved_eV` part add:

```python
        if self.log_pressure:
            line += (
                f" {self.system.cell.volume:16.8f} {self._pressure_bar():16.8f}"
                f" {density_g_cm3(self.system):16.8f}"
            )
```

- Add the method:

```python
    def _pressure_bar(self) -> float:
        """The molecular pressure of the current state (molecules from the provider's bonds)."""
        if self._pressure is None:
            molecule_bonds = getattr(self.force_provider, "molecule_bonds", None)
            if molecule_bonds is None or self.state.virial is None:
                raise ValueError("[output] log_pressure needs a force provider that computes the virial (classical or uff)")
            self._pressure = PressureCalculator(self.system, molecule_bonds())
        return self._pressure.pressure_bar(self.system, self.state)
```

`gqteaMD/cli.py`, `run_config_command`: pass `log_pressure=_config_bool(output_config.get("log_pressure", False))` to `Simulation(...)` (keyword).

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_pressure.py -q --durations=3` → all pass; note the duration of the gas test (expected 10-30 s). If the gas test fails, do NOT loosen the tolerance: report z and expected (DONE_WITH_CONCERNS). Then `PYTEST -q` → 319 passed.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/core/pressure.py gqteaMD/simulation/engine.py gqteaMD/cli.py tests/test_pressure.py
git commit -m "Molecular pressure and [output] log_pressure (volume, pressure, density columns)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Docs and companion GUI

**Files:**
- Modify: `USER_MANUAL.md` (+ regenerate `docs/manual.html`, `docs/USER_MANUAL.md`), `CHANGELOG.md`, `CLAUDE.md`
- Modify: `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (branch `gqteamd-pressure`)
- Commit: also `design/2026-12-01-npt-stage-c1-pressure-plan.md`

- [ ] **Step 1: Measure** — `$SCRATCH` = `/mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad`; write `$SCRATCH/lj_gas.py`:

```python
import sys

sys.path.insert(0, "/mnt/c/gqteaMD/venv/src/tests")
from test_pressure import _lj_gas_compressibility  # noqa: E402

z, expected = _lj_gas_compressibility()
print(f"Z measured {z:.4f}, expected (N-1)/N + B2 rho = {expected:.4f}")
```

Run it in WSL (env active, repo root); note both numbers.

- [ ] **Step 2: Manual**
  - `[output]` section: add after the `force_trajectory` field:

```markdown
- `log_pressure`: when `true`, the log gains three columns before
  `conserved_eV`: `volume_A3` (the box volume), `pressure_bar` (the
  instantaneous molecular pressure) and `density_g_cm3`. It needs a force
  provider that computes the virial, `classical` or `uff`; xTB and Gaussian
  see isolated molecules and have no pressure. Default `false`.
```

  - "MD Log" columns list: add after `CPU_s`:

```markdown
- `volume_A3`, `pressure_bar`, `density_g_cm3` (only with `log_pressure`): the
  box volume in cubic angstrom, the instantaneous pressure in bar and the
  density in g/cm^3. The pressure is the molecular one,
  `P = (2 K_com + tr W_mol) / (3 V)`: molecules are the bonded pieces (and
  constrained pairs) of the system, `K_com` is the kinetic energy of their
  centers of mass and `W_mol` the virial of the forces between molecules.
  Its average equals the atomic pressure and it fluctuates less; for atoms
  (argon) it is the atomic pressure. The instantaneous value fluctuates by
  hundreds of bar in small boxes: average it over the run. A molecule at least
  half as wide as the box stops the run with an error. Checked on a dilute
  Lennard-Jones gas: compressibility factor Z_MEASURED, against Z_EXPECTED from
  the second virial coefficient.
```

  (replace Z_MEASURED and Z_EXPECTED with Step 1's numbers, 3 decimals.)
  - Classical section fields: after `neighbor_skin_angstrom` add:

```markdown
- `tail_correction`: when `true` (needs `cutoff_angstrom`), adds the standard
  Lennard-Jones tail corrections for the energy and the pressure beyond the
  cutoff, assuming a homogeneous fluid there. Recommended for liquids and for
  NPT; default `false`.
```

  - UFF section fields: after `dsf_alpha_per_angstrom` add the same bullet, with "(needs `cutoff_angstrom`; not with `lj_cutoff_mode = \"shift\"`)".
  - Regenerate: `python tools/site/make_manual.py` (WSL).

- [ ] **Step 3: CHANGELOG** — under `## Unreleased` → `### Added`, add first:

```markdown
- Pressure: `[output] log_pressure = true` adds `volume_A3`, `pressure_bar` and `density_g_cm3`
  to the log for classical and UFF runs. The pressure is the molecular one (molecules from bonds
  and constraints) from the virial that both providers now return; on a dilute Lennard-Jones gas
  it gives Z = Z_MEASURED against Z_EXPECTED from the second virial coefficient.
- `[force_provider] tail_correction = true` (classical and UFF, with a cutoff): the Lennard-Jones
  energy and pressure beyond the cutoff.
```

- [ ] **Step 4: CLAUDE.md**
  - Architecture, `core/` list: add `` - `molecules.py` — `Molecules`: bond-graph pieces rebuilt across box faces (pressure, later the barostat). `` and `` - `pressure.py` — `PressureCalculator`: molecular pressure from `State.virial`; `density_g_cm3`. ``
  - Architecture, `forces/` entry: after "`ForceResult(energy, forces, metadata)`" write "`ForceResult(energy, forces, metadata, virial)` (virial 3x3 in eV, `sum d (x) f`; classical and UFF compute it, others return None)".
  - Gotchas, add: `- The logged pressure is the molecular one (molecules = bond graph + constraints); UFF's bonded virial is `sum x_i (x) F_i` over molecule-unwrapped coordinates, exact only because every bonded term lies within one molecule. `tests/virial_checks.py` checks any virial against the box-strain derivative.`
  - Test count: 319.

- [ ] **Step 5: Companion GUI** (separate repo; Windows Git via the Bash tool; WSL Python for `py_compile`)

```bash
cd /c/AJCamargo/gqteaWinToga/venv/src && git checkout main && git checkout -b gqteamd-pressure
```

In `gqteaMDinputBuilder.py`:
- `generate_toml`, the `[output]` list: after the `wrap_trajectory = ...` element, add the element (inside the list):

```python
                f"log_pressure = {str(self.parse_bool(payload.get('log_pressure', 'false'))).lower()}",
```

- `generate_toml`, classical branch, inside `if cutoff is not None:` after the skin line:

```python
                if self.parse_bool(payload.get("classical_tail_correction", "false")):
                    lines.append("tail_correction = true")
```

- `generate_toml`, UFF branch, after the `coulomb` lines:

```python
            if self.parse_bool(payload.get("uff_tail_correction", "false")):
                if cutoff is None:
                    raise ValueError("The UFF tail correction requires a cutoff.")
                if (payload.get("uff_lj_cutoff_mode", "plain") or "plain") == "shift":
                    raise ValueError("The UFF tail correction cannot be combined with the shifted LJ cutoff.")
                lines.append("tail_correction = true")
```

- UI: in `make_output_box`, after `outer.add(wrap_row)` add a row like the wrap row:

```python
        pressure_row = toga.Box(style=Pack(direction=ROW, margin_bottom=6))
        pressure_row.add(toga.Label("Log pressure", style=Pack(width=130, margin_top=6)))
        self.log_pressure_selection = toga.Selection(items=self.builder.BOOL_CHOICES, value="false", style=Pack(width=80))
        pressure_row.add(self.log_pressure_selection)
        outer.add(pressure_row)
```

  in the classical branch after the neighbor-skin row: `self.classical_tail_selection = self.make_selection_row(self.force_options_container, "Tail correction", self.builder.BOOL_CHOICES, "false")`; in the UFF branch after the Coulomb row: `self.uff_tail_selection = self.make_selection_row(self.force_options_container, "Tail correction", self.builder.BOOL_CHOICES, "false")`.
- Payload: next to `payload["wrap_trajectory"]` (or wherever the output values are collected) add `payload["log_pressure"] = self.log_pressure_selection.value or "false"`; classical branch `payload["classical_tail_correction"] = self.classical_tail_selection.value or "false"`; UFF branch `payload["uff_tail_correction"] = self.uff_tail_selection.value or "false"`. In the reset method that sets `self.wrap_trajectory_selection.value = "false"`, also set `self.log_pressure_selection.value = "false"`.
- `MANUAL_SUMMARY`: in the `[output]` line add "log_pressure true logs volume, pressure (bar) and density (classical and uff)"; after the UFF DSF line add `"- tail_correction = true (classical, uff; needs a cutoff) adds the LJ energy and pressure beyond the cutoff.\n"`.

Check with `py_compile` (WSL) and a `generate_toml` run with toga stubbed (as in earlier stages: `sys.modules` stubs for `toga`, `toga.style`, `toga.style.pack`): classical with cutoff and tail correction writes `tail_correction = true`; UFF tail without cutoff raises; `log_pressure = true` appears in `[output]`. `git diff --stat` (Windows Git) shows only the builder file.

- [ ] **Step 6: Full suite, then commit both repos**

Run `PYTEST -q` → 319 passed.

```bash
cd /c/gqteaMD/venv/src && git add USER_MANUAL.md docs/manual.html docs/USER_MANUAL.md CHANGELOG.md CLAUDE.md design/2026-12-01-npt-stage-c1-pressure-plan.md
git commit -m "docs: pressure logging, molecular pressure, LJ tail correction; Stage C1 plan

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
cd /c/AJCamargo/gqteaWinToga/venv/src && git add gqteaMDinputBuilder.py
git commit -m "gqteaMDinputBuilder: log_pressure and LJ tail correction options

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 7: Ask the owner before merging** `npt-stage-c1` (fast-forward) and `gqteamd-pressure` (`--no-ff`) into their `main`, and before pushing.
