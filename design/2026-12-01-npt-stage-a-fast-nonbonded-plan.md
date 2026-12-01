# NPT Stage A: Fast Nonbonded Forces — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make classical and UFF nonbonded forces (Lennard-Jones, Coulomb) vectorized and neighbor-listed, so a 256-atom argon box takes under 10 ms per force call instead of 460 ms, with energies and forces unchanged to 1e-10.

**Architecture:** A new `forces/neighbors.py` holds a vectorized pair search and a `VerletList` that also stays valid while the box is rescaled (needed by the Stage C barostat). A new `forces/pair_kernels.py` holds vectorized pair potentials that return per-pair energies and forces, and `reduce_pairs`, which sums them into total energy, per-atom forces and the virial tensor. The classical and UFF providers replace their per-pair Python loops with these; bonded terms are unchanged.

**Tech Stack:** Python 3.12, NumPy (no new dependency in this stage), pytest; run in WSL, conda env `gqteamd-dev`.

**Spec:** [design/2026-12-01-npt-barostat-design.md](2026-12-01-npt-barostat-design.md), section "Stage A".

## Global Constraints

- Run everything in WSL. Test command (from Windows), used below as `PYTEST <args>`:
  `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && python -m pytest -p no:cacheprovider <args>'`
- Never run `python` on the Windows side (there is no project Python there; a bare `python -` opens an interactive Windows interpreter that hangs).
- Internal units: angstrom, fs, amu, eV, eV/angstrom. All unit constants live in `gqteaMD/core/units.py`.
- `System` and `State` are frozen dataclasses; never mutate them.
- Results unchanged: energies and forces equal the pre-change pair loops to 1e-10 (relative and absolute).
- No new runtime dependency in Stage A (NumPy only).
- `.gitattributes` forces LF; keep LF line endings.
- Work on branch `npt-stage-a`; commit after each task; merging into `main` needs the owner's explicit OK.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Spec deviation (decided while planning)

The spec says "cell-list build". At the target sizes a cell list has fewer than three cells per
axis (256 argon atoms: 22.9 angstrom box, 12 angstrom list radius; 1000 atoms: 3 cells), so it
degenerates to all pairs. The plan uses a vectorized all-pairs search in row blocks instead;
Task 6 updates the spec sentence.

## File Structure

- Create `gqteaMD/forces/neighbors.py`: `minimum_image_pairs`, `VerletList`.
- Create `gqteaMD/forces/pair_kernels.py`: `pair_displacements`, `reduce_pairs`, `lennard_jones_12_6`, `uff_lennard_jones`, `coulomb_plain`.
- Modify `gqteaMD/core/units.py`: add `COULOMB_EV_ANGSTROM_PER_E2` (moved from `uff.py`).
- Modify `gqteaMD/forces/classical.py`: LJ through the kernels and an optional `VerletList`; parameter checks move to the constructor.
- Modify `gqteaMD/forces/uff.py`: LJ and Coulomb through the kernels; `_NeighborList`, `_ensure_neighbor_list`, `_nonbonded_pairs`, `_nonbonded_scale` replaced.
- Modify `gqteaMD/cli.py`: classical `use_neighbor_list`, `neighbor_skin_angstrom`.
- Create `tests/test_neighbors.py`, `tests/test_pair_kernels.py`; extend `tests/test_classical_force_provider.py`, `tests/test_uff.py`.
- Docs (Task 6): `USER_MANUAL.md` (+ regenerated `docs/manual.html`, `docs/USER_MANUAL.md`), `CHANGELOG.md`, `CLAUDE.md`, the spec; companion GUI `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py`.

---

### Task 0: Branch and baseline timing

**Files:** none committed. Scratch script in the session scratchpad (call it `$SCRATCH/timing.py`).

- [ ] **Step 1: Create the branch**

```bash
cd /c/gqteaMD/venv/src && git checkout -b npt-stage-a
```

- [ ] **Step 2: Write the timing script** (`$SCRATCH/timing.py`)

```python
"""Time force calls: 256-atom liquid-argon box (classical) and a 27-ethanol box (UFF)."""
import time

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.io.xyz import read_xyz


def argon():
    a, n = 5.72, 4
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    pos = np.array([(np.array([i, j, k]) + b) * a for i in range(n) for j in range(n) for k in range(n) for b in basis])
    pos += np.random.default_rng(0).normal(0, 0.1, pos.shape)
    system = System(["Ar"] * len(pos), np.full(len(pos), 39.948), Cell(n * a, n * a, n * a))
    provider = ClassicalForceProvider(["Ar"] * len(pos), [], {"Ar": LennardJonesType(0.0104, 3.40)}, cutoff_angstrom=10.0)
    return system, State(pos, np.zeros_like(pos), np.zeros_like(pos)), provider


def ethanol_box():
    symbols, single, _ = read_xyz("/mnt/c/gqteaMD/venv/src/examples/ethanol.xyz")
    single = single - single.mean(axis=0)
    shifts = [np.array([i, j, k]) * 7.0 for i in range(3) for j in range(3) for k in range(3)]
    pos = np.concatenate([single + s for s in shifts])
    system = System(symbols * 27, np.ones(len(pos)), Cell(21.0, 21.0, 21.0))
    return system, State(pos, np.zeros_like(pos), np.zeros_like(pos)), UFFForceProvider(cutoff_angstrom=10.0)


for name, (system, state, provider) in {"classical argon 256": argon(), "uff ethanol x27": ethanol_box()}.items():
    provider.compute(system, state)
    start = time.perf_counter()
    for _ in range(5):
        provider.compute(system, state)
    print(f"{name}: {(time.perf_counter() - start) / 5 * 1000:.1f} ms per force call")
```

- [ ] **Step 3: Run it on the unchanged code and note the two numbers**

Run (WSL, env active): `python $SCRATCH/timing.py`
Expected: classical argon around 460 ms; note the UFF number as the baseline for Task 6.

---

### Task 1: Neighbor search and Verlet list

**Files:**
- Create: `gqteaMD/forces/neighbors.py`
- Test: `tests/test_neighbors.py`

**Interfaces:**
- Produces: `minimum_image_pairs(cell: Cell, positions: np.ndarray, radius_angstrom: float) -> tuple[np.ndarray, np.ndarray]` (index arrays `i < j`, dtype `np.intp`, row-major order like `itertools.combinations`); module constant `_BLOCK_PAIRS: int`.
- Produces: `class VerletList(cutoff_angstrom: float, skin_angstrom: float)` with `.pairs(cell, positions) -> tuple[np.ndarray, np.ndarray]`, `.rebuilds: int`, `.pair_count: int`, `.cutoff_angstrom`, `.skin_angstrom`.

- [ ] **Step 1: Write the failing tests** (`tests/test_neighbors.py`)

```python
"""Pair search and the Verlet neighbor list, also under box rescaling."""

from itertools import combinations

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.forces.neighbors import VerletList, minimum_image_pairs


def _brute(cell, positions, radius):
    found = set()
    for a, b in combinations(range(len(positions)), 2):
        d = cell.minimum_image_displacement(positions[a] - positions[b])
        if float(np.dot(d, d)) <= radius * radius:
            found.add((a, b))
    return found


def _listed(i, j):
    return set(zip(i.tolist(), j.tolist()))


def _random_box(n=120, box=14.0, seed=0):
    rng = np.random.default_rng(seed)
    return Cell(box, box * 1.1, box * 0.9), rng.uniform(0.0, box, (n, 3))


def test_minimum_image_pairs_equals_brute_force():
    cell, positions = _random_box()
    i, j = minimum_image_pairs(cell, positions, 5.0)
    assert _listed(i, j) == _brute(cell, positions, 5.0)
    assert np.all(i < j) and i.dtype == np.intp


def test_radius_past_half_the_box_and_a_non_periodic_axis():
    cell = Cell(10.0, 10.0, 10.0, periodic=(True, False, True))
    positions = np.random.default_rng(1).uniform(0.0, 10.0, (40, 3))
    i, j = minimum_image_pairs(cell, positions, 7.5)
    assert _listed(i, j) == _brute(cell, positions, 7.5)


def test_row_blocks_give_the_same_pairs_in_the_same_order(monkeypatch):
    import gqteaMD.forces.neighbors as neighbors

    cell, positions = _random_box(n=60)
    whole = minimum_image_pairs(cell, positions, 6.0)
    monkeypatch.setattr(neighbors, "_BLOCK_PAIRS", 100)  # many small row blocks
    blocked = minimum_image_pairs(cell, positions, 6.0)
    np.testing.assert_array_equal(whole[0], blocked[0])
    np.testing.assert_array_equal(whole[1], blocked[1])


def test_no_pairs():
    cell = Cell(10.0, 10.0, 10.0)
    for positions in (np.zeros((1, 3)), np.zeros((0, 3)), np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])):
        i, j = minimum_image_pairs(cell, positions, 1.0)
        assert i.size == 0 and j.size == 0


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="cutoff"):
        VerletList(0.0, 1.0)
    with pytest.raises(ValueError, match="skin"):
        VerletList(4.0, -1.0)


def test_the_list_is_reused_until_an_atom_moves_half_the_skin():
    cell, positions = _random_box()
    neighbor_list = VerletList(4.0, 1.0)
    neighbor_list.pairs(cell, positions)
    assert neighbor_list.rebuilds == 1
    moved = positions.copy()
    moved[0, 0] += 0.49
    neighbor_list.pairs(cell, moved)
    assert neighbor_list.rebuilds == 1
    moved[0, 0] += 0.02
    neighbor_list.pairs(cell, moved)
    assert neighbor_list.rebuilds == 2
    neighbor_list.pairs(cell, moved[:-1])  # another atom count
    assert neighbor_list.rebuilds == 3


def test_the_list_follows_box_rescaling():
    """Scaling box and atoms together moves no atom relative to the box but brings far pairs
    closer: the list must be rebuilt exactly when (cutoff + skin) * s < cutoff (here s < 0.8)."""
    cell, positions = _random_box()
    neighbor_list = VerletList(4.0, 1.0)
    neighbor_list.pairs(cell, positions)
    for scale, rebuilds in ((1.05, 1), (0.85, 1), (0.79, 2)):
        scaled_cell = Cell(*(cell.lengths * scale))
        i, j = neighbor_list.pairs(scaled_cell, positions * scale)
        assert neighbor_list.rebuilds == rebuilds
        assert _brute(scaled_cell, positions * scale, 4.0) <= _listed(i, j)


def test_the_list_never_misses_a_pair_under_random_motion_and_rescaling():
    rng = np.random.default_rng(7)
    cell, positions = _random_box(n=80, box=12.0)
    neighbor_list = VerletList(3.5, 1.0)
    for _ in range(60):
        positions = positions + rng.normal(0.0, 0.08, positions.shape)
        scale = float(np.exp(rng.normal(0.0, 0.01)))
        cell, positions = Cell(*(cell.lengths * scale)), positions * scale
        i, j = neighbor_list.pairs(cell, positions)
        assert _brute(cell, positions, 3.5) <= _listed(i, j)
    assert 1 < neighbor_list.rebuilds < 60
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_neighbors.py -q`
Expected: collection error `ModuleNotFoundError: No module named 'gqteaMD.forces.neighbors'`.

- [ ] **Step 3: Implement** (`gqteaMD/forces/neighbors.py`)

```python
"""Neighbor search: the atom pairs within a radius, and a Verlet list kept between rebuilds."""

from __future__ import annotations

import numpy as np

from gqteaMD.core.cell import Cell

_BLOCK_PAIRS = 1_000_000  # candidate pairs per vectorized row block (memory ~ 24 MB)


def minimum_image_pairs(cell: Cell, positions: np.ndarray, radius_angstrom: float) -> tuple[np.ndarray, np.ndarray]:
    """All pairs i < j whose minimum-image distance is at most ``radius_angstrom``.

    A vectorized all-pairs search in blocks of rows. At the box sizes gqteaMD runs (up to a few
    thousand atoms with list radii of 10-14 angstrom) a cell list would have fewer than three
    cells per axis and gain nothing; the search runs only when a Verlet list is rebuilt. Pairs
    come in the order of ``itertools.combinations``.
    """
    positions = np.asarray(positions, dtype=float)
    natoms = positions.shape[0]
    radius2 = float(radius_angstrom) ** 2
    rows_per_block = max(1, _BLOCK_PAIRS // max(natoms, 1))
    columns = np.arange(natoms)
    found_i: list[np.ndarray] = []
    found_j: list[np.ndarray] = []
    for start in range(0, max(natoms - 1, 0), rows_per_block):
        rows = np.arange(start, min(start + rows_per_block, natoms - 1))
        displacement = cell.minimum_image_displacement(positions[rows, None, :] - positions[None, :, :])
        distance2 = np.einsum("abk,abk->ab", displacement, displacement)
        a, b = np.nonzero((columns[None, :] > rows[:, None]) & (distance2 <= radius2))
        found_i.append(rows[a])
        found_j.append(b)
    if not found_i:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    return np.concatenate(found_i).astype(np.intp), np.concatenate(found_j).astype(np.intp)


class VerletList:
    """The pairs within cutoff + skin, rebuilt only when a pair could have come within the cutoff.

    With reference positions r0 and box lengths L0 from the last build, current lengths L,
    s = min(1, min_k L_k / L0_k) and delta_i = mic(r_i - r0_i * L / L0), the list is still complete
    while (cutoff + skin) * s - 2 max_i |delta_i| >= cutoff: a pair left out was farther than
    cutoff + skin, rescaling shrinks that by at most s, and each atom of the pair moved at most
    max |delta| relative to the rescaled box. Without box changes this is the usual criterion,
    no atom moved more than skin / 2. Forces always recompute distances, so extra pairs are harmless.
    """

    def __init__(self, cutoff_angstrom: float, skin_angstrom: float):
        """Store the cutoff and the skin; nothing is built until the first call of ``pairs``."""
        if cutoff_angstrom <= 0.0:
            raise ValueError("Neighbor-list cutoff must be positive")
        if skin_angstrom < 0.0:
            raise ValueError("Neighbor-list skin must be non-negative")
        self.cutoff_angstrom = float(cutoff_angstrom)
        self.skin_angstrom = float(skin_angstrom)
        self.rebuilds = 0
        self._i: np.ndarray | None = None
        self._j: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._reference_lengths: np.ndarray | None = None

    @property
    def list_radius(self) -> float:
        """The search radius of a rebuild: cutoff plus skin."""
        return self.cutoff_angstrom + self.skin_angstrom

    @property
    def pair_count(self) -> int:
        """Number of pairs in the current list (0 before the first build)."""
        return 0 if self._i is None else int(self._i.size)

    def pairs(self, cell: Cell, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the listed pairs (i < j), rebuilding the list first if it may be incomplete."""
        positions = np.asarray(positions, dtype=float)
        if not self._is_complete(cell, positions):
            self._i, self._j = minimum_image_pairs(cell, positions, self.list_radius)
            self._reference = positions.copy()
            self._reference_lengths = cell.lengths
            self.rebuilds += 1
        assert self._i is not None and self._j is not None
        return self._i, self._j

    def _is_complete(self, cell: Cell, positions: np.ndarray) -> bool:
        if self._reference is None or self._reference_lengths is None or positions.shape != self._reference.shape:
            return False
        if positions.shape[0] == 0:
            return True
        ratio = cell.lengths / self._reference_lengths
        moved = cell.minimum_image_displacement(positions - self._reference * ratio)
        largest = float(np.max(np.linalg.norm(moved, axis=1)))
        shrink = min(1.0, float(np.min(ratio)))
        return self.list_radius * shrink - 2.0 * largest >= self.cutoff_angstrom
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_neighbors.py -q`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/neighbors.py tests/test_neighbors.py
git commit -m "Neighbor search and a Verlet list that survives box rescaling

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Vectorized pair kernels

**Files:**
- Create: `gqteaMD/forces/pair_kernels.py`
- Modify: `gqteaMD/core/units.py` (add the Coulomb constant), `gqteaMD/forces/uff.py:21` (import it instead of defining it)
- Test: `tests/test_pair_kernels.py`

**Interfaces:**
- Produces:
  - `pair_displacements(cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray` (shape `(n, 3)`, minimum-image `r_i - r_j`)
  - `reduce_pairs(natoms: int, i, j, d, pair_energy, pair_force) -> tuple[float, np.ndarray, np.ndarray]` (total energy, forces `(natoms, 3)`, virial `(3, 3)` = sum `d (x) f`)
  - `lennard_jones_12_6(d, epsilon, sigma) -> tuple[np.ndarray, np.ndarray]` (per-pair energy `(n,)`, force on atom i `(n, 3)`)
  - `uff_lennard_jones(d, x, depth, shift_cutoff: float | None = None) -> tuple[np.ndarray, np.ndarray]`
  - `coulomb_plain(d, charge_products) -> tuple[np.ndarray, np.ndarray]`
  - `gqteaMD.core.units.COULOMB_EV_ANGSTROM_PER_E2 = 14.3996454784255` (still importable from `gqteaMD.forces.uff`)

- [ ] **Step 1: Write the failing tests** (`tests/test_pair_kernels.py`)

```python
"""Vectorized pair kernels: forces are minus the energy gradient, and reduce_pairs sums correctly."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2
from gqteaMD.forces.pair_kernels import (
    coulomb_plain,
    lennard_jones_12_6,
    pair_displacements,
    reduce_pairs,
    uff_lennard_jones,
)


def _vectors(n=25, seed=3, low=2.6, high=8.0):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return directions * rng.uniform(low, high, n)[:, None]


def _assert_force_is_minus_gradient(kernel, d, *params):
    _energy, force = kernel(d, *params)
    h = 1.0e-6
    for axis in range(3):
        up, down = d.copy(), d.copy()
        up[:, axis] += h
        down[:, axis] -= h
        numeric = -(kernel(up, *params)[0] - kernel(down, *params)[0]) / (2.0 * h)
        np.testing.assert_allclose(force[:, axis], numeric, rtol=1e-6, atol=1e-9)


def test_kernel_forces_are_minus_the_energy_gradient():
    d = _vectors()
    n = len(d)
    rng = np.random.default_rng(4)
    _assert_force_is_minus_gradient(lennard_jones_12_6, d, rng.uniform(0.005, 0.02, n), rng.uniform(3.0, 3.8, n))
    _assert_force_is_minus_gradient(uff_lennard_jones, d, rng.uniform(3.0, 4.0, n), rng.uniform(0.002, 0.01, n))
    _assert_force_is_minus_gradient(uff_lennard_jones, d, rng.uniform(3.0, 4.0, n), rng.uniform(0.002, 0.01, n), 9.0)
    _assert_force_is_minus_gradient(coulomb_plain, d, rng.uniform(-0.5, 0.5, n))


def test_kernels_at_their_known_points():
    sigma, epsilon = 3.4, 0.0104
    minimum = np.array([[2.0 ** (1.0 / 6.0) * sigma, 0.0, 0.0]])
    energy, force = lennard_jones_12_6(minimum, np.array([epsilon]), np.array([sigma]))
    assert energy[0] == pytest.approx(-epsilon) and np.allclose(force, 0.0, atol=1e-15)

    x, depth = 3.85, 0.0045
    energy, force = uff_lennard_jones(np.array([[0.0, x, 0.0]]), np.array([x]), np.array([depth]))
    assert energy[0] == pytest.approx(-depth) and np.allclose(force, 0.0, atol=1e-15)
    at_cutoff = uff_lennard_jones(np.array([[0.0, 0.0, 9.0]]), np.array([x]), np.array([depth]), 9.0)[0]
    assert at_cutoff[0] == pytest.approx(0.0, abs=1e-15)

    energy, force = coulomb_plain(np.array([[0.0, 0.0, 5.0]]), np.array([-1.0]))
    assert energy[0] == pytest.approx(-COULOMB_EV_ANGSTROM_PER_E2 / 5.0)
    assert force[0, 2] == pytest.approx(-COULOMB_EV_ANGSTROM_PER_E2 / 25.0)  # attraction pulls i toward j


def test_reduce_pairs_matches_a_loop():
    rng = np.random.default_rng(5)
    natoms = 7
    i, j = np.triu_indices(natoms, k=1)
    d = rng.normal(size=(i.size, 3))
    pair_energy = rng.normal(size=i.size)
    pair_force = rng.normal(size=(i.size, 3))
    energy, forces, virial = reduce_pairs(natoms, i, j, d, pair_energy, pair_force)

    expected_forces = np.zeros((natoms, 3))
    expected_virial = np.zeros((3, 3))
    for p in range(i.size):
        expected_forces[i[p]] += pair_force[p]
        expected_forces[j[p]] -= pair_force[p]
        expected_virial += np.outer(d[p], pair_force[p])
    assert energy == pytest.approx(float(np.sum(pair_energy)))
    np.testing.assert_allclose(forces, expected_forces, atol=1e-14)
    np.testing.assert_allclose(virial, expected_virial, atol=1e-13)


def test_reduce_pairs_without_pairs():
    empty = np.zeros(0, dtype=np.intp)
    energy, forces, virial = reduce_pairs(4, empty, empty, np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    assert energy == 0.0 and forces.shape == (4, 3) and not forces.any() and not virial.any()


def test_pair_displacements_use_the_minimum_image():
    cell = Cell(10.0, 10.0, 10.0)
    positions = np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]])
    d = pair_displacements(cell, positions, np.array([0]), np.array([1]))
    np.testing.assert_allclose(d, [[1.0, 0.0, 0.0]])
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_pair_kernels.py -q`
Expected: collection error (`cannot import name 'COULOMB_EV_ANGSTROM_PER_E2' from 'gqteaMD.core.units'` or `No module named 'gqteaMD.forces.pair_kernels'`).

- [ ] **Step 3: Move the Coulomb constant into `core/units.py`**

Append to `gqteaMD/core/units.py`:

```python
# Coulomb constant e^2 / (4 pi eps0) in eV angstrom per elementary charge squared
COULOMB_EV_ANGSTROM_PER_E2 = 14.3996454784255
```

In `gqteaMD/forces/uff.py` delete the line `COULOMB_EV_ANGSTROM_PER_E2 = 14.3996454784255` and add to the imports:

```python
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2
```

(`tests/test_uff.py` imports the name from `gqteaMD.forces.uff`; the import keeps it there.)

- [ ] **Step 4: Implement** (`gqteaMD/forces/pair_kernels.py`)

```python
"""Vectorized pair interactions over arrays of atom pairs.

Each kernel takes the minimum-image vectors d = r_i - r_j of the pairs (shape (n, 3)) and per-pair
parameters, and returns the per-pair energies (n,) and the force on atom i of every pair (n, 3);
the force on atom j is the opposite. ``reduce_pairs`` sums them into the total energy, per-atom
forces and the virial tensor sum d (x) f (the quantity the pressure needs, Stage C).
"""

from __future__ import annotations

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2


def pair_displacements(cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Minimum-image vectors r_i - r_j for the pairs (i, j)."""
    return cell.minimum_image_displacement(positions[i] - positions[j])


def reduce_pairs(
    natoms: int,
    i: np.ndarray,
    j: np.ndarray,
    d: np.ndarray,
    pair_energy: np.ndarray,
    pair_force: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Total energy, per-atom forces (f on i, -f on j) and the virial sum_p d_p (x) f_p."""
    forces = np.zeros((natoms, 3))
    for axis in range(3):
        forces[:, axis] = np.bincount(i, pair_force[:, axis], natoms) - np.bincount(j, pair_force[:, axis], natoms)
    virial = np.asarray(d, dtype=float).T @ np.asarray(pair_force, dtype=float)
    return float(np.sum(pair_energy)), forces, virial


def _distance2(d: np.ndarray) -> np.ndarray:
    return np.einsum("pk,pk->p", d, d)


def lennard_jones_12_6(d: np.ndarray, epsilon: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4 eps [(sigma/r)^12 - (sigma/r)^6] per pair, and the force on atom i."""
    inverse_r2 = 1.0 / _distance2(d)
    sigma6 = (sigma * sigma * inverse_r2) ** 3
    sigma12 = sigma6 * sigma6
    energy = 4.0 * epsilon * (sigma12 - sigma6)
    force = (24.0 * epsilon * (2.0 * sigma12 - sigma6) * inverse_r2)[:, None] * d
    return energy, force


def uff_lennard_jones(
    d: np.ndarray, x: np.ndarray, depth: np.ndarray, shift_cutoff: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """UFF's D [(x/r)^12 - 2 (x/r)^6] per pair (optionally shifted to zero at shift_cutoff)."""
    distance = np.sqrt(_distance2(d))
    ratio6 = (x / distance) ** 6
    energy = depth * (ratio6 * ratio6 - 2.0 * ratio6)
    if shift_cutoff is not None:
        cutoff_ratio6 = (x / shift_cutoff) ** 6
        energy = energy - depth * (cutoff_ratio6 * cutoff_ratio6 - 2.0 * cutoff_ratio6)
    force = (12.0 * depth * (x**12 / distance**14 - x**6 / distance**8))[:, None] * d
    return energy, force


def coulomb_plain(d: np.ndarray, charge_products: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """k q_i q_j / r per pair, and the force on atom i."""
    distance2 = _distance2(d)
    distance = np.sqrt(distance2)
    prefactor = COULOMB_EV_ANGSTROM_PER_E2 * charge_products
    return prefactor / distance, (prefactor / (distance2 * distance))[:, None] * d
```

- [ ] **Step 5: Run the tests and watch them pass; check UFF still imports**

Run: `PYTEST tests/test_pair_kernels.py tests/test_uff.py -q`
Expected: all pass (`test_uff.py` unchanged).

- [ ] **Step 6: Commit**

```bash
git add gqteaMD/forces/pair_kernels.py gqteaMD/core/units.py gqteaMD/forces/uff.py tests/test_pair_kernels.py
git commit -m "Vectorized pair kernels (LJ 12-6, UFF LJ, Coulomb) with the pair virial

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Classical provider on the kernels, with a neighbor list

**Files:**
- Modify: `gqteaMD/forces/classical.py` (constructor; `_compute_lennard_jones`)
- Modify: `gqteaMD/cli.py:_build_classical_force_provider` (two keys)
- Test: `tests/test_classical_force_provider.py` (append)

**Interfaces:**
- Consumes: `VerletList` (Task 1); `pair_displacements`, `reduce_pairs`, `lennard_jones_12_6` (Task 2).
- Produces: `ClassicalForceProvider(..., use_neighbor_list: bool = True, neighbor_skin_angstrom: float = 2.0)`; TOML `[force_provider] use_neighbor_list`, `neighbor_skin_angstrom` for `type = "classical"`.

Behavior to keep: pairs are skipped (in this order) when bonded and `exclude_bonded`, when either type has no LJ parameters; a remaining pair at zero distance raises `"Classical Lennard-Jones pair has zero atom-atom distance"`; pairs beyond the cutoff (`r^2 > cutoff^2`) are skipped. New: invalid LJ parameters (`epsilon < 0`, `sigma <= 0`) are refused in the constructor, with the old messages.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_classical_force_provider.py`)

```python
# --- vectorized Lennard-Jones and the neighbor list (0.12) --------------------------------

from itertools import combinations as _combinations
from math import sqrt as _sqrt


def _reference_classical_lj(provider, system, state):
    """The pair loop the provider used before 0.12, kept as the reference."""
    bonded = {tuple(sorted((b.atom_i, b.atom_j))) for b in provider.bonds}
    energy, forces = 0.0, np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        if provider.exclude_bonded and (a, b) in bonded:
            continue
        type_a, type_b = provider.atom_types[a], provider.atom_types[b]
        if type_a not in provider.lennard_jones or type_b not in provider.lennard_jones:
            continue
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r2 = float(np.dot(d, d))
        if provider.cutoff_angstrom is not None and r2 > provider.cutoff_angstrom**2:
            continue
        pa, pb = provider.lennard_jones[type_a], provider.lennard_jones[type_b]
        eps = _sqrt(pa.epsilon_ev * pb.epsilon_ev)
        sig = 0.5 * (pa.sigma_angstrom + pb.sigma_angstrom)
        s6 = (sig * sig / r2) ** 3
        energy += 4.0 * eps * (s6 * s6 - s6)
        f = 24.0 * eps * (2.0 * s6 * s6 - s6) / r2 * d
        forces[a] += f
        forces[b] -= f
    return energy, forces


def _mixed_box(seed=0):
    """125 atoms of Ar, Kr and an LJ-less type X on a jittered grid filling an 18 angstrom box,
    so pairs cross every face, with three bonds."""
    from gqteaMD.forces.classical import HarmonicBond, LennardJonesType

    rng = np.random.default_rng(seed)
    grid = np.array([[a, b, c] for a in range(5) for b in range(5) for c in range(5)], dtype=float)
    positions = (grid + 0.5) * 3.6 + rng.uniform(-0.3, 0.3, grid.shape)
    types = [("Ar", "Kr", "X")[k % 3] for k in range(len(positions))]
    system = System(types, np.full(len(positions), 39.948), Cell(18.0, 18.0, 18.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    lj = {"Ar": LennardJonesType(0.0104, 3.40), "Kr": LennardJonesType(0.0141, 3.65)}
    bonds = [HarmonicBond(0, 1, 2.0, 3.6), HarmonicBond(5, 6, 2.0, 3.6), HarmonicBond(30, 31, 2.0, 3.6)]
    return system, state, types, lj, bonds


@pytest.mark.parametrize("exclude_bonded", [True, False])
@pytest.mark.parametrize("cutoff", [None, 8.5])
@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_vectorized_lennard_jones_equals_the_pair_loop(exclude_bonded, cutoff, use_neighbor_list):
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    provider = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=cutoff, exclude_bonded=exclude_bonded,
                                      use_neighbor_list=use_neighbor_list)
    forces = np.zeros_like(state.positions)
    energy = provider._compute_lennard_jones(system, state, forces)
    expected_energy, expected_forces = _reference_classical_lj(provider, system, state)
    assert energy == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(forces, expected_forces, rtol=1e-10, atol=1e-10)


def test_the_neighbor_list_is_kept_between_calls_and_matches_all_pairs_after_motion():
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    listed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5)
    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=False)
    rng = np.random.default_rng(1)
    for _ in range(4):
        state = state.with_updates(positions=state.positions + rng.normal(0.0, 0.15, state.positions.shape))
        a, b = listed.compute(system, state), plain.compute(system, state)
        assert a.energy == pytest.approx(b.energy, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(a.forces, b.forces, rtol=1e-10, atol=1e-10)
    assert listed._neighbor_list.rebuilds < 4


def test_classical_lj_parameters_and_skin_are_checked_at_construction():
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    with pytest.raises(ValueError, match="epsilon values must be non-negative"):
        ClassicalForceProvider(["Ar"], [], {"Ar": LennardJonesType(-1.0, 3.4)})
    with pytest.raises(ValueError, match="sigma values must be positive"):
        ClassicalForceProvider(["Ar"], [], {"Ar": LennardJonesType(0.01, 0.0)})
    with pytest.raises(ValueError, match="neighbor_skin_angstrom must be non-negative"):
        ClassicalForceProvider(["Ar"], [], {}, cutoff_angstrom=5.0, neighbor_skin_angstrom=-1.0)


def test_coincident_lj_atoms_are_still_an_error():
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    state = State(np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    provider = ClassicalForceProvider(["Ar", "Ar"], [], {"Ar": LennardJonesType(0.01, 3.4)}, cutoff_angstrom=8.0)
    with pytest.raises(ValueError, match="zero atom-atom distance"):
        provider.compute(system, state)


def test_toml_classical_neighbor_list_keys():
    from gqteaMD.cli import _build_classical_force_provider

    config = {"force_provider": {"type": "classical", "cutoff_angstrom": 8.0, "use_neighbor_list": False,
                                 "neighbor_skin_angstrom": 1.5,
                                 "lennard_jones": {"Ar": {"epsilon_ev": 0.0104, "sigma_angstrom": 3.4}}}}
    provider = _build_classical_force_provider(config, ["Ar", "Ar"])
    assert provider.use_neighbor_list is False and provider.neighbor_skin_angstrom == 1.5
    default = _build_classical_force_provider({"force_provider": {"type": "classical", "cutoff_angstrom": 8.0}}, ["Ar"])
    assert default.use_neighbor_list is True and default.neighbor_skin_angstrom == 2.0
```

`tests/test_classical_force_provider.py` already imports `numpy as np`, `pytest`, `Cell`, `State`, `System`.

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_classical_force_provider.py -q`
Expected: the new tests fail with `TypeError: ... unexpected keyword argument 'use_neighbor_list'` (and the construction-check test with `DID NOT RAISE`); the old tests pass.

- [ ] **Step 3: Implement in `gqteaMD/forces/classical.py`**

Imports: replace `from itertools import combinations` and `from math import sqrt` (if `sqrt` is no longer used elsewhere in the file) with:

```python
from gqteaMD.forces.neighbors import VerletList
from gqteaMD.forces.pair_kernels import lennard_jones_12_6, pair_displacements, reduce_pairs
```

Constructor: new signature and body (the bond checks stay where they are, in `_compute_bonds`):

```python
    def __init__(
        self,
        atom_types: list[str],
        bonds: list[HarmonicBond] | None = None,
        lennard_jones: dict[str, LennardJonesType] | None = None,
        cutoff_angstrom: float | None = None,
        exclude_bonded: bool = True,
        use_neighbor_list: bool = True,
        neighbor_skin_angstrom: float = 2.0,
    ):
        """Store force-field parameters, check them, and set up the nonbonded pair tables."""
        self.atom_types = list(atom_types)
        self.bonds = list(bonds or [])
        self.lennard_jones = dict(lennard_jones or {})
        self.cutoff_angstrom = None if cutoff_angstrom is None else float(cutoff_angstrom)
        self.exclude_bonded = bool(exclude_bonded)
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_skin_angstrom = float(neighbor_skin_angstrom)
        self._bonded_pairs = {tuple(sorted((bond.atom_i, bond.atom_j))) for bond in self.bonds}

        if self.cutoff_angstrom is not None and self.cutoff_angstrom <= 0:
            raise ValueError("Classical cutoff_angstrom must be positive")
        if self.neighbor_skin_angstrom < 0.0:
            raise ValueError("Classical neighbor_skin_angstrom must be non-negative")
        for params in self.lennard_jones.values():
            if params.epsilon_ev < 0:
                raise ValueError("Classical Lennard-Jones epsilon values must be non-negative")
            if params.sigma_angstrom <= 0:
                raise ValueError("Classical Lennard-Jones sigma values must be positive")

        # per-atom LJ tables; atoms of a type without LJ parameters take no part
        self._has_lj = np.array([t in self.lennard_jones for t in self.atom_types], dtype=bool)
        self._epsilon = np.array([self.lennard_jones[t].epsilon_ev if t in self.lennard_jones else 0.0
                                  for t in self.atom_types])
        self._sigma = np.array([self.lennard_jones[t].sigma_angstrom if t in self.lennard_jones else 1.0
                                for t in self.atom_types])
        self._neighbor_list = (
            VerletList(self.cutoff_angstrom, self.neighbor_skin_angstrom)
            if self.use_neighbor_list and self.cutoff_angstrom is not None
            else None
        )
```

Replace `_compute_lennard_jones` with:

```python
    def _compute_lennard_jones(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate Lennard-Jones nonbonded energy and forces (vectorized over pairs)."""
        natoms = system.natoms
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(natoms, k=1)
        keep = self._has_lj[i] & self._has_lj[j]
        if self.exclude_bonded and self._bonded_pairs:
            bonded_keys = np.array([a * natoms + b for a, b in self._bonded_pairs], dtype=np.int64)
            keep &= ~np.isin(i.astype(np.int64) * natoms + j, bonded_keys)
        i, j = i[keep], j[keep]
        d = pair_displacements(system.cell, state.positions, i, j)
        distance2 = np.einsum("pk,pk->p", d, d)
        if np.any(distance2 == 0.0):
            raise ValueError("Classical Lennard-Jones pair has zero atom-atom distance")
        if self.cutoff_angstrom is not None:
            inside = distance2 <= self.cutoff_angstrom**2
            i, j, d = i[inside], j[inside], d[inside]
        epsilon = np.sqrt(self._epsilon[i] * self._epsilon[j])
        sigma = 0.5 * (self._sigma[i] + self._sigma[j])
        pair_energy, pair_force = lennard_jones_12_6(d, epsilon, sigma)
        energy, pair_forces, _virial = reduce_pairs(natoms, i, j, d, pair_energy, pair_force)
        forces += pair_forces
        return energy
```

(The `_bonded_pairs` set holds sorted tuples `(a, b)` with `a < b`, matching `i < j`.)

- [ ] **Step 4: Wire the TOML keys** — in `gqteaMD/cli.py`, `_build_classical_force_provider`, change the return to:

```python
    return ClassicalForceProvider(
        atom_types=atom_types,
        bonds=bonds,
        lennard_jones=lennard_jones,
        cutoff_angstrom=None if cutoff is None else float(cutoff),
        exclude_bonded=exclude_bonded,
        use_neighbor_list=_config_bool(provider_config.get("use_neighbor_list", True)),
        neighbor_skin_angstrom=float(provider_config.get("neighbor_skin_angstrom", 2.0)),
    )
```

- [ ] **Step 5: Run the tests and watch them pass**

Run: `PYTEST tests/test_classical_force_provider.py tests/test_cli.py tests/test_dynamics_consistency.py -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add gqteaMD/forces/classical.py gqteaMD/cli.py tests/test_classical_force_provider.py
git commit -m "Classical provider: vectorized Lennard-Jones and a Verlet neighbor list

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: UFF nonbonded terms on the kernels

**Files:**
- Modify: `gqteaMD/forces/uff.py` (constructor neighbor list; `_compute_lennard_jones`; `_compute_electrostatics`; metadata helpers; remove `_NeighborList`, `_ensure_neighbor_list`, `_nonbonded_pairs`, `_nonbonded_scale`)
- Test: `tests/test_uff.py` (append)

**Interfaces:**
- Consumes: `VerletList` (Task 1); `pair_displacements`, `reduce_pairs`, `uff_lennard_jones`, `coulomb_plain` (Task 2).
- Produces: unchanged public API of `UFFForceProvider`; metadata keys `neighbor_pair_count` and `neighbor_list_rebuilds` with the same meaning (`neighbor_pair_count` = listed pairs with a list, else N(N-1)/2; rebuilds = 0 without a list).

Behavior to keep: a pair's scale is 0 if bonded (policies `exclude_12`, `exclude_12_13`) or 1-3 (policy `exclude_12_13`), else the 1-4 scale if it is a 1-4 pair, else 1; zero-scale pairs are skipped before the zero-distance check (`"UFF Lennard-Jones pair has zero atom-atom distance"`, `"UFF Coulomb pair has zero atom-atom distance"`); pairs with `r^2 > cutoff^2` are skipped; `shift` mode subtracts the pair energy at the cutoff.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_uff.py`)

```python
# --- vectorized nonbonded terms (0.12) -----------------------------------------------------

from itertools import combinations as _combinations
from math import sqrt as _sqrt


def _reference_uff_nonbonded(provider, system, state):
    """The LJ and Coulomb pair loops UFF used before 0.12, kept as the reference."""
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    topology = provider.topology
    policy = provider.nonbonded_exclusions

    def scale_for(pair, one_four):
        if policy in {"exclude_12", "exclude_12_13"} and pair in topology.bonded_pairs:
            return 0.0
        if policy == "exclude_12_13" and pair in topology.angle_pairs:
            return 0.0
        return one_four if pair in topology.one_four_pairs else 1.0

    cutoff = provider.cutoff_angstrom
    lj_energy, coulomb_energy = 0.0, 0.0
    forces = np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r2 = float(np.dot(d, d))
        if cutoff is not None and r2 > cutoff**2:
            continue
        r = _sqrt(r2)
        scale = scale_for((a, b), provider.lj_14_scale)
        if scale:
            pa, pb = _params(topology.atom_types[a]), _params(topology.atom_types[b])
            x = _sqrt(pa.x1 * pb.x1)
            eps = _sqrt(pa.d1_kcal_per_mol * pb.d1_kcal_per_mol) * KCAL_PER_MOL_TO_EV
            pair = eps * ((x / r) ** 12 - 2.0 * (x / r) ** 6)
            if cutoff is not None and provider.lj_cutoff_mode == "shift":
                pair -= eps * ((x / cutoff) ** 12 - 2.0 * (x / cutoff) ** 6)
            lj_energy += scale * pair
            f = scale * 12.0 * eps * (x**12 / r**14 - x**6 / r**8) * d
            forces[a] += f
            forces[b] -= f
        scale = scale_for((a, b), provider.electrostatic_14_scale)
        if scale and provider.electrostatics:
            prefactor = scale * COULOMB_EV_ANGSTROM_PER_E2 * topology.charges[a] * topology.charges[b]
            coulomb_energy += prefactor / r
            f = prefactor * d / (r2 * r)
            forces[a] += f
            forces[b] -= f
    return lj_energy, coulomb_energy, forces


def _ethanol_box():
    """Eight ethanol molecules 7 angstrom apart in a 14 angstrom box, so molecules and pairs
    cross the box faces; random fixed charges."""
    from pathlib import Path

    from gqteaMD.io.xyz import read_xyz

    symbols, single, _ = read_xyz(Path(__file__).resolve().parents[1] / "examples" / "ethanol.xyz")
    single = single - single.mean(axis=0)
    shifts = [np.array([a, b, c]) * 7.0 - 1.0 for a in range(2) for b in range(2) for c in range(2)]
    positions = np.concatenate([single + shift for shift in shifts])
    system = System(symbols * 8, np.ones(len(positions)), Cell(14.0, 14.0, 14.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    charges = np.random.default_rng(3).uniform(-0.4, 0.4, len(positions)).tolist()
    return system, state, charges


@pytest.mark.parametrize(
    "exclusions, lj_14, coulomb_14, mode",
    [("exclude_12_13", 1.0, 1.0, "plain"), ("exclude_12", 0.5, 0.8333, "shift"), ("none", 0.5, 0.5, "plain")],
)
@pytest.mark.parametrize("cutoff, use_list", [(6.5, True), (6.5, False), (None, False)])
def test_vectorized_uff_nonbonded_equals_the_pair_loops(exclusions, lj_14, coulomb_14, mode, cutoff, use_list):
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=cutoff, charges=charges, nonbonded_exclusions=exclusions,
                                lj_14_scale=lj_14, electrostatic_14_scale=coulomb_14,
                                lj_cutoff_mode=mode, use_neighbor_list=use_list)
    result = provider.compute(system, state)  # builds the topology
    lj_forces, coulomb_forces = np.zeros_like(state.positions), np.zeros_like(state.positions)
    lj = provider._compute_lennard_jones(system, state, lj_forces)
    coulomb = provider._compute_electrostatics(system, state, coulomb_forces)
    expected_lj, expected_coulomb, expected_forces = _reference_uff_nonbonded(provider, system, state)
    assert lj == pytest.approx(expected_lj, rel=1e-10, abs=1e-10)
    assert coulomb == pytest.approx(expected_coulomb, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(lj_forces + coulomb_forces, expected_forces, rtol=1e-10, atol=1e-10)
    assert result.metadata["lennard_jones_energy"] == pytest.approx(expected_lj, rel=1e-10, abs=1e-10)
```

`tests/test_uff.py` already imports `numpy as np`, `pytest`, `Cell`, `State`, `System`, and from `gqteaMD.forces.uff` both `UFFForceProvider` and `COULOMB_EV_ANGSTROM_PER_E2`; `compute` reports the LJ energy as `metadata["lennard_jones_energy"]`.

- [ ] **Step 2: Run them and confirm they pass on the old code** (the reference is the old algorithm, so this checks the reference itself before the code changes)

Run: `PYTEST tests/test_uff.py -q -k vectorized`
Expected: all 9 parametrizations PASS on the unchanged provider. If one fails, the reference is wrong: fix the test before Step 3.

- [ ] **Step 3: Implement in `gqteaMD/forces/uff.py`**

Imports: add

```python
from gqteaMD.forces.neighbors import VerletList
from gqteaMD.forces.pair_kernels import coulomb_plain, pair_displacements, reduce_pairs, uff_lennard_jones
```

Delete the `_NeighborList` dataclass. In `__init__`, replace `self._neighbor_list: _NeighborList | None = None` and `self._neighbor_list_rebuilds = 0` with the lines below, placed **after** the existing validation block (so `cutoff_angstrom <= 0` and a negative skin still raise their UFF messages first):

```python
        self._neighbor_list = (
            VerletList(self.cutoff_angstrom, self.neighbor_skin_angstrom)
            if self.use_neighbor_list and self.cutoff_angstrom is not None
            else None
        )
        self._pair_tables: dict[str, np.ndarray] | None = None
```

(`self._neighbor_list` must exist before the validation lines run only if something there reads it; nothing does.)

In `compute`, the metadata entry `"neighbor_list_rebuilds": self._neighbor_list_rebuilds` becomes:

```python
                "neighbor_list_rebuilds": 0 if self._neighbor_list is None else self._neighbor_list.rebuilds,
```

Replace `_compute_lennard_jones`, `_compute_electrostatics`, `_nonbonded_scale`, `_nonbonded_pairs`, `_ensure_neighbor_list` and `_neighbor_pair_count` with:

```python
    def _compute_lennard_jones(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate UFF Lennard-Jones energy and forces (vectorized over pairs)."""
        i, j, d, scale = self._scaled_pairs(system, state, self.lj_14_scale, "Lennard-Jones")
        tables = self._nonbonded_tables(system.natoms)
        x = np.sqrt(tables["x1"][i] * tables["x1"][j])
        depth = np.sqrt(tables["d1"][i] * tables["d1"][j]) * KCAL_PER_MOL_TO_EV
        shift = self.cutoff_angstrom if self.cutoff_angstrom is not None and self.lj_cutoff_mode == "shift" else None
        pair_energy, pair_force = uff_lennard_jones(d, x, depth, shift)
        energy, pair_forces, _virial = reduce_pairs(
            system.natoms, i, j, d, scale * pair_energy, scale[:, None] * pair_force
        )
        forces += pair_forces
        return energy

    def _compute_electrostatics(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate Coulomb energy and forces for explicit fixed charges (vectorized over pairs)."""
        assert self._topology is not None
        if not self.electrostatics:
            return 0.0
        if self._topology.charges is None:
            raise ValueError("UFF electrostatics requires per-atom charges")
        i, j, d, scale = self._scaled_pairs(system, state, self.electrostatic_14_scale, "Coulomb")
        charges = np.asarray(self._topology.charges, dtype=float)
        pair_energy, pair_force = coulomb_plain(d, scale * charges[i] * charges[j])
        energy, pair_forces, _virial = reduce_pairs(system.natoms, i, j, d, pair_energy, pair_force)
        forces += pair_forces
        return energy

    def _scaled_pairs(
        self, system: System, state: State, one_four_scale: float, label: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The nonbonded pairs that count (scale > 0, within the cutoff): i, j, d and their scales."""
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(system.natoms, k=1)
        tables = self._nonbonded_tables(system.natoms)
        keys = i.astype(np.int64) * system.natoms + j
        scale = np.ones(i.size)
        scale[np.isin(keys, tables["one_four_keys"])] = one_four_scale
        scale[np.isin(keys, tables["excluded_keys"])] = 0.0
        keep = scale != 0.0
        i, j, scale = i[keep], j[keep], scale[keep]
        d = pair_displacements(system.cell, state.positions, i, j)
        distance2 = np.einsum("pk,pk->p", d, d)
        if np.any(distance2 == 0.0):
            raise ValueError(f"UFF {label} pair has zero atom-atom distance")
        if self.cutoff_angstrom is not None:
            inside = distance2 <= self.cutoff_angstrom**2
            i, j, d, scale = i[inside], j[inside], d[inside], scale[inside]
        return i, j, d, scale

    def _nonbonded_tables(self, natoms: int) -> dict[str, np.ndarray]:
        """Per-atom LJ parameters and the excluded / 1-4 pair keys (i * N + j), built once."""
        assert self._topology is not None
        if self._pair_tables is None:
            topology = self._topology
            excluded: set[tuple[int, int]] = set()
            if self.nonbonded_exclusions in {"exclude_12", "exclude_12_13"}:
                excluded |= set(topology.bonded_pairs)
            if self.nonbonded_exclusions == "exclude_12_13":
                excluded |= set(topology.angle_pairs)

            def keys(pairs) -> np.ndarray:
                return np.array(sorted(a * natoms + b for a, b in pairs), dtype=np.int64)

            params = [_params(atom_type) for atom_type in topology.atom_types]
            self._pair_tables = {
                "x1": np.array([p.x1 for p in params]),
                "d1": np.array([p.d1_kcal_per_mol for p in params]),
                "excluded_keys": keys(excluded),
                "one_four_keys": keys(topology.one_four_pairs),
            }
        return self._pair_tables

    def _neighbor_pair_count(self, system: System) -> int:
        """Return the current number of candidate nonbonded pairs."""
        if self._neighbor_list is not None and self._neighbor_list.pair_count:
            return self._neighbor_list.pair_count
        return system.natoms * (system.natoms - 1) // 2
```

Then delete the now-unused helpers and check what else referenced them:

Run: `grep -n "_nonbonded_scale\|_nonbonded_pairs\|_ensure_neighbor_list\|_neighbor_list_rebuilds\|_NeighborList" gqteaMD/forces/uff.py`
Expected: no output. Keep `from itertools import combinations` only if `grep -n "combinations" gqteaMD/forces/uff.py` still shows uses (topology detection uses it).

Note: `_neighbor_pair_count` keeps the old meaning: with a list that has been built it returns the listed pairs; before the first build (or without a list) N(N-1)/2.

- [ ] **Step 4: Run the UFF tests and watch them pass**

Run: `PYTEST tests/test_uff.py tests/test_cli.py -q`
Expected: all pass, the existing neighbor-list tests (`test_uff_neighbor_list_matches_all_pairs_nonbonded`, `..._rebuilds_after_large_displacement`, `test_neighbor_list_skin_may_extend_past_half_the_box`) included.

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/uff.py tests/test_uff.py
git commit -m "UFF: vectorized Lennard-Jones and Coulomb on the shared Verlet list

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Full suite, real runs and timing

**Files:** none changed unless a check fails.

- [ ] **Step 1: Full suite**

Run: `PYTEST -q`
Expected: all pass (236 before this stage plus the new tests: 8 + 5 + 12 + 9 = 34, so 270).

- [ ] **Step 2: Example runs still work** (WSL, env active, in a scratch copy of `examples/`)

```bash
cp -r /mnt/c/gqteaMD/venv/src/examples $SCRATCH/examples_check && cd $SCRATCH/examples_check
gqteaMD run classical_water.toml && gqteaMD run uff_water.toml && gqteaMD run uff_water_charged.toml
```

Expected: each finishes; compare the last log line of each with the committed log in `examples/` (`tail -1`): `total_eV` agrees to the printed 8 decimals, or differs only in the last digit (summation order).

- [ ] **Step 3: Timing**

Run: `python $SCRATCH/timing.py`
Expected: classical argon 256 below 10 ms per force call (was ~460 ms); UFF ethanol x27 several times faster than the Task 0 baseline. Note both numbers for the CHANGELOG.

If classical argon is above 10 ms: profile with `python -m cProfile -s cumtime $SCRATCH/timing.py | head -30` and report before changing anything.

---

### Task 6: Docs, spec note, companion GUI

**Files:**
- Modify: `USER_MANUAL.md` (classical section, ~line 962; UFF neighbor-list text, ~line 1083; Current Limitations, ~line 1677), then regenerate `docs/manual.html` and `docs/USER_MANUAL.md`
- Modify: `CHANGELOG.md` (`## Unreleased`), `CLAUDE.md` (architecture `forces/` entry; test count), the spec
- Modify: `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (separate repo, branch `gqteamd-classical-neighbor-list`)

- [ ] **Step 1: Manual — classical section.** After the `exclude_bonded` field description in "## 10. Classical Force Provider", add:

```markdown
- `use_neighbor_list`: when `true` (the default) and a cutoff is set, gqteaMD keeps a
  Verlet list of the pairs within `cutoff_angstrom + neighbor_skin_angstrom` and rebuilds
  it only when an atom has moved more than half the skin. Without a cutoff every pair is
  computed. The nonbonded forces are vectorized either way: a 256-atom liquid-argon box
  takes about N ms per step (was 460 ms).
- `neighbor_skin_angstrom`: the extra distance of the list (default `2.0`). A larger skin
  means fewer rebuilds but more pairs per step.
```

(Replace N with the Task 5 number.) Add the two keys, commented, to the classical TOML example block of that section:

```toml
use_neighbor_list = true       # default
neighbor_skin_angstrom = 2.0   # default
```

- [ ] **Step 2: Manual — Current Limitations.** Delete the line `- Neighbor lists for large classical simulations.`

- [ ] **Step 3: Regenerate the site manual**

Run (WSL, env active): `python tools/site/make_manual.py`
Expected: `wrote .../docs/manual.html` and `wrote .../docs/USER_MANUAL.md`.

- [ ] **Step 4: CHANGELOG** — under `## Unreleased`, add a `### Changed` section (after `### Added`):

```markdown
### Changed
- Classical and UFF nonbonded forces (Lennard-Jones, Coulomb) are vectorized over pairs, and the
  classical provider gains the Verlet neighbor list UFF had (`use_neighbor_list`,
  `neighbor_skin_angstrom`, on by default with a cutoff): a 256-atom liquid-argon box takes
  N ms per force call instead of 460 ms, and UFF boxes are M times faster, with the same
  energies and forces (to 1e-10). Invalid classical Lennard-Jones parameters are now refused
  when the input is read.
```

(Fill in N and M from Task 5.)

- [ ] **Step 5: CLAUDE.md** — in the Architecture list, replace the `forces/` entry with:

```markdown
- `forces/` — `base.py` defines the `ForceProvider` Protocol and
  `ForceResult(energy, forces, metadata)`. Implementations: `mock.py`,
  `classical.py`, `uff.py` (+ `uff_parameters.py`), `xtb.py`, `gaussian.py`.
  `neighbors.py` (vectorized pair search, `VerletList`, valid under box rescaling) and
  `pair_kernels.py` (vectorized LJ/Coulomb kernels; `reduce_pairs` returns energy, forces and
  the virial `sum d (x) f`) serve the classical and UFF nonbonded terms.
```

and update the test count in the Commands section to the Task 5 number.

- [ ] **Step 6: Spec note** — in `design/2026-12-01-npt-barostat-design.md`, section "Neighbor list", replace the first bullet's "a NumPy cell-list build of all pairs" with "a vectorized NumPy all-pairs search in row blocks (a cell list has fewer than three cells per axis at the target sizes) of all pairs".

- [ ] **Step 7: Companion GUI** (separate repo; Windows Git for status/diff, WSL Python for checks)

```bash
cd /c/AJCamargo/gqteaWinToga/venv/src && git checkout -b gqteamd-classical-neighbor-list
```

In `gqteaMDinputBuilder.py`:
- `generate_toml`, classical branch, right after the `cutoff_angstrom` line is appended (inside `if cutoff is not None:`), add:

```python
                skin = self.parse_float(
                    payload.get("classical_neighbor_skin_angstrom", "2.0"), "Classical neighbor skin"
                )
                lines.append(f"neighbor_skin_angstrom = {skin}")
```

- UI, classical branch, after `self.classical_cutoff_input = self.make_text_row(...)`, add:

```python
            self.classical_neighbor_skin_input = self.make_text_row(
                self.force_options_container,
                "Neighbor skin",
                "Verlet-list skin in angstrom, used with a cutoff",
                "2.0",
            )
```

- Payload, classical branch, add:

```python
            payload["classical_neighbor_skin_angstrom"] = self.classical_neighbor_skin_input.value or "2.0"
```

Check: `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/AJCamargo/gqteaWinToga/venv/src && python -m py_compile gqteaMDinputBuilder.py && echo compiled'`
Expected: `compiled`. Then `git diff` (Windows Git) shows only these three edits.

- [ ] **Step 8: Full suite again, then commit both repos**

Run: `PYTEST -q` → all pass.

```bash
cd /c/gqteaMD/venv/src && git add USER_MANUAL.md docs/manual.html docs/USER_MANUAL.md CHANGELOG.md CLAUDE.md design/
git commit -m "docs: vectorized nonbonded forces and the classical neighbor list; NPT design and Stage A plan

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
cd /c/AJCamargo/gqteaWinToga/venv/src && git add gqteaMDinputBuilder.py
git commit -m "gqteaMDinputBuilder: classical neighbor-list skin

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 9: Ask the owner before merging** `npt-stage-a` into gqteaMD `main` (fast-forward) and `gqteamd-classical-neighbor-list` into the GUI `main` (`--no-ff`).
