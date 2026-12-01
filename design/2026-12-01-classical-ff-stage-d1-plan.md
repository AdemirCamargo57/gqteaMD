# Classical Force Field Stage D1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the `classical` provider type-based bonds and angles, `energy_unit`, charges with plain/DSF Coulomb, 1-2/1-3 exclusions and 1-4 scaling, `combining_rule`, `atom_types` repeat and `detect_bonds`, sharing the nonbonded pipeline with UFF, without changing any existing result.

**Architecture:** Three shared modules come out of / next to `uff.py`: `forces/topology.py` (bond detection, angle/torsion generation), `forces/nonbonded.py` (exclusion and 1-4 pair keys, pair selection, Coulomb), `forces/geometry.py` (vectorized harmonic bonds and angles). UFF moves onto `topology.py` and `nonbonded.py` with identical numbers. The classical provider resolves its topology on the first force call (bonds explicit or detected, angles generated, parameters looked up by type) and computes every term vectorized. A new `forces/classical_params.py` turns the TOML table into the provider (units, type tables, compatibility rule).

**Tech Stack:** Python 3.12, NumPy, SciPy (already a dependency), pytest; conda env `gqteamd-dev` in WSL.

**Spec:** `design/2026-12-01-classical-force-field-design.md` (read its "Compatibility rule", "Energy terms and conventions", "Units", "TOML schema" and "Code structure" sections; Stage D1 only — dihedrals, impropers, wildcards and `missing_dihedrals` are D2).

## Global Constraints

- Run Python, tests and tools ONLY in WSL: `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && <command>'`. Never run `python` on the Windows side. Git runs on the Windows side (Git Bash, `cd /c/gqteaMD/venv/src && git ...`).
- Internal units everywhere: length angstrom, energy eV, angles radians inside the code; convert only when reading TOML. All conversion constants come from `gqteaMD/core/units.py`; never type a literal conversion factor elsewhere.
- `System`/`State` are frozen; never mutate them.
- Compatibility rule (spec): a classical TOML file that uses none of the force-field keys (`angle_types`, `dihedral_types`, `improper_types`, `charges`, `type_charges`, `nonbonded_exclusions`, `lj_14_scale`, `electrostatic_14_scale`) gives the same energies, forces and virial as before to 1e-12; in force-field mode `exclude_bonded` is an error naming `nonbonded_exclusions`.
- UFF must give identical energies, forces and virials (to 1e-12) after the refactor; `tests/test_uff.py` runs unchanged.
- Harmonic convention is `1/2 k (x - x0)^2` for bonds and angles; angles in the TOML are degrees; `energy_unit` is `"eV"` (default), `"kcal/mol"` or `"kJ/mol"`; old keys `k_ev_per_angstrom2` and `epsilon_ev` are always eV; giving an old and a new key for one parameter is an error.
- In force-field mode the defaults are `nonbonded_exclusions = "exclude_12_13"`, `lj_14_scale = 0.5`, `electrostatic_14_scale = 0.5`; `coulomb` defaults to `"plain"`, `dsf_alpha_per_angstrom` to 0.2, `combining_rule` to `"lorentz-berthelot"`, `bond_detection_scale` to 1.2.
- Error messages of the classical provider start with "Classical"; existing messages that tests match stay word for word.
- No new dependencies. LF line endings (`.gitattributes`). Tests mirror module names and prefer physics checks (finite differences, virial vs box strain, energy conservation).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (or the implementer's own model name). Never add `.superpowers/` or scratch files. Do not merge or push.

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `tests/force_cases.py` (new) | builds the regression systems (classical and UFF) from examples and fixtures | 1 |
| `tools/make_force_baseline.py` (new) | writes `tests/data/force_baseline.npz` from the current code | 1 |
| `tests/data/force_baseline.npz` (new) | recorded energies, forces, virials before any change | 1 |
| `tests/test_force_regression.py` (new) | compares every case with the baseline to 1e-12 | 1 |
| `gqteaMD/core/units.py` | gains `KCAL_PER_MOL_TO_EV`, `KJ_PER_MOL_TO_EV` | 1 |
| `gqteaMD/forces/topology.py` (new) | `normalize_pair`, `neighbors_by_atom`, `detect_bonds`, `generate_angles`, `generate_torsions`, `generate_inversions` | 2 |
| `gqteaMD/forces/nonbonded.py` (new) | `NonbondedPairs`, `pair_keys`, `excluded_pairs`, `one_four_pairs`, `select_pairs`, `coulomb_energy` | 2 |
| `gqteaMD/forces/uff.py` | uses the two modules, re-exports the moved names | 2 |
| `gqteaMD/forces/geometry.py` (new) | `harmonic_bonds`, `harmonic_angles` (vectorized, with virial) | 3 |
| `gqteaMD/forces/classical.py` | `HarmonicAngle`, `ClassicalTopology`, `ClassicalTypeTables`, lazy topology, all terms | 3, 4, 5 |
| `gqteaMD/forces/classical_params.py` (new) | TOML -> `ClassicalForceProvider` | 6 |
| `gqteaMD/config.py`, `gqteaMD/cli.py` | `config_bool` moves to config.py; cli builder calls classical_params | 6 |
| `tests/test_geometry.py`, `tests/test_nonbonded.py`, `tests/test_classical_force_field.py`, `tests/test_classical_params.py` (new) | tests of the new code | 2-6 |
| `tools/make_water_box.py`, `examples/water_box_tip3p.xyz`, `examples/classical_tip3p_water_box_npt.toml` | TIP3P example | 7 |
| `tests/test_examples_npt.py` | runs the TIP3P example | 7 |
| `USER_MANUAL.md` (+ regenerated `docs/manual.html`, `docs/USER_MANUAL.md`), `CLAUDE.md`, `CHANGELOG.md`, `README.md` | docs | 8 |

---

### Task 1: Regression baseline and energy-unit constants

**Files:**
- Create: `tests/force_cases.py`, `tools/make_force_baseline.py`, `tests/data/force_baseline.npz`, `tests/test_force_regression.py`
- Modify: `gqteaMD/core/units.py`, `gqteaMD/forces/uff_parameters.py:8`
- Test: `tests/test_force_regression.py`

**Interfaces:**
- Produces: `tests/force_cases.py::CASES` (dict name -> zero-argument builder returning `(provider, system, state)`), `tests/data/force_baseline.npz` with keys `<name>/energy`, `<name>/forces`, `<name>/virial`; `gqteaMD.core.units.KCAL_PER_MOL_TO_EV`, `gqteaMD.core.units.KJ_PER_MOL_TO_EV`.

The baseline MUST be generated from the code at the start of this task (branch `classical-ff-d1`, commit 5022222, before any source change), because it is the reference that proves Tasks 2-6 change nothing.

- [ ] **Step 1: Write the case builders**

`tests/force_cases.py`:

```python
"""Systems whose energies, forces and virials must not change across the classical force-field
work (Stage D1): the classical provider in its old (legacy) form and UFF before and after the
shared-module refactor. tools/make_force_baseline.py records them; test_force_regression.py
compares."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gqteaMD.cli import _build_force_provider
from gqteaMD.config import load_config
from gqteaMD.core.cell import Cell
from gqteaMD.core.masses import masses_for_symbols
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType
from gqteaMD.io.xyz import read_xyz

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
BASELINE = Path(__file__).resolve().parent / "data" / "force_baseline.npz"


def _from_toml(toml: str, cell: tuple[float, float, float] | None = None):
    """Provider, system and state of an example TOML at its input geometry (cell from the file)."""
    config = load_config(EXAMPLES / toml)
    symbols, positions, _comment = read_xyz(EXAMPLES / config["input"]["xyz"])
    cell_config = config["cell"]
    lengths = cell or (float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=Cell(*lengths))
    state = State(positions=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions))
    return _build_force_provider(config, EXAMPLES, symbols), system, state


def _mixed_box(**options):
    """125 atoms of Ar, Kr and an LJ-less type X on a jittered grid in an 18 angstrom box, with
    three bonds (as in tests/test_classical_force_provider.py)."""
    rng = np.random.default_rng(0)
    grid = np.array([[a, b, c] for a in range(5) for b in range(5) for c in range(5)], dtype=float)
    positions = (grid + 0.5) * 3.6 + rng.uniform(-0.3, 0.3, grid.shape)
    types = [("Ar", "Kr", "X")[k % 3] for k in range(len(positions))]
    system = System(types, np.full(len(positions), 39.948), Cell(18.0, 18.0, 18.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    lj = {"Ar": LennardJonesType(0.0104, 3.40), "Kr": LennardJonesType(0.0141, 3.65)}
    bonds = [HarmonicBond(0, 1, 2.0, 3.6), HarmonicBond(5, 6, 2.0, 3.6), HarmonicBond(30, 31, 2.0, 3.6)]
    return ClassicalForceProvider(types, bonds, lj, **options), system, state


def _uff_ethanol():
    """UFF defaults on ethanol (bonds, angles, torsions, inversions detected) in a 20 angstrom box."""
    from gqteaMD.forces.uff import UFFForceProvider

    symbols, positions, _comment = read_xyz(EXAMPLES / "ethanol.xyz")
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=Cell(20.0, 20.0, 20.0))
    state = State(positions=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions))
    return UFFForceProvider(cutoff_angstrom=9.0), system, state


CASES = {
    "classical_mixed_cutoff_list": lambda: _mixed_box(cutoff_angstrom=8.5),
    "classical_mixed_cutoff_plain": lambda: _mixed_box(cutoff_angstrom=8.5, use_neighbor_list=False),
    "classical_mixed_tail": lambda: _mixed_box(cutoff_angstrom=8.5, tail_correction=True),
    "classical_mixed_no_cutoff_no_exclusion": lambda: _mixed_box(exclude_bonded=False),
    "classical_water_example": lambda: _from_toml("classical_water.toml"),
    "classical_argon_example": lambda: _from_toml("classical_argon_npt.toml"),
    "uff_ethanol": _uff_ethanol,
    "uff_water_charged_example": lambda: _from_toml("uff_water_charged.toml"),
    "uff_ethene_explicit_example": lambda: _from_toml("uff_ethene_explicit_topology.toml"),
    "uff_water_box_example": lambda: _from_toml("uff_water_box_npt.toml"),
}


def compute(name: str):
    """Energy, forces and virial of one case."""
    provider, system, state = CASES[name]()
    result = provider.compute(system, state)
    return result.energy, result.forces, result.virial
```

If an example TOML lacks a `[cell]` table (check `uff_water_charged.toml` and `uff_ethene_explicit_topology.toml`), pass `cell=(20.0, 20.0, 20.0)` in its lambda instead. If `ethanol.xyz` with `cutoff_angstrom=9.0` is refused by the 20 angstrom box (it should not be: 9 < 10), lower the cutoff to 8.0.

- [ ] **Step 2: Write the baseline tool and generate the baseline from the unchanged code**

`tools/make_force_baseline.py`:

```python
"""Record tests/data/force_baseline.npz: energies, forces and virials of tests/force_cases.py.

Run once, from the code before the classical force-field work (Stage D1); the regression test
then proves the refactor and the new classical code leave these results unchanged. Do not
re-run it to make a failing regression test pass."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from force_cases import BASELINE, CASES, compute  # noqa: E402


def main() -> None:
    arrays = {}
    for name in CASES:
        energy, forces, virial = compute(name)
        arrays[f"{name}/energy"] = np.array(energy)
        arrays[f"{name}/forces"] = forces
        arrays[f"{name}/virial"] = virial
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BASELINE, **arrays)
    print(f"wrote {BASELINE} ({len(CASES)} cases)")


if __name__ == "__main__":
    main()
```

Run: `python tools/make_force_baseline.py`
Expected: `wrote .../tests/data/force_baseline.npz (10 cases)`. Every case must have a non-None virial (classical and UFF compute one); if one is None, stop and report.

- [ ] **Step 3: Write the regression test**

`tests/test_force_regression.py`:

```python
"""The classical (legacy form) and UFF results stay what they were before Stage D1, to 1e-12."""

import numpy as np
import pytest

from force_cases import BASELINE, CASES, compute


@pytest.mark.parametrize("name", sorted(CASES))
def test_force_results_match_the_recorded_baseline(name):
    baseline = np.load(BASELINE)
    energy, forces, virial = compute(name)
    np.testing.assert_allclose(energy, baseline[f"{name}/energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces, baseline[f"{name}/forces"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(virial, baseline[f"{name}/virial"], rtol=1e-12, atol=1e-12)
```

(`tests/` is on the import path: `tests/test_classical_force_provider.py` already does `from virial_checks import ...`.)

Run: `python -m pytest -p no:cacheprovider tests/test_force_regression.py -q`
Expected: 10 passed.

- [ ] **Step 4: Write the failing units test**

Append to a new `tests/test_units.py`:

```python
from gqteaMD.core import units


def test_molar_energy_units():
    """1 eV = 96.485332123 kJ/mol = 23.0605478 kcal/mol (CODATA 2018: e N_A / 1000)."""
    assert units.KJ_PER_MOL_TO_EV * 96.48533212331 == pytest.approx(1.0, rel=1e-12)
    assert units.KCAL_PER_MOL_TO_EV == pytest.approx(4.184 * units.KJ_PER_MOL_TO_EV, rel=1e-15)


def test_uff_parameters_reexport_the_same_kcal_constant():
    from gqteaMD.forces import uff_parameters

    assert uff_parameters.KCAL_PER_MOL_TO_EV is units.KCAL_PER_MOL_TO_EV
```

(with `import pytest` at the top). Run it: FAIL with `AttributeError: module 'gqteaMD.core.units' has no attribute 'KJ_PER_MOL_TO_EV'`.

- [ ] **Step 5: Move the constant**

In `gqteaMD/core/units.py` add (keep the existing literal value exactly, so UFF numbers do not move):

```python
# Molar energies: 1 kcal/mol = 4.184 kJ/mol; 1 eV = 96.48533212331 kJ/mol (e N_A / 1000, CODATA 2018)
KCAL_PER_MOL_TO_EV = 0.0433641153087705
KJ_PER_MOL_TO_EV = KCAL_PER_MOL_TO_EV / 4.184
```

In `gqteaMD/forces/uff_parameters.py` replace the line `KCAL_PER_MOL_TO_EV = 0.0433641153087705` by `from gqteaMD.core.units import KCAL_PER_MOL_TO_EV  # noqa: F401  (re-exported)` (placed with the imports).

Run: `python -m pytest -p no:cacheprovider tests/test_units.py tests/test_force_regression.py tests/test_uff.py -q` — all pass.

- [ ] **Step 6: Commit**

```bash
git add tests/force_cases.py tools/make_force_baseline.py tests/data/force_baseline.npz tests/test_force_regression.py tests/test_units.py gqteaMD/core/units.py gqteaMD/forces/uff_parameters.py
git commit -m "tests: force regression baseline for Stage D1; molar energy units in core/units"
```

---

### Task 2: Shared topology and nonbonded modules; UFF moves onto them

**Files:**
- Create: `gqteaMD/forces/topology.py`, `gqteaMD/forces/nonbonded.py`, `tests/test_nonbonded.py`
- Modify: `gqteaMD/forces/uff.py` (lines 57-66 `_NonbondedPairs`, 469-553 `_compute_electrostatics`/`_nonbonded_pairs`/`_nonbonded_tables`, 634-725 detection/generation, 781-792 `_neighbors_by_atom`, 856-864 `_normalize_pair`/`_validate_atom_index`)
- Test: `tests/test_nonbonded.py`, `tests/test_force_regression.py`, `tests/test_uff.py` (unchanged)

**Interfaces:**
- Consumes: the baseline of Task 1.
- Produces (exact signatures):
  - `gqteaMD.forces.topology`: `normalize_pair(atom_i: int, atom_j: int) -> tuple[int, int]`; `neighbors_by_atom(natoms: int, bonds, label: str = "UFF") -> list[set[int]]`; `detect_bonds(system, state, bond_detection_scale: float = 1.2, label: str = "UFF") -> list[tuple[int, int]]`; `generate_angles(natoms, bonds, label="UFF") -> list[tuple[int, int, int]]`; `generate_torsions(natoms, bonds, label="UFF") -> list[tuple[int, int, int, int]]`; `generate_inversions(natoms, bonds, label="UFF") -> list[tuple[int, int, int, int]]`; `validate_atom_index(atom: int, natoms: int, interaction: str, label: str = "UFF") -> None`.
  - `gqteaMD.forces.nonbonded`: `NONBONDED_EXCLUSION_POLICIES`, `COULOMB_METHODS`; `NonbondedPairs(i, j, d, lj_scale, coulomb_scale)` (frozen dataclass); `pair_keys(pairs, natoms: int) -> np.ndarray`; `excluded_pairs(policy: str, bonds, angles) -> set[tuple[int, int]]`; `one_four_pairs(torsions) -> set[tuple[int, int]]`; `select_pairs(cell, positions, i, j, *, excluded_keys, one_four_keys, lj_14_scale, coulomb_14_scale, electrostatics, cutoff, label, lj_atoms=None) -> NonbondedPairs`; `coulomb_energy(natoms, pairs, charges, method, alpha, cutoff) -> tuple[float, np.ndarray, np.ndarray]`.
  - `gqteaMD.forces.uff` keeps importing/re-exporting `detect_bonds`, `generate_angles`, `generate_torsions`, `generate_inversions` (tests import them from `uff`), and keeps `_NonbondedPairs` as an alias of `NonbondedPairs`, `_normalize_pair` and `_validate_atom_index` as thin aliases.

Ruling on the spec: the spec says the `detect_bonds` error "no longer says UFF". With the `label` parameter, UFF keeps its words and the classical provider passes `label="Classical"`, so neither provider's message names the other; that is what the spec asks for.

- [ ] **Step 1: Write failing tests for the nonbonded helpers**

`tests/test_nonbonded.py`:

```python
"""The nonbonded pair pipeline shared by the classical and UFF providers."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.forces.nonbonded import (
    coulomb_energy,
    excluded_pairs,
    one_four_pairs,
    pair_keys,
    select_pairs,
)
from gqteaMD.forces.pair_kernels import coulomb_plain


def _chain(natoms=5, spacing=1.5):
    positions = np.array([[1.0 + spacing * k, 2.0 + 0.3 * (k % 2), 3.0] for k in range(natoms)])
    i, j = np.triu_indices(natoms, k=1)
    return positions, i, j


def test_pair_keys_are_sorted_unordered_and_unique():
    assert pair_keys([(3, 1), (1, 3), (0, 2)], 5).tolist() == [0 * 5 + 2, 1 * 5 + 3]


def test_exclusion_policies():
    bonds, angles = [(0, 1), (1, 2)], [(0, 1, 2)]
    assert excluded_pairs("none", bonds, angles) == set()
    assert excluded_pairs("exclude_12", bonds, angles) == {(0, 1), (1, 2)}
    assert excluded_pairs("exclude_12_13", bonds, angles) == {(0, 1), (1, 2), (0, 2)}
    with pytest.raises(ValueError, match="nonbonded_exclusions must be one of"):
        excluded_pairs("all", bonds, angles)


def test_one_four_pairs_come_from_the_torsion_ends():
    assert one_four_pairs([(3, 1, 2, 0), (0, 1, 2, 4)]) == {(0, 3), (0, 4)}


def test_select_pairs_scales_and_masks():
    """Chain 0-1-2-3-4: 1-2 and 1-3 excluded, 1-4 scaled, the rest full; atom 4 has no LJ."""
    positions, i, j = _chain()
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4)]
    angles = [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    excluded = pair_keys(excluded_pairs("exclude_12_13", bonds, angles), 5)
    one_four = pair_keys({(0, 3), (1, 4)}, 5)
    lj_atoms = np.array([True, True, True, True, False])
    pairs = select_pairs(Cell(30.0, 30.0, 30.0), positions, i, j, excluded_keys=excluded, one_four_keys=one_four,
                         lj_14_scale=0.5, coulomb_14_scale=0.25, electrostatics=True, cutoff=None,
                         label="Test", lj_atoms=lj_atoms)
    got = {(int(a), int(b)): (float(l), float(c)) for a, b, l, c in zip(pairs.i, pairs.j, pairs.lj_scale, pairs.coulomb_scale)}
    assert got == {(0, 3): (0.5, 0.25), (0, 4): (0.0, 1.0), (1, 4): (0.0, 0.25)}


def test_select_pairs_refuses_coincident_atoms_with_the_label():
    positions = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="Test Lennard-Jones pair has zero atom-atom distance"):
        select_pairs(Cell(10.0, 10.0, 10.0), positions, np.array([0]), np.array([1]),
                     excluded_keys=np.array([], dtype=np.int64), one_four_keys=np.array([], dtype=np.int64),
                     lj_14_scale=1.0, coulomb_14_scale=1.0, electrostatics=False, cutoff=None, label="Test")


def test_coulomb_energy_sums_the_scaled_plain_pairs():
    positions, i, j = _chain()
    charges = np.array([0.4, -0.4, 0.3, -0.2, -0.1])
    pairs = select_pairs(Cell(30.0, 30.0, 30.0), positions, i, j, excluded_keys=np.array([], dtype=np.int64),
                         one_four_keys=pair_keys({(0, 3)}, 5), lj_14_scale=1.0, coulomb_14_scale=0.5,
                         electrostatics=True, cutoff=None, label="Test")
    energy, forces, virial = coulomb_energy(5, pairs, charges, "plain", 0.2, None)
    expected = 0.0
    for a, b in zip(i, j):
        scale = 0.5 if (a, b) == (0, 3) else 1.0
        e, _f = coulomb_plain((positions[a] - positions[b])[None, :], np.array([scale * charges[a] * charges[b]]))
        expected += float(e[0])
    assert energy == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)
```

Run: `python -m pytest -p no:cacheprovider tests/test_nonbonded.py -q` — FAIL with `ModuleNotFoundError: No module named 'gqteaMD.forces.nonbonded'`.

- [ ] **Step 2: Create `gqteaMD/forces/topology.py`**

Move `detect_bonds`, `generate_angles`, `generate_torsions`, `generate_inversions`, `_neighbors_by_atom` (as `neighbors_by_atom`), `_normalize_pair` (as `normalize_pair`) and `_validate_atom_index` (as `validate_atom_index`) out of `uff.py` verbatim, adding the `label` parameter (default `"UFF"`) and using it in every message that today says "UFF" (e.g. `f"{label} has no bond-detection radius for {symbol_i}-{symbol_j}"`, `f"{label} bond cannot connect an atom to itself"`, `f"{label} {interaction} atom index {atom} is out of range for {natoms} atoms"`). `generate_angles`/`generate_torsions`/`generate_inversions` pass `label` to `neighbors_by_atom`. Module docstring: "Bond graphs: bond detection from covalent radii and the angles, torsions and inversions a bond list implies (shared by the UFF and classical providers)." `COVALENT_RADII` comes from `gqteaMD.forces.uff_parameters` as today.

In `uff.py`: `from gqteaMD.forces.topology import detect_bonds, generate_angles, generate_inversions, generate_torsions, neighbors_by_atom as _neighbors_by_atom, normalize_pair as _normalize_pair, validate_atom_index as _validate_atom_index` and delete the moved bodies. Every UFF call keeps its current arguments (the default label keeps the words).

- [ ] **Step 3: Create `gqteaMD/forces/nonbonded.py`**

```python
"""The nonbonded pair pipeline shared by the classical and UFF providers.

Candidate pairs (i < j, from a neighbor list or all pairs) get two scales: one for Lennard-Jones
and one for Coulomb, 0 for an excluded pair, the 1-4 scale for a 1-4 pair, else 1. A pair that
neither term counts is dropped before the zero-distance check; then the pairs beyond the cutoff
are dropped (the cutoff is inclusive)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.forces.pair_kernels import coulomb_dsf, coulomb_plain, pair_displacements, reduce_pairs
from gqteaMD.forces.topology import normalize_pair

NONBONDED_EXCLUSION_POLICIES = {"none", "exclude_12", "exclude_12_13"}
COULOMB_METHODS = {"plain", "dsf"}


@dataclass(frozen=True)
class NonbondedPairs:
    """Pairs within the cutoff that count for LJ or Coulomb: indices (i < j), minimum-image
    d = r_i - r_j, and the scale of each pair for each term (0 where that term skips it)."""

    i: np.ndarray
    j: np.ndarray
    d: np.ndarray
    lj_scale: np.ndarray
    coulomb_scale: np.ndarray


def pair_keys(pairs: Iterable[tuple[int, int]], natoms: int) -> np.ndarray:
    """Sorted int64 keys a * natoms + b (a < b) of unordered atom pairs."""
    return np.array(sorted({a * natoms + b for a, b in (normalize_pair(p, q) for p, q in pairs)}), dtype=np.int64)


def excluded_pairs(policy: str, bonds, angles) -> set[tuple[int, int]]:
    """The pairs a nonbonded_exclusions policy removes: 1-2 (bonds) and, for exclude_12_13, 1-3 (angle ends)."""
    if policy not in NONBONDED_EXCLUSION_POLICIES:
        raise ValueError(f"nonbonded_exclusions must be one of {sorted(NONBONDED_EXCLUSION_POLICIES)}")
    excluded: set[tuple[int, int]] = set()
    if policy in {"exclude_12", "exclude_12_13"}:
        excluded |= {normalize_pair(a, b) for a, b in bonds}
    if policy == "exclude_12_13":
        excluded |= {normalize_pair(a, c) for a, _b, c in angles}
    return excluded


def one_four_pairs(torsions) -> set[tuple[int, int]]:
    """The end atoms of every torsion i-j-k-l: the 1-4 pairs."""
    return {normalize_pair(a, d) for a, _b, _c, d in torsions}


def select_pairs(
    cell: Cell,
    positions: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    *,
    excluded_keys: np.ndarray,
    one_four_keys: np.ndarray,
    lj_14_scale: float,
    coulomb_14_scale: float,
    electrostatics: bool,
    cutoff: float | None,
    label: str,
    lj_atoms: np.ndarray | None = None,
) -> NonbondedPairs:
    """The candidate pairs that LJ or Coulomb counts within the cutoff, with both scales.

    ``lj_atoms`` (per-atom bool) removes LJ from pairs with an atom that has no LJ parameters.
    A coincident pair that LJ counts names LJ in the error, else Coulomb.
    """
    natoms = len(positions)
    keys = i.astype(np.int64) * natoms + j
    excluded = np.isin(keys, excluded_keys)
    one_four = np.isin(keys, one_four_keys)

    def scales(one_four_scale: float) -> np.ndarray:
        return np.where(excluded, 0.0, np.where(one_four, one_four_scale, 1.0))

    lj_scale = scales(lj_14_scale)
    if lj_atoms is not None:
        lj_scale = np.where(lj_atoms[i] & lj_atoms[j], lj_scale, 0.0)
    coulomb_scale = scales(coulomb_14_scale) if electrostatics else np.zeros(i.size)
    keep = (lj_scale != 0.0) | (coulomb_scale != 0.0)
    i, j, lj_scale, coulomb_scale = i[keep], j[keep], lj_scale[keep], coulomb_scale[keep]
    d = pair_displacements(cell, positions, i, j)
    distance2 = np.einsum("pk,pk->p", d, d)
    coincident = distance2 == 0.0
    if np.any(coincident & (lj_scale != 0.0)):
        raise ValueError(f"{label} Lennard-Jones pair has zero atom-atom distance")
    if np.any(coincident & (coulomb_scale != 0.0)):
        raise ValueError(f"{label} Coulomb pair has zero atom-atom distance")
    if cutoff is not None:
        inside = distance2 <= cutoff**2
        i, j, d, lj_scale, coulomb_scale = i[inside], j[inside], d[inside], lj_scale[inside], coulomb_scale[inside]
    return NonbondedPairs(i, j, d, lj_scale, coulomb_scale)


def coulomb_energy(
    natoms: int, pairs: NonbondedPairs, charges: np.ndarray, method: str, alpha: float, cutoff: float | None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Coulomb energy, forces and virial of the pairs (plain 1/r or damped shifted force)."""
    use = pairs.coulomb_scale != 0.0
    i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.coulomb_scale[use]
    charge_products = scale * charges[i] * charges[j]
    if method == "dsf":
        assert cutoff is not None  # the providers check this when they are built
        pair_energy, pair_force = coulomb_dsf(d, charge_products, alpha, cutoff)
    else:
        pair_energy, pair_force = coulomb_plain(d, charge_products)
    return reduce_pairs(natoms, i, j, d, pair_energy, pair_force)
```

Note `pair_keys` normalizes the pairs, `select_pairs` assumes candidate pairs have `i < j` (the neighbor list and `np.triu_indices` give that).

- [ ] **Step 4: Move UFF onto it**

In `uff.py`:
- delete `_NonbondedPairs` and add `from gqteaMD.forces.nonbonded import NonbondedPairs, coulomb_energy, excluded_pairs, pair_keys, select_pairs, COULOMB_METHODS, NONBONDED_EXCLUSION_POLICIES` plus `_NonbondedPairs = NonbondedPairs` (and delete the two set constants defined in uff.py, now imported).
- `_nonbonded_pairs` becomes: candidates as today, then `return select_pairs(system.cell, state.positions, i, j, excluded_keys=tables["excluded_keys"], one_four_keys=tables["one_four_keys"], lj_14_scale=self.lj_14_scale, coulomb_14_scale=self.electrostatic_14_scale, electrostatics=self.electrostatics, cutoff=self.cutoff_angstrom, label="UFF")`.
- `_nonbonded_tables` builds `excluded_keys` with `pair_keys(excluded_pairs(self.nonbonded_exclusions, topology.bonded_pairs, ...), natoms)`: careful — today UFF excludes `topology.bonded_pairs` and `topology.angle_pairs` (already pair sets, not angle triples). Keep the UFF logic on its pair sets and use only `pair_keys` for the key arrays:

```python
            excluded: set[tuple[int, int]] = set()
            if self.nonbonded_exclusions in {"exclude_12", "exclude_12_13"}:
                excluded |= set(topology.bonded_pairs)
            if self.nonbonded_exclusions == "exclude_12_13":
                excluded |= set(topology.angle_pairs)
            ...
                "excluded_keys": pair_keys(excluded, natoms),
                "one_four_keys": pair_keys(topology.one_four_pairs, natoms),
```

- `_compute_electrostatics` keeps its signature and early returns; its body after the pair selection becomes `energy, pair_forces, pair_virial = coulomb_energy(system.natoms, pairs, np.asarray(self._topology.charges, dtype=float), self.coulomb, self.dsf_alpha_per_angstrom, self.cutoff_angstrom)`, then adds forces/virial as today and returns `float(energy)`.

- [ ] **Step 5: Run the tests**

Run: `python -m pytest -p no:cacheprovider tests/test_nonbonded.py tests/test_uff.py tests/test_force_regression.py tests/test_dynamics_consistency.py tests/test_cli.py -q`
Expected: all pass (the regression cases unchanged to 1e-12). Then the full suite.

- [ ] **Step 6: Commit**

```bash
git add gqteaMD/forces/topology.py gqteaMD/forces/nonbonded.py gqteaMD/forces/uff.py tests/test_nonbonded.py
git commit -m "forces: shared topology and nonbonded pair modules; UFF uses them (results unchanged)"
```

---

### Task 3: Vectorized bonded geometry; classical angles and a lazily built topology

**Files:**
- Create: `gqteaMD/forces/geometry.py`, `tests/test_geometry.py`, `tests/test_classical_force_field.py`
- Modify: `gqteaMD/forces/classical.py`
- Test: `tests/test_geometry.py`, `tests/test_classical_force_field.py`, `tests/test_classical_force_provider.py` (unchanged), `tests/test_force_regression.py`

**Interfaces:**
- Consumes: `gqteaMD.forces.topology.normalize_pair`, `validate_atom_index`; `gqteaMD.forces.pair_kernels.reduce_pairs`.
- Produces:
  - `gqteaMD.forces.geometry.harmonic_bonds(cell, positions, i, j, k, r0, label="Classical") -> tuple[float, np.ndarray, np.ndarray]` and `harmonic_angles(cell, positions, i, j, k, k_const, theta0, label="Classical") -> tuple[float, np.ndarray, np.ndarray]` (energy eV, forces (N, 3), virial (3, 3)); `j` is the angle's center.
  - `gqteaMD.forces.classical.HarmonicAngle(atom_i, atom_j, atom_k, k_ev_per_rad2, theta0_rad)` (frozen; `atom_j` the center).
  - `gqteaMD.forces.classical.ClassicalTopology` (dataclass, `eq=False`): `bonds: tuple[tuple[int, int], ...]`, `bond_k: np.ndarray`, `bond_r0: np.ndarray`, `angles: tuple[tuple[int, int, int], ...]`, `angle_k: np.ndarray`, `angle_theta0: np.ndarray`, `excluded_keys: np.ndarray`, `one_four_keys: np.ndarray`.
  - `ClassicalForceProvider(..., angles: list[HarmonicAngle] | None = None)` (new keyword after the existing ones); property `topology -> ClassicalTopology | None`; `molecule_bonds()` as below; metadata gains `angle_energy`, `bond_count`, `angle_count`.

- [ ] **Step 1: Failing geometry tests**

`tests/test_geometry.py`:

```python
"""Vectorized harmonic bonds and angles: energy, analytic forces, virial."""

import numpy as np
import pytest
from virial_checks import strain_virial_diagonal

from gqteaMD.core.cell import Cell
from gqteaMD.forces.geometry import harmonic_angles, harmonic_bonds

CELL = Cell(12.0, 12.0, 12.0)
# two bent triatomics; the second straddles the x = 0 / x = 12 face
POSITIONS = np.array([
    [3.00, 4.00, 5.00], [3.95, 4.10, 5.05], [4.20, 5.00, 5.40],
    [11.70, 6.00, 6.00], [0.55, 6.20, 6.10], [0.80, 7.10, 5.70],
])
BOND_I, BOND_J = np.array([0, 1, 3, 4]), np.array([1, 2, 4, 5])
BOND_K, BOND_R0 = np.array([40.0, 35.0, 40.0, 35.0]), np.array([1.0, 1.1, 1.0, 1.1])
ANG_I, ANG_J, ANG_K = np.array([0, 3]), np.array([1, 4]), np.array([2, 5])
ANG_KC, ANG_T0 = np.array([3.0, 4.0]), np.radians([104.5, 109.0])


def _energy(positions, kind):
    if kind == "bonds":
        return harmonic_bonds(CELL, positions, BOND_I, BOND_J, BOND_K, BOND_R0)[0]
    return harmonic_angles(CELL, positions, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0)[0]


@pytest.mark.parametrize("kind", ["bonds", "angles"])
def test_forces_are_minus_the_energy_gradient(kind):
    _e, forces, _w = (harmonic_bonds(CELL, POSITIONS, BOND_I, BOND_J, BOND_K, BOND_R0) if kind == "bonds"
                      else harmonic_angles(CELL, POSITIONS, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0))
    h = 1.0e-6
    numeric = np.zeros_like(POSITIONS)
    for a in range(len(POSITIONS)):
        for axis in range(3):
            plus, minus = POSITIONS.copy(), POSITIONS.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            numeric[a, axis] = -(_energy(plus, kind) - _energy(minus, kind)) / (2 * h)
    np.testing.assert_allclose(forces, numeric, rtol=1e-6, atol=1e-7)


def test_angle_energy_is_half_k_delta_squared():
    positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) + 5.0
    energy, forces, _w = harmonic_angles(CELL, positions, np.array([0]), np.array([1]), np.array([2]),
                                         np.array([2.0]), np.radians([100.0]))
    assert energy == pytest.approx(0.5 * 2.0 * np.radians(10.0) ** 2, rel=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize("kind", ["bonds", "angles"])
def test_virial_matches_the_box_strain_derivative(kind):
    class _Provider:
        def compute(self, system, state):
            class _R:
                pass
            r = _R()
            r.energy = (harmonic_bonds(system.cell, state.positions, BOND_I, BOND_J, BOND_K, BOND_R0)[0] if kind == "bonds"
                        else harmonic_angles(system.cell, state.positions, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0)[0])
            return r

    from gqteaMD.core.state import State, System

    system = System(["A"] * 6, np.ones(6), CELL)
    state = State(POSITIONS, np.zeros_like(POSITIONS), np.zeros_like(POSITIONS))
    virial = (harmonic_bonds(CELL, POSITIONS, BOND_I, BOND_J, BOND_K, BOND_R0) if kind == "bonds"
              else harmonic_angles(CELL, POSITIONS, ANG_I, ANG_J, ANG_K, ANG_KC, ANG_T0))[2]
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(_Provider(), system, state), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def test_empty_term_lists_give_zero():
    none = np.array([], dtype=int)
    for energy, forces, virial in (harmonic_bonds(CELL, POSITIONS, none, none, np.array([]), np.array([])),
                                   harmonic_angles(CELL, POSITIONS, none, none, none, np.array([]), np.array([]))):
        assert energy == 0.0 and not forces.any() and not virial.any()


def test_coincident_atoms_are_an_error():
    positions = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="Classical bond has zero atom-atom distance"):
        harmonic_bonds(CELL, positions, np.array([0]), np.array([1]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="Classical angle has zero atom-atom distance"):
        harmonic_angles(CELL, positions, np.array([2]), np.array([0]), np.array([1]), np.array([1.0]), np.array([1.0]))
```

Run: FAIL with `ModuleNotFoundError: No module named 'gqteaMD.forces.geometry'`.

- [ ] **Step 2: Write `gqteaMD/forces/geometry.py`**

```python
"""Vectorized bonded terms over arrays of terms: energy, forces and virial.

Every vector is the minimum-image one, so a molecule split across a box face is handled. The
virial of a term is sum_a (x_a - x_ref) (x) F_a over its atoms (its forces sum to zero, so the
reference atom does not matter); summed over the terms it is the bonded part of the virial
(same convention as pair_kernels.reduce_pairs: sum d (x) f)."""

from __future__ import annotations

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.forces.pair_kernels import reduce_pairs

MINIMUM_SIN_ANGLE = 1.0e-8


def _scatter(natoms: int, atoms: np.ndarray, term_forces: np.ndarray) -> np.ndarray:
    """Sum per-term forces (m, 3) onto their atoms."""
    forces = np.zeros((natoms, 3))
    for axis in range(3):
        forces[:, axis] = np.bincount(atoms, term_forces[:, axis], natoms)
    return forces


def harmonic_bonds(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, r0: np.ndarray,
    label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum 1/2 k (r - r0)^2 over the bonds (i, j)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    d = cell.minimum_image_displacement(positions[i] - positions[j])
    distance = np.sqrt(np.einsum("pk,pk->p", d, d))
    if np.any(distance == 0.0):
        raise ValueError(f"{label} bond has zero atom-atom distance")
    extension = distance - r0
    energy = 0.5 * k * extension * extension
    force = (-k * extension / distance)[:, None] * d
    return reduce_pairs(natoms, i, j, d, energy, force)


def harmonic_angles(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray,
    k_const: np.ndarray, theta0: np.ndarray, label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum 1/2 k (theta - theta0)^2 over the angles i-j-k (j the center)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    u = cell.minimum_image_displacement(positions[i] - positions[j])
    v = cell.minimum_image_displacement(positions[k] - positions[j])
    norm_u = np.sqrt(np.einsum("pk,pk->p", u, u))
    norm_v = np.sqrt(np.einsum("pk,pk->p", v, v))
    if np.any(norm_u == 0.0) or np.any(norm_v == 0.0):
        raise ValueError(f"{label} angle has zero atom-atom distance")
    cosine = np.clip(np.einsum("pk,pk->p", u, v) / (norm_u * norm_v), -1.0, 1.0)
    theta = np.arccos(cosine)
    sine = np.maximum(np.sqrt(np.maximum(1.0 - cosine * cosine, 0.0)), MINIMUM_SIN_ANGLE)
    delta = theta - theta0
    energy = 0.5 * k_const * delta * delta
    prefactor = (k_const * delta / sine)[:, None]
    force_i = prefactor * (v / (norm_u * norm_v)[:, None] - cosine[:, None] * u / (norm_u * norm_u)[:, None])
    force_k = prefactor * (u / (norm_u * norm_v)[:, None] - cosine[:, None] * v / (norm_v * norm_v)[:, None])
    force_j = -force_i - force_k
    forces = _scatter(natoms, i, force_i) + _scatter(natoms, j, force_j) + _scatter(natoms, k, force_k)
    virial = u.T @ force_i + v.T @ force_k
    return float(np.sum(energy)), forces, virial
```

Run the geometry tests: PASS.

- [ ] **Step 3: Failing classical tests (angles, lazy topology, molecule bonds)**

`tests/test_classical_force_field.py` (this file grows in Tasks 4 and 5):

```python
"""The classical force field: angles, charges, exclusions and 1-4 scaling, type tables."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicAngle, HarmonicBond, LennardJonesType

WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])


def _state(positions):
    positions = np.asarray(positions, dtype=float)
    return State(positions, np.zeros_like(positions), np.zeros_like(positions))


def _numeric_forces(provider, system, state, h=1.0e-6):
    forces = np.zeros_like(state.positions)
    for a in range(system.natoms):
        for axis in range(3):
            plus, minus = state.positions.copy(), state.positions.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            e_plus = provider.compute(system, state.with_updates(positions=plus)).energy
            e_minus = provider.compute(system, state.with_updates(positions=minus)).energy
            forces[a, axis] = -(e_plus - e_minus) / (2 * h)
    return forces


def _two_waters(shift=(3.1, 0.4, 0.3), cell=20.0, origin=(19.6, 5.0, 5.0)):
    """Two flexible waters, the first straddling the x face of the box, slightly distorted."""
    first = WATER * np.array([1.03, 0.98, 1.0]) + np.array(origin)
    second = WATER @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + np.array(origin) + np.array(shift)
    positions = np.vstack([first, second]) % cell
    symbols = ["O", "H", "H", "O", "H", "H"]
    system = System(symbols, np.array([15.999, 1.008, 1.008] * 2), Cell(cell, cell, cell))
    return system, _state(positions)


def _water_bonds_and_angles():
    bonds = [HarmonicBond(o, o + h, 48.0, 0.9572) for o in (0, 3) for h in (1, 2)]
    angles = [HarmonicAngle(o + 1, o, o + 2, 4.3, np.radians(104.52)) for o in (0, 3)]
    return bonds, angles


def test_angle_forces_match_finite_differences_across_the_box_face():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    result = provider.compute(system, state)
    assert result.metadata["angle_energy"] > 0.0
    assert result.metadata["bond_count"] == 4 and result.metadata["angle_count"] == 2
    np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-7)


def test_topology_is_built_on_the_first_force_call():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.topology is None
    provider.compute(system, state)
    assert provider.topology.bonds == ((0, 1), (0, 2), (3, 4), (3, 5))
    assert provider.topology.angles == ((1, 0, 2), (4, 3, 5))


def test_molecule_bonds_with_explicit_bonds_need_no_force_call():
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.molecule_bonds() == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_angle_parameters_are_checked():
    with pytest.raises(ValueError, match="Classical angle force constants must be non-negative"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 2, -1.0, 1.0)])
    with pytest.raises(ValueError, match="Classical angle atoms must be distinct"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 0, 1.0, 1.0)])
```

Run: FAIL with `ImportError: cannot import name 'HarmonicAngle'`.

- [ ] **Step 4: Implement in `classical.py`**

- Add `HarmonicAngle` (frozen dataclass: `atom_i: int`, `atom_j: int`, `atom_k: int`, `k_ev_per_rad2: float`, `theta0_rad: float`; docstring "One harmonic angle i-j-k, j the center: 1/2 k (theta - theta0)^2.") and `ClassicalTopology` (`@dataclass(frozen=True, eq=False)`, fields from the Interfaces block, docstring "Bonded terms in internal units and nonbonded pair keys, built on the first force call.").
- Constructor: new keyword `angles: list[HarmonicAngle] | None = None` stored as `self.angles`; validate each angle at construction: indices distinct (`"Classical angle atoms must be distinct"`), `k_ev_per_rad2 >= 0` (`"Classical angle force constants must be non-negative"`), `0 < theta0_rad <= pi` (`"Classical angle theta0 must be within (0, 180] degrees"`). `self._topology: ClassicalTopology | None = None`. Remove `self._bonded_pairs`/`self._bonded_keys` (their job moves to the topology).
- `topology` property returns `self._topology`.
- `_build_topology(system, state) -> ClassicalTopology`: validates the explicit bonds exactly as `_compute_bonds` does today (same messages, in the same order: index range via `_validate_atom_index`, self-bond, `k < 0`, `r0 <= 0`), validates angle indices with `_validate_atom_index`, then
  - `bonds = tuple((b.atom_i, b.atom_j) for b in self.bonds)`, `bond_k`/`bond_r0` arrays;
  - `angles = tuple((a.atom_i, a.atom_j, a.atom_k) for a in self.angles)`, `angle_k`/`angle_theta0` arrays;
  - legacy exclusions: `excluded_keys = pair_keys(bonds, natoms) if self.exclude_bonded else np.array([], dtype=np.int64)`, `one_four_keys = np.array([], dtype=np.int64)`.
- `compute`: after the atom-count and cutoff checks, `if self._topology is None: self._topology = self._build_topology(system, state)`; bonds via `harmonic_bonds(system.cell, state.positions, i, j, topology.bond_k, topology.bond_r0)` (i, j arrays from `topology.bonds`; cache them on the topology build as private arrays `self._bond_index`, `self._angle_index` or compute with `np.array(topology.bonds, dtype=int).reshape(-1, 2)`); angles via `harmonic_angles`; add forces and virials. `_compute_lennard_jones` uses `topology.excluded_keys` in place of `self._bonded_keys` (the `exclude_bonded and size` test becomes `topology.excluded_keys.size`). Delete `_compute_bonds`.
- Energy = bond + angle + LJ + tail; metadata adds `"angle_energy"`, `"bond_count"`, `"angle_count"`.
- `molecule_bonds()`: `if self._topology is not None: return list(self._topology.bonds)`; else `return [(b.atom_i, b.atom_j) for b in self.bonds]` (Task 5 adds the detect case).

- [ ] **Step 5: Run the tests**

Run: `python -m pytest -p no:cacheprovider tests/test_geometry.py tests/test_classical_force_field.py tests/test_classical_force_provider.py tests/test_force_regression.py tests/test_barostat.py tests/test_pressure.py -q` — all pass (legacy results unchanged to 1e-12). Then the full suite.

- [ ] **Step 6: Commit**

```bash
git add gqteaMD/forces/geometry.py gqteaMD/forces/classical.py tests/test_geometry.py tests/test_classical_force_field.py
git commit -m "classical: vectorized bonds, harmonic angles, topology built on the first force call"
```

---

### Task 4: Classical nonbonded force-field mode: exclusions, 1-4 scaling, charges, Coulomb, combining rule

**Files:**
- Modify: `gqteaMD/forces/classical.py`
- Test: `tests/test_classical_force_field.py`, `tests/test_force_regression.py`

**Interfaces:**
- Consumes: `select_pairs`, `pair_keys`, `excluded_pairs`, `one_four_pairs`, `coulomb_energy`, `COULOMB_METHODS`, `NONBONDED_EXCLUSION_POLICIES` (Task 2); `generate_angles`, `generate_torsions` (Task 2); `ClassicalTopology` (Task 3).
- Produces: `ClassicalForceProvider(..., charges: list[float] | None = None, coulomb: str = "plain", dsf_alpha_per_angstrom: float = 0.2, combining_rule: str = "lorentz-berthelot", nonbonded_exclusions: str | None = None, lj_14_scale: float = 0.5, electrostatic_14_scale: float = 0.5)`; `COMBINING_RULES = {"lorentz-berthelot", "geometric"}` in classical.py; metadata adds `electrostatic_energy`, `coulomb`, `combining_rule`, `nonbonded_exclusions` (the string `"legacy"` when None).

`nonbonded_exclusions=None` is the legacy mode: exclusions from `exclude_bonded` (1-2 only or none), no 1-4 scaling. A string selects force-field mode: exclusions by that policy over the full bond graph (1-3 pairs from `generate_angles(natoms, bonds, label="Classical")`, whether or not angle terms exist), 1-4 pairs from `generate_torsions(natoms, bonds, label="Classical")`, scaled by the two 1-4 scales; `exclude_bonded` is ignored. Electrostatics is on exactly when `charges` is given.

- [ ] **Step 1: Failing tests**

Append to `tests/test_classical_force_field.py`:

```python
from gqteaMD.forces.pair_kernels import coulomb_dsf, coulomb_plain, lennard_jones_12_6

TIP3P_CHARGES = [-0.834, 0.417, 0.417] * 2
TIP3P_LJ = {"OW": LennardJonesType(0.0066, 3.1507)}


def _chain_provider(**options):
    """A 5-atom chain 0-1-2-3-4 with LJ on every atom and charges."""
    types = ["A", "B", "A", "B", "A"]
    bonds = [HarmonicBond(k, k + 1, 10.0, 1.5) for k in range(4)]
    lj = {"A": LennardJonesType(0.01, 2.0), "B": LennardJonesType(0.02, 3.0)}
    return ClassicalForceProvider(types, bonds, lj, charges=[0.3, -0.2, 0.1, -0.4, 0.2], **options)


def _chain_state():
    return _state([[1.0 + 1.5 * k, 2.0 + 0.4 * (k % 2), 3.0 + 0.1 * k] for k in range(5)])


def test_force_field_mode_excludes_12_13_and_scales_14():
    """Only (0,3), (1,4) [1-4, scaled] and (0,4) [full] interact; LB mixing."""
    system = System(["X"] * 5, np.ones(5), Cell(30.0, 30.0, 30.0))
    state = _chain_state()
    provider = _chain_provider(nonbonded_exclusions="exclude_12_13", lj_14_scale=0.5, electrostatic_14_scale=0.25)
    result = provider.compute(system, state)
    eps = {"A": 0.01, "B": 0.02}
    sig = {"A": 2.0, "B": 3.0}
    types, q = ["A", "B", "A", "B", "A"], [0.3, -0.2, 0.1, -0.4, 0.2]
    lj_expected = coulomb_expected = 0.0
    for (a, b), (lj_scale, q_scale) in {(0, 3): (0.5, 0.25), (1, 4): (0.5, 0.25), (0, 4): (1.0, 1.0)}.items():
        d = (state.positions[a] - state.positions[b])[None, :]
        e_lj, _ = lennard_jones_12_6(d, np.array([np.sqrt(eps[types[a]] * eps[types[b]])]),
                                     np.array([0.5 * (sig[types[a]] + sig[types[b]])]))
        e_q, _ = coulomb_plain(d, np.array([q[a] * q[b]]))
        lj_expected += lj_scale * float(e_lj[0])
        coulomb_expected += q_scale * float(e_q[0])
    assert result.metadata["lennard_jones_energy"] == pytest.approx(lj_expected, rel=1e-12)
    assert result.metadata["electrostatic_energy"] == pytest.approx(coulomb_expected, rel=1e-12)
    assert result.metadata["nonbonded_exclusions"] == "exclude_12_13"


def test_geometric_combining_rule():
    system = System(["X"] * 5, np.ones(5), Cell(30.0, 30.0, 30.0))
    state = _chain_state()
    lb = _chain_provider(nonbonded_exclusions="none", lj_14_scale=1.0, electrostatic_14_scale=1.0)
    geo = _chain_provider(nonbonded_exclusions="none", lj_14_scale=1.0, electrostatic_14_scale=1.0,
                          combining_rule="geometric")
    types = ["A", "B", "A", "B", "A"]
    expected = 0.0  # only mixed A-B pairs differ between the two rules
    for a in range(5):
        for b in range(a + 1, 5):
            if types[a] == types[b]:
                continue
            d = (state.positions[a] - state.positions[b])[None, :]
            e_lb, _ = lennard_jones_12_6(d, np.array([np.sqrt(0.01 * 0.02)]), np.array([2.5]))
            e_geo, _ = lennard_jones_12_6(d, np.array([np.sqrt(0.01 * 0.02)]), np.array([np.sqrt(6.0)]))
            expected += float(e_geo[0] - e_lb[0])
    difference = geo.compute(system, state).metadata["lennard_jones_energy"] - lb.compute(system, state).metadata["lennard_jones_energy"]
    assert difference == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("coulomb", ["plain", "dsf"])
def test_water_dimer_forces_match_finite_differences(coulomb):
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, TIP3P_LJ, angles=angles, charges=TIP3P_CHARGES,
                                      coulomb=coulomb, cutoff_angstrom=9.0, nonbonded_exclusions="exclude_12_13")
    result = provider.compute(system, state)
    assert result.metadata["electrostatic_energy"] != 0.0
    np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-6)


def test_dsf_matches_the_kernel_for_the_intermolecular_pairs():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles, charges=TIP3P_CHARGES,
                                      coulomb="dsf", dsf_alpha_per_angstrom=0.2, cutoff_angstrom=9.0,
                                      nonbonded_exclusions="exclude_12_13")
    expected = 0.0
    for a in range(3):
        for b in range(3, 6):
            d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])[None, :]
            e, _ = coulomb_dsf(d, np.array([TIP3P_CHARGES[a] * TIP3P_CHARGES[b]]), 0.2, 9.0)
            expected += float(e[0])
    assert provider.compute(system, state).metadata["electrostatic_energy"] == pytest.approx(expected, rel=1e-12)


def _water_box(n_side=4, spacing=3.1, seed=3):
    """n_side^3 randomly oriented waters on a grid (periodic)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for a in range(n_side):
        for b in range(n_side):
            for c in range(n_side):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append((np.array([a, b, c]) + 0.5) * spacing + (WATER - WATER.mean(axis=0)) @ q.T)
    box = n_side * spacing
    positions = np.concatenate(blocks) % box
    n = n_side**3
    system = System(["O", "H", "H"] * n, np.array([15.999, 1.008, 1.008] * n), Cell(box, box, box))
    bonds = [HarmonicBond(3 * m, 3 * m + h, 48.0, 0.9572) for m in range(n) for h in (1, 2)]
    angles = [HarmonicAngle(3 * m + 1, 3 * m, 3 * m + 2, 4.3, np.radians(104.52)) for m in range(n)]
    return system, _state(positions), bonds, angles, n


def test_force_field_virial_matches_the_box_strain_derivative():
    from virial_checks import strain_virial_diagonal

    system, state, bonds, angles, n = _water_box()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, angles=angles,
                                      charges=[-0.834, 0.417, 0.417] * n, coulomb="dsf", cutoff_angstrom=6.0,
                                      nonbonded_exclusions="exclude_12_13")
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(virial, virial.T, atol=1e-10)


def test_nonbonded_options_are_checked():
    with pytest.raises(ValueError, match='Classical coulomb = "dsf" requires cutoff_angstrom'):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="dsf")
    with pytest.raises(ValueError, match="Classical coulomb must be one of"):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="ewald")
    with pytest.raises(ValueError, match="Classical combining_rule must be one of"):
        ClassicalForceProvider(["A"], [], {}, combining_rule="waldman")
    with pytest.raises(ValueError, match="nonbonded_exclusions must be one of"):
        ClassicalForceProvider(["A"], [], {}, nonbonded_exclusions="all")
    with pytest.raises(ValueError, match="Classical lj_14_scale must be non-negative"):
        ClassicalForceProvider(["A"], [], {}, nonbonded_exclusions="none", lj_14_scale=-1.0)
    with pytest.raises(ValueError, match="Classical charges length must match the number of atoms"):
        ClassicalForceProvider(["A", "A"], [], {}, charges=[0.1])
    with pytest.raises(ValueError, match="Classical dsf_alpha_per_angstrom must be non-negative"):
        ClassicalForceProvider(["A"], [], {}, charges=[0.0], coulomb="dsf", cutoff_angstrom=5.0, dsf_alpha_per_angstrom=-0.1)
```

Run: FAIL (`TypeError: ... unexpected keyword argument 'charges'`).

- [ ] **Step 2: Implement**

In `classical.py`:
- Constructor keywords from the Interfaces block; store them (`self.coulomb = str(coulomb).strip().lower()`, `self.combining_rule = str(combining_rule).strip().lower()`, `self.charges = None if charges is None else np.array(charges, dtype=float)`, `self.electrostatics = charges is not None`). Checks with the messages of the tests (charges length is checked against `len(atom_types)`; `nonbonded_exclusions` is checked against `NONBONDED_EXCLUSION_POLICIES` with the message `f"Classical nonbonded_exclusions must be one of {sorted(NONBONDED_EXCLUSION_POLICIES)}"`; the two 1-4 scales `>= 0`).
- Per-atom sigma for LJ: unchanged arrays; the pair sigma is `0.5 * (s_i + s_j)` for Lorentz-Berthelot, `np.sqrt(s_i * s_j)` for geometric; epsilon is `sqrt(e_i e_j)` for both. The tail tables use the same rule (`self._tail_sigma = 0.5 * np.add.outer(...)` or `np.sqrt(np.outer(...))`).
- `_build_topology`: in force-field mode, `all_bonds = list(bonds)`, `angle_pairs = generate_angles(natoms, all_bonds, label="Classical")`, `excluded_keys = pair_keys(excluded_pairs(self.nonbonded_exclusions, all_bonds, angle_pairs), natoms)`, `one_four_keys = pair_keys(one_four_pairs(generate_torsions(natoms, all_bonds, label="Classical")), natoms)`. Legacy as in Task 3.
- Replace the LJ pair selection with one shared selection per call:

```python
    def _nonbonded_pairs(self, system, state, topology):
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(system.natoms, k=1)
        legacy = self.nonbonded_exclusions is None
        return select_pairs(
            system.cell, state.positions, i, j,
            excluded_keys=topology.excluded_keys, one_four_keys=topology.one_four_keys,
            lj_14_scale=1.0 if legacy else self.lj_14_scale,
            coulomb_14_scale=1.0 if legacy else self.electrostatic_14_scale,
            electrostatics=self.electrostatics, cutoff=self.cutoff_angstrom, label="Classical",
            lj_atoms=self._has_lj,
        )
```

  `_compute_lennard_jones(system, state, forces, virial, pairs)` uses `use = pairs.lj_scale != 0.0`, the combining rule, and `reduce_pairs(natoms, i, j, d, scale * pair_energy, scale[:, None] * pair_force)`. Electrostatics: `coulomb_energy(system.natoms, pairs, self.charges, self.coulomb, self.dsf_alpha_per_angstrom, self.cutoff_angstrom)` when `self.electrostatics`, else 0.0.
- Legacy note: in legacy mode a pair is LJ-only (electrostatics is off without charges); `lj_atoms` drops LJ-less atoms exactly as the old `keep` mask, so the regression baseline holds.
- Metadata from the Interfaces block.

- [ ] **Step 3: Run the tests**

Run: `python -m pytest -p no:cacheprovider tests/test_classical_force_field.py tests/test_classical_force_provider.py tests/test_force_regression.py -q`, then the full suite. All pass.

- [ ] **Step 4: Commit**

```bash
git add gqteaMD/forces/classical.py tests/test_classical_force_field.py
git commit -m "classical: charges with plain/DSF Coulomb, 1-2/1-3 exclusions, 1-4 scaling, combining rule"
```

---

### Task 5: Type tables and bond detection in the provider

**Files:**
- Modify: `gqteaMD/forces/classical.py`
- Test: `tests/test_classical_force_field.py`

**Interfaces:**
- Consumes: `detect_bonds`, `generate_angles`, `normalize_pair` (Task 2); `ClassicalTopology` (Task 3).
- Produces:
  - `gqteaMD.forces.classical.ClassicalTypeTables` (frozen dataclass): `bond_types: dict[tuple[str, str], tuple[float, float]]` (k eV/A^2, r0 A) defaulting to `{}`; `angle_types: dict[tuple[str, str, str], tuple[float, float]] | None = None` (k eV/rad^2, theta0 rad; `None` means no angle term). Keys may be given in either direction; methods `bond(type_a, type_b) -> tuple[float, float] | None` and `angle(type_a, type_b, type_c) -> tuple[float, float] | None` look up the key and its reverse.
  - `ClassicalForceProvider(..., bond_pairs: list[tuple[int, int]] | None = None, detect_bonds: bool = False, bond_detection_scale: float = 1.2, type_tables: ClassicalTypeTables | None = None)`, stored as public attributes `bond_pairs`, `detect_bonds`, `bond_detection_scale`, `type_tables` (an empty `ClassicalTypeTables()` when None). The Task 4 options are public attributes too: `charges` (ndarray or None), `coulomb`, `dsf_alpha_per_angstrom`, `combining_rule`, `nonbonded_exclusions`, `lj_14_scale`, `electrostatic_14_scale` (Task 6's tests read them).
  - `molecule_bonds()` raises `ValueError("The classical topology is built on the first force call")` when `detect_bonds` is on and no force call has happened yet.

Topology rules (in `_build_topology`):
1. Bonds = the explicit `bonds` (own parameters), then `bond_pairs`, or the detected pairs when `detect_bonds` (`detect_bonds(system, state, self.bond_detection_scale, label="Classical")`). A bond from `bond_pairs` or detection takes `type_tables.bond(...)`; none found: `ValueError(f"Classical bond_types has no entry for {ta}-{tb} (needed by atoms {i}-{j})")`. A pair listed twice (in either order, across both lists): `ValueError(f"Classical bond {i}-{j} is listed twice")`.
2. Angles = the explicit `angles`, plus, when `type_tables.angle_types is not None`, every angle of `generate_angles(natoms, all_bonds, label="Classical")` with `type_tables.angle(...)`; none found: `ValueError(f"Classical angle_types has no entry for {ta}-{tb}-{tc} (needed by atoms {i}-{j}-{k})")`. Explicit `angles` together with `angle_types`: `ValueError("Classical angles and angle_types cannot be combined")` at construction.
3. Construction checks: `bond_detection_scale > 0` (`"Classical bond_detection_scale must be positive"`); `detect_bonds` with `bonds` or `bond_pairs`: `ValueError("Classical detect_bonds cannot be combined with a bonds list")`; table values: `k >= 0`, `r0 > 0`, `0 < theta0 <= pi` with the messages `"Classical bond_types force constants must be non-negative"`, `"Classical bond_types r0 must be positive"`, `"Classical angle_types force constants must be non-negative"`, `"Classical angle_types theta0 must be within (0, 180] degrees"`.

- [ ] **Step 1: Failing tests**

Append to `tests/test_classical_force_field.py`:

```python
from gqteaMD.forces.classical import ClassicalTypeTables

TABLES = ClassicalTypeTables(
    bond_types={("HW", "OW"): (48.0, 0.9572)},
    angle_types={("HW", "OW", "HW"): (4.3, np.radians(104.52))},
)


def test_type_tables_give_the_same_forces_as_explicit_terms():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    types = ["OW", "HW", "HW"] * 2
    explicit = ClassicalForceProvider(types, bonds, TIP3P_LJ, angles=angles, charges=TIP3P_CHARGES,
                                      nonbonded_exclusions="exclude_12_13").compute(system, state)
    detected_provider = ClassicalForceProvider(types, [], TIP3P_LJ, detect_bonds=True, type_tables=TABLES,
                                               charges=TIP3P_CHARGES, nonbonded_exclusions="exclude_12_13")
    detected = detected_provider.compute(system, state)
    assert detected.energy == pytest.approx(explicit.energy, rel=1e-12)
    np.testing.assert_allclose(detected.forces, explicit.forces, rtol=1e-12, atol=1e-12)
    assert sorted(detected_provider.molecule_bonds()) == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_bond_pairs_take_the_reverse_key():
    system, state = _two_waters()
    tables = ClassicalTypeTables(bond_types={("OW", "HW"): (48.0, 0.9572)})
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, bond_pairs=[(1, 0), (0, 2), (3, 4), (5, 3)],
                                      type_tables=tables)
    assert provider.compute(system, state).metadata["bond_count"] == 4


def test_missing_type_entries_name_the_key_and_the_atoms():
    system, state = _two_waters()
    no_angle = ClassicalTypeTables(bond_types=TABLES.bond_types, angle_types={})
    with pytest.raises(ValueError, match=r"Classical angle_types has no entry for HW-OW-HW \(needed by atoms 1-0-2\)"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, detect_bonds=True, type_tables=no_angle).compute(system, state)
    with pytest.raises(ValueError, match=r"Classical bond_types has no entry for OW-HW \(needed by atoms 0-1\)"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, detect_bonds=True,
                               type_tables=ClassicalTypeTables()).compute(system, state)


def test_molecule_bonds_wait_for_detection():
    provider = ClassicalForceProvider(["OW", "HW", "HW"], [], {}, detect_bonds=True, type_tables=TABLES)
    with pytest.raises(ValueError, match="The classical topology is built on the first force call"):
        provider.molecule_bonds()


def test_topology_options_are_checked():
    bonds, angles = _water_bonds_and_angles()
    with pytest.raises(ValueError, match="Classical detect_bonds cannot be combined with a bonds list"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, detect_bonds=True)
    with pytest.raises(ValueError, match="Classical angles and angle_types cannot be combined"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles, type_tables=TABLES)
    with pytest.raises(ValueError, match="Classical bond 0-1 is listed twice"):
        system, state = _two_waters()
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, bond_pairs=[(1, 0)],
                               type_tables=TABLES).compute(system, state)
    with pytest.raises(ValueError, match="Classical bond_types force constants must be non-negative"):
        ClassicalForceProvider(["OW"], [], {}, type_tables=ClassicalTypeTables(bond_types={("OW", "HW"): (-1.0, 1.0)}))
```

Run: FAIL (`ImportError: cannot import name 'ClassicalTypeTables'`).

- [ ] **Step 2: Implement** `ClassicalTypeTables` and the rules above in `classical.py`; the detected bond order is the order `detect_bonds` returns (atom pairs `(i, j)` with `i < j`). Keep the explicit-bond validation of Task 3. `molecule_bonds()` without a topology: explicit bonds then `bond_pairs`, or the error when `detect_bonds`.

- [ ] **Step 3: Run the tests** — `tests/test_classical_force_field.py`, `tests/test_classical_force_provider.py`, `tests/test_force_regression.py`, then the full suite. All pass.

- [ ] **Step 4: Commit**

```bash
git add gqteaMD/forces/classical.py tests/test_classical_force_field.py
git commit -m "classical: bond and angle parameters by atom type; bonds detected from the geometry"
```

---

### Task 6: TOML schema: `classical_params.py`, units, compatibility rule

**Files:**
- Create: `gqteaMD/forces/classical_params.py`, `tests/test_classical_params.py`
- Modify: `gqteaMD/config.py` (add `config_bool`), `gqteaMD/cli.py:745-757` (`_config_bool` becomes an alias), `gqteaMD/cli.py:765-804` (`_build_classical_force_provider`)
- Test: `tests/test_classical_params.py`, `tests/test_classical_force_provider.py::test_toml_classical_neighbor_list_keys` (unchanged), `tests/test_force_regression.py`

**Interfaces:**
- Consumes: `ClassicalForceProvider`, `ClassicalTypeTables`, `HarmonicBond`, `LennardJonesType` (Tasks 3-5); `KCAL_PER_MOL_TO_EV`, `KJ_PER_MOL_TO_EV` (Task 1).
- Produces: `gqteaMD.forces.classical_params.build_classical_provider(provider_config: dict, symbols: list[str]) -> ClassicalForceProvider`; `ENERGY_UNITS`, `FORCE_FIELD_KEYS`; `gqteaMD.config.config_bool(value) -> bool` (the body of today's `cli._config_bool`); `cli._config_bool = config_bool`; `cli._build_classical_force_provider(config, symbols)` returns `build_classical_provider(config["force_provider"], symbols)`.

Parsing rules (spec, "TOML schema"; D1 part):
- `energy_unit`: `"eV"`, `"kcal/mol"`, `"kJ/mol"` (case-insensitive); otherwise `ValueError('Classical energy_unit must be "eV", "kcal/mol" or "kJ/mol"')`.
- `dihedral_types`, `improper_types` or `missing_dihedrals` present: `ValueError(f"Classical {key} is not supported yet: dihedrals and impropers come in a later version")`.
- Force-field mode = any key of `FORCE_FIELD_KEYS = ("angle_types", "dihedral_types", "improper_types", "charges", "type_charges", "nonbonded_exclusions", "lj_14_scale", "electrostatic_14_scale")`; then `exclude_bonded` present: `ValueError("Classical exclude_bonded is the old switch: with force-field keys use nonbonded_exclusions")`; `nonbonded_exclusions` default `"exclude_12_13"`, scales default 0.5. Legacy mode passes `nonbonded_exclusions=None` and `exclude_bonded` (default true, read with `config_bool`).
- `atom_types`: absent -> the element symbols; a list -> as given; `{ repeat = [...] }` -> the pattern repeated, which must divide N (`ValueError(f"Classical atom_types repeat of {m} types does not divide the {n} atoms")`); anything else -> `ValueError("Classical atom_types must be a list or { repeat = [...] }")`.
- `bonds` entries: `atoms` (exactly two, else today's message `"Classical bonds must list exactly two atom indices"`). Force constant from `k` (in `energy_unit`) or `k_ev_per_angstrom2` (eV); length from `r0` or `r0_angstrom`; both spellings of one parameter: `ValueError(f"Classical bond {i}-{j}: give k or k_ev_per_angstrom2, not both")` (and the r0 analogue `"give r0 or r0_angstrom, not both"`); only one of force constant and length: `ValueError(f"Classical bond {i}-{j} needs both a force constant and r0, or neither (then bond_types)")`; neither -> a `bond_pairs` entry.
- `detect_bonds` (bool via `config_bool`), `bond_detection_scale` (float).
- `bond_types."A-B"`: key split on `-` must give 2 names (`ValueError(f'Classical bond_types key "{key}" must name two atom types joined by "-"')`); value `k` or `k_ev_per_angstrom2`, `r0` or `r0_angstrom` (both required: `ValueError(f'Classical bond_types."{key}" needs k and r0')`); a key given in both directions: `ValueError(f"Classical bond_types has both {a}-{b} and {b}-{a}")`.
- `angle_types."A-B-C"`: 3 names; `k` (energy/rad^2 in `energy_unit`) and `theta0` (degrees, converted with `math.radians`) required (`ValueError(f'Classical angle_types."{key}" needs k and theta0')`); both directions: analogous error. Absent table -> `angle_types=None`.
- `lennard_jones.<type>`: `epsilon` (in `energy_unit`) or `epsilon_ev`, not both (`ValueError(f"Classical lennard_jones.{t}: give epsilon or epsilon_ev, not both")`); `sigma_angstrom` required.
- `charges` (per-atom list, length N: `"Classical charges length must match the number of atoms"`) or `type_charges` (every type present needs a charge: `ValueError(f"Classical type_charges has no charge for atom type {t}")`); both: `ValueError("Classical charges and type_charges cannot both be given")`. A total charge with `abs(total) > 1e-6` prints `Note: the classical charges sum to {total:+.6f} e, not zero` on stderr.
- Passed through: `cutoff_angstrom`, `use_neighbor_list`, `neighbor_skin_angstrom`, `tail_correction` (as today), `coulomb`, `dsf_alpha_per_angstrom`, `combining_rule`, `lj_14_scale`, `electrostatic_14_scale`.

- [ ] **Step 1: Failing tests**

`tests/test_classical_params.py`:

```python
"""The classical [force_provider] TOML table: units, type tables, the compatibility rule."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.units import KCAL_PER_MOL_TO_EV, KJ_PER_MOL_TO_EV
from gqteaMD.forces.classical_params import build_classical_provider

WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])
SYMBOLS = ["O", "H", "H"] * 2


def _system_state():
    second = WATER @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + [3.1, 0.4, 0.3]
    positions = np.vstack([WATER * [1.03, 0.98, 1.0], second]) + 5.0
    system = System(SYMBOLS, np.array([15.999, 1.008, 1.008] * 2), Cell(20.0, 20.0, 20.0))
    return system, State(positions, np.zeros_like(positions), np.zeros_like(positions))


def _tip3p(unit="kcal/mol", factor=1.0):
    """Flexible TIP3P in the given unit: factor converts kcal/mol values into that unit."""
    return {
        "type": "classical", "energy_unit": unit, "atom_types": {"repeat": ["OW", "HW", "HW"]},
        "detect_bonds": True, "type_charges": {"OW": -0.834, "HW": 0.417},
        "lennard_jones": {"OW": {"epsilon": 0.1521 * factor, "sigma_angstrom": 3.1507}},
        "bond_types": {"OW-HW": {"k": 1106.0 * factor, "r0": 0.9572}},
        "angle_types": {"HW-OW-HW": {"k": 200.0 * factor, "theta0": 104.52}},
    }


def test_energy_units_give_the_same_forces():
    system, state = _system_state()
    results = [
        build_classical_provider(_tip3p("kcal/mol"), SYMBOLS).compute(system, state),
        build_classical_provider(_tip3p("kJ/mol", 4.184), SYMBOLS).compute(system, state),
        build_classical_provider(_tip3p("eV", KCAL_PER_MOL_TO_EV), SYMBOLS).compute(system, state),
    ]
    for other in results[1:]:
        assert other.energy == pytest.approx(results[0].energy, rel=1e-12)
        np.testing.assert_allclose(other.forces, results[0].forces, rtol=1e-11, atol=1e-12)


def test_tip3p_table_reads_to_internal_units():
    provider = build_classical_provider(_tip3p(), SYMBOLS)
    assert provider.atom_types == ["OW", "HW", "HW"] * 2
    assert provider.nonbonded_exclusions == "exclude_12_13"
    assert provider.lj_14_scale == 0.5 and provider.electrostatic_14_scale == 0.5
    k, r0 = provider.type_tables.bond("HW", "OW")
    assert k == pytest.approx(1106.0 * KCAL_PER_MOL_TO_EV) and r0 == 0.9572
    k, theta0 = provider.type_tables.angle("HW", "OW", "HW")
    assert k == pytest.approx(200.0 * KCAL_PER_MOL_TO_EV) and theta0 == pytest.approx(np.radians(104.52))
    assert provider.lennard_jones["OW"].epsilon_ev == pytest.approx(0.1521 * KCAL_PER_MOL_TO_EV)
    assert list(provider.charges) == [-0.834, 0.417, 0.417] * 2
    assert KJ_PER_MOL_TO_EV < KCAL_PER_MOL_TO_EV


def test_a_legacy_table_stays_legacy():
    config = {"type": "classical", "exclude_bonded": False,
              "bonds": [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0, "r0_angstrom": 0.9572}],
              "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}}
    provider = build_classical_provider(config, SYMBOLS)
    assert provider.nonbonded_exclusions is None and provider.exclude_bonded is False
    assert provider.bonds[0].k_ev_per_angstrom2 == 45.0


@pytest.mark.parametrize(
    "change, message",
    [
        ({"energy_unit": "hartree"}, 'Classical energy_unit must be "eV", "kcal/mol" or "kJ/mol"'),
        ({"dihedral_types": {}}, "Classical dihedral_types is not supported yet"),
        ({"exclude_bonded": True}, "Classical exclude_bonded is the old switch"),
        ({"atom_types": {"repeat": ["OW", "HW", "HW", "HW"]}}, "Classical atom_types repeat of 4 types does not divide the 6 atoms"),
        ({"atom_types": {"pattern": ["OW"]}}, r"Classical atom_types must be a list or \{ repeat"),
        ({"charges": [0.0] * 6}, "Classical charges and type_charges cannot both be given"),
        ({"type_charges": {"OW": -0.834}}, "Classical type_charges has no charge for atom type HW"),
        ({"bond_types": {"OW-HW": {"k": 1.0, "k_ev_per_angstrom2": 1.0, "r0": 1.0}}}, "give k or k_ev_per_angstrom2, not both"),
        ({"bond_types": {"OW-HW": {"k": 1.0}}}, 'Classical bond_types."OW-HW" needs k and r0'),
        ({"bond_types": {"OW-HW": {"k": 1.0, "r0": 1.0}, "HW-OW": {"k": 1.0, "r0": 1.0}}}, "Classical bond_types has both"),
        ({"bond_types": {"OW": {"k": 1.0, "r0": 1.0}}}, 'Classical bond_types key "OW" must name two atom types'),
        ({"angle_types": {"HW-OW-HW": {"k": 1.0}}}, 'Classical angle_types."HW-OW-HW" needs k and theta0'),
        ({"lennard_jones": {"OW": {"epsilon": 0.1, "epsilon_ev": 0.1, "sigma_angstrom": 3.0}}}, "give epsilon or epsilon_ev, not both"),
    ],
)
def test_bad_tables_are_refused(change, message):
    config = _tip3p()
    config.update(change)
    with pytest.raises(ValueError, match=message):
        build_classical_provider(config, SYMBOLS)


def test_bond_entries_without_parameters_use_the_type_table():
    config = _tip3p()
    del config["detect_bonds"]
    config["bonds"] = [{"atoms": [0, 1]}, {"atoms": [0, 2]}, {"atoms": [3, 4]}, {"atoms": [3, 5]}]
    system, state = _system_state()
    listed = build_classical_provider(config, SYMBOLS).compute(system, state)
    detected = build_classical_provider(_tip3p(), SYMBOLS).compute(system, state)
    assert listed.energy == pytest.approx(detected.energy, rel=1e-12)


def test_half_given_bond_is_refused():
    config = _tip3p()
    del config["detect_bonds"]
    config["bonds"] = [{"atoms": [0, 1], "k": 1.0}]
    with pytest.raises(ValueError, match="Classical bond 0-1 needs both a force constant and r0, or neither"):
        build_classical_provider(config, SYMBOLS)


def test_nonzero_total_charge_prints_a_note(capsys):
    config = _tip3p()
    config["type_charges"] = {"OW": -0.8, "HW": 0.417}
    build_classical_provider(config, SYMBOLS)
    assert "Note: the classical charges sum to +0.068000 e, not zero" in capsys.readouterr().err
```

Run: FAIL (`ModuleNotFoundError: No module named 'gqteaMD.forces.classical_params'`).

- [ ] **Step 2: Implement**

- `gqteaMD/config.py`: add `config_bool(value: object) -> bool` with the body of today's `cli._config_bool` (docstring "Parse booleans from TOML-native bools or simple string values."). In `cli.py` replace the function by `from gqteaMD.config import config_bool as _config_bool` with the other config imports (keep the name `_config_bool`; other code and tests use it).
- `gqteaMD/forces/classical_params.py` with the rules above, organized as small private functions (`_energy_unit`, `_atom_types`, `_bonds`, `_type_table`, `_bond_type`, `_angle_type`, `_lj_type`, `_charges`) and the public `build_classical_provider`. Module docstring: what it reads, the compatibility rule (one paragraph), and "Energies are converted with the constants of core/units.py; angles from degrees to radians." The note goes to `sys.stderr` with the `Note: ` prefix the CLI uses.
- `cli._build_classical_force_provider(config, symbols)` becomes `return build_classical_provider(config["force_provider"], symbols)` (docstring unchanged in spirit); remove the now-unused imports of `HarmonicBond`, `LennardJonesType` from cli if nothing else uses them.

- [ ] **Step 3: Run the tests** — `tests/test_classical_params.py`, `tests/test_classical_force_provider.py`, `tests/test_force_regression.py`, `tests/test_cli.py`, `tests/test_config.py`, then the full suite. All pass.

- [ ] **Step 4: Commit**

```bash
git add gqteaMD/forces/classical_params.py gqteaMD/config.py gqteaMD/cli.py tests/test_classical_params.py
git commit -m "classical: TOML force-field tables with energy_unit, atom_types repeat and the compatibility rule"
```

---

### Task 7: The flexible TIP3P water example, energy conservation, measured density

**Files:**
- Modify: `tools/make_water_box.py`, `tests/test_examples_npt.py`
- Create: `examples/water_box_tip3p.xyz`, `examples/classical_tip3p_water_box_npt.toml`
- Test: `tests/test_classical_force_field.py` (NVE test), `tests/test_examples_npt.py`

**Interfaces:**
- Consumes: `build_classical_provider` through `gqteaMD run` (Task 6).
- Produces: the example pair and an NVE conservation test.

- [ ] **Step 1: NVE conservation test (fails before the provider is complete only if something is wrong; it guards the whole stage)**

Append to `tests/test_classical_force_field.py`:

```python
def test_a_flexible_water_cluster_conserves_energy():
    """Eight flexible TIP3P waters, no cutoff, plain Coulomb, 0.25 fs: NVE total energy stays flat."""
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.forces.classical_params import build_classical_provider
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator

    rng = np.random.default_rng(11)
    blocks = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append(10.0 + 3.1 * np.array([a, b, c]) + (WATER - WATER.mean(axis=0)) @ q.T)
    positions = np.concatenate(blocks)
    symbols = ["O", "H", "H"] * 8
    system = System(symbols, np.array([15.999, 1.008, 1.008] * 8), Cell(40.0, 40.0, 40.0))
    config = {
        "type": "classical", "energy_unit": "kcal/mol", "atom_types": {"repeat": ["OW", "HW", "HW"]},
        "detect_bonds": True, "type_charges": {"OW": -0.834, "HW": 0.417},
        "lennard_jones": {"OW": {"epsilon": 0.1521, "sigma_angstrom": 3.1507}},
        "bond_types": {"OW-HW": {"k": 1106.0, "r0": 0.9572}},
        "angle_types": {"HW-OW-HW": {"k": 200.0, "theta0": 104.52}},
    }
    provider = build_classical_provider(config, symbols)
    velocities = initial_velocities(system, positions, 300.0, seed=4)
    state = State(positions, velocities, np.zeros_like(positions))
    integrator = VelocityVerletIntegrator(0.25)
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    totals = []
    for _step in range(2000):
        state = integrator.step(system, state, provider)
        totals.append(state.energy + state.kinetic_energy(system.masses))
    drift = max(totals) - min(totals)
    assert drift < DRIFT_LIMIT_EV
```

Before committing, check how `VelocityVerletIntegrator.step` and `State.kinetic_energy` are actually called in `tests/test_velocity_verlet.py` and `gqteaMD/simulation/engine.py`, and adapt the two calls to the real API (the integrator may take the provider in its constructor or return a result object). Measure the drift once (print it in a scratch run) and set `DRIFT_LIMIT_EV` (a module constant next to the test, with a comment) to about 5 times the measured value, rounded up to one significant figure; record the measured value in the report. If the measured drift exceeds 2e-3 eV, stop and report: that is a bug, not a tolerance problem.

- [ ] **Step 2: Generator and example**

In `tools/make_water_box.py`, extract the placement loop into `place_waters(side: int, spacing: float, min_distance: float, seed: int) -> np.ndarray` (returns the wrapped positions) and keep the UFF box output byte-identical (same call order and seed: `place_waters(6, 3.5, 2.0, 0)`). Add a second output: `place_waters(6, 3.1, 1.9, 1)` -> `examples/water_box_tip3p.xyz` (216 waters, box 18.60 A, 1.00 g/cm^3; comment line `216 waters, box 18.60 angstrom, 1.00 g/cm^3`) and `examples/classical_tip3p_water_box_npt.toml` from this template (`{box}` = `18.60`):

```toml
# Flexible TIP3P water, 216 molecules, NPT at 300 K and 1 bar: C-rescale barostat, Bussi
# thermostat, damped shifted-force Coulomb, H-bond constraints (1 fs steps), flexible H-O-H angle.
# Parameters: AMBER TIP3P (kcal/mol); AMBER lists K for K (x - x0)^2, gqteaMD uses 1/2 k (x - x0)^2,
# so k = 2 K. It starts at 1.00 g/cm^3. Made by tools/make_water_box.py.
[input]
xyz = "water_box_tip3p.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 20000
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
type = "classical"
energy_unit = "kcal/mol"
atom_types = {{ repeat = ["OW", "HW", "HW"] }}
detect_bonds = true
cutoff_angstrom = 8.5
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
type_charges = {{ OW = -0.834, HW = 0.417 }}

[force_provider.lennard_jones.OW]
epsilon = 0.1521
sigma_angstrom = 3.1507

[force_provider.bond_types."OW-HW"]
k = 1106.0  # 2 x 553.0
r0 = 0.9572

[force_provider.angle_types."HW-OW-HW"]
k = 200.0  # 2 x 100.0
theta0 = 104.52

[output]
trajectory = "tip3p_water_box_npt_traj.xyz"
log = "tip3p_water_box_npt.log"
log_interval = 100

[restart]
interval = 1000
```

(Doubled braces because the template goes through `str.format`.) If `place_waters(6, 3.1, 1.9, 1)` cannot find clash-free orientations, lower `min_distance` in steps of 0.1 (not below 1.6) and say so in the report. Run the tool; `git diff --stat examples/water_box.xyz examples/uff_water_box_npt.toml` must be empty.

- [ ] **Step 3: Example test**

In `tests/test_examples_npt.py` add the row `("classical_tip3p_water_box_npt.toml", "water_box_tip3p.xyz", "tip3p_water_box_npt.log", 10)` to the parametrize list. Run it: PASS.

- [ ] **Step 4: Measure the example**

In a scratch copy (`/mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad/tip3p/`), run `gqteaMD run classical_tip3p_water_box_npt.toml` as is (20000 steps; may take several minutes: use `run_in_background`). From the log (by header name) over the second half report: density mean ± standard deviation, pressure mean ± standard deviation, temperature mean, the conserved-energy drift, and the wall time. Update the TOML template's comment with one sentence giving the measured density ("It settles at about X g/cm^3 after 20 ps (mean of the second half)"), regenerate, and put all numbers in the report. If the density is outside 0.9-1.1 g/cm^3, stop and report before committing.

- [ ] **Step 5: Run the full suite, then commit**

```bash
git add tools/make_water_box.py examples/water_box_tip3p.xyz examples/classical_tip3p_water_box_npt.toml tests/test_examples_npt.py tests/test_classical_force_field.py
git commit -m "examples: flexible TIP3P water box (classical force field, NPT); NVE conservation test"
```

---

### Task 8: Documentation

**Files:**
- Modify: `USER_MANUAL.md` (section "10. Classical Force Provider", line ~1014; section "17. Units"; "20. Current Limitations"), `docs/manual.html` + `docs/USER_MANUAL.md` (regenerated), `CLAUDE.md`, `CHANGELOG.md`, `README.md` (only if it lists classical features)
- Test: `tests/test_site.py`

**Interfaces:**
- Consumes: the numbers of Task 7's report (measured TIP3P density etc.) — the controller passes them in the dispatch.

- [ ] **Step 1: USER_MANUAL section 10** — rewrite the intro (it now supports angles, charges, Coulomb, exclusions; dihedrals and impropers are listed as "coming next"), keep the legacy example and the field list (still valid), and add a subsection "Force-field tables (by atom type)" with:
  - the TIP3P TOML of the spec ("TOML schema") limited to D1 keys;
  - the energy terms with their formulas, `1/2 k` convention;
  - a conversion table: AMBER/OPLS `K` -> `k = 2K`; AMBER `Rmin/2` -> `sigma = 2 (Rmin/2) / 2^(1/6)`; GROMACS `kJ/mol/nm^2` -> divide by 100 for `kJ/mol/A^2` with `energy_unit = "kJ/mol"`, and GROMACS `sigma` in nm times 10;
  - every key: `energy_unit`, `atom_types` repeat, `detect_bonds`, `bond_detection_scale`, `bond_types`, `angle_types`, `bonds` entries without parameters, `lennard_jones` with `epsilon`/`epsilon_ev`, `combining_rule`, `charges`/`type_charges`, `coulomb`, `dsf_alpha_per_angstrom`, `nonbonded_exclusions`, `lj_14_scale`, `electrostatic_14_scale`, with defaults;
  - the compatibility rule (legacy vs force-field mode, the key list, `exclude_bonded` error);
  - the note that 1-3 exclusions and 1-4 pairs come from the bond graph, also when no angle term is given;
  - the TIP3P example with its measured numbers (from Task 7, stated as measured) and "rigid water (SETTLE) is not available; use `[constraints] h_bonds` and a flexible angle".
  Section 17: add `energy_unit` and the kcal/mol, kJ/mol constants. Section 20: replace "no angle bending or Coulomb in the classical provider" (or similar) by "classical dihedrals and impropers: next version". Then run `python tools/site/make_manual.py`.
- [ ] **Step 2: CLAUDE.md** — Architecture: `forces/` list gains `topology.py`, `nonbonded.py`, `geometry.py`, `classical_params.py`, and classical becomes "harmonic bonds and angles, LJ, fixed-charge Coulomb (plain/DSF), exclusions and 1-4 scaling, parameters by atom type"; Gotchas: one bullet "Classical harmonic terms are `1/2 k (x - x0)^2`: AMBER/OPLS `K` must be doubled; a classical TOML without force-field keys stays in legacy mode (exclude_bonded, no 1-4 scaling) and must keep its results (tests/test_force_regression.py and its baseline; never regenerate the baseline to make that test pass)". Update the test count.
- [ ] **Step 3: CHANGELOG** `## Unreleased` / `### Added`: classical force-field tables (bonds and angles by atom type, `energy_unit`, charges with plain/DSF Coulomb, exclusions and 1-4 scaling, `combining_rule`, `atom_types` repeat, `detect_bonds`), the TIP3P example; `### Changed`: UFF and classical share the topology and nonbonded pair code (results unchanged).
- [ ] **Step 4: Run** `python -m pytest -p no:cacheprovider tests/test_site.py -q` and the full suite. All pass.
- [ ] **Step 5: Commit**

```bash
git add USER_MANUAL.md docs/manual.html docs/USER_MANUAL.md CLAUDE.md CHANGELOG.md README.md
git commit -m "docs: classical force-field tables, units and conventions, the TIP3P example"
```

---

## Self-review notes

- Spec coverage (D1): compatibility rule (T1 baseline, T3-T6), energy terms bonds/angles/LJ/Coulomb (T3, T4), combining rule (T4), exclusions and 1-4 (T4), units (T1, T6), TOML schema D1 keys (T6), `atom_types` repeat (T6), `detect_bonds` (T5, T6), charges sources and note (T6), shared modules (T2, T3), UFF unchanged (T1, T2), tests (T1-T7), TIP3P example (T7), docs (T8). Dihedrals, impropers, wildcards, `missing_dihedrals`, the vectorized dihedral gradient and the ethane example are D2.
- Deviation from the spec, ruled here: `geometry.py` in D1 holds bonds and angles only; dihedrals arrive with D2. `detect_bonds` keeps "UFF" in UFF's message through a `label` parameter.
