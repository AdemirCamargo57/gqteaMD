# NPT Stage B: Damped Shifted-Force Coulomb — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give UFF a damped shifted-force (DSF) Coulomb option for periodic polar liquids, after the polish items carried over from Stage A, with energies that go smoothly to zero at the cutoff so NVE runs of a water box conserve energy.

**Architecture:** First the carried-over Stage A polish (Task 1) and a shared UFF nonbonded pair pipeline (Task 2: one pair search, one set of displacements and both scale arrays per force call, used by LJ and Coulomb). Then a vectorized `coulomb_dsf` kernel in `pair_kernels.py` with SciPy's `erfc` (Task 3, SciPy becomes a declared dependency), wired into UFF as `coulomb = "dsf"` (Task 4). Docs and the companion GUI close the stage (Task 5).

**Tech Stack:** Python 3.12, NumPy, SciPy (`scipy.special.erfc`; 1.18.1 installed), pytest; WSL, conda env `gqteamd-dev`.

**Spec:** [design/2026-12-01-npt-barostat-design.md](2026-12-01-npt-barostat-design.md), section "Stage B" (and the Stage A minors carried over by the controller's ruling after the Stage A final review).

## Global Constraints

- Run everything in WSL. Test command (from Windows), used below as `PYTEST <args>`:
  `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && python -m pytest -p no:cacheprovider <args>'`
- Never run `python` on the Windows side (there is no project Python there; a bare `python -` opens an interactive interpreter that hangs).
- Internal units: angstrom, fs, amu, eV, eV/angstrom. All unit constants live in `gqteaMD/core/units.py`.
- `System` and `State` are frozen dataclasses; never mutate them.
- Default behavior unchanged: `coulomb = "plain"` stays the default; every existing test passes unchanged; Tasks 1-2 change no energies or forces (Stage A's reference tests pin them to 1e-10).
- DSF (spec, verbatim): for `r <= R_c`, `E(r) = k q_i q_j [ erfc(a r)/r - erfc(a R_c)/R_c + C (r - R_c) ]`, `F(r) = k q_i q_j [ erfc(a r)/r^2 + (2a/sqrt(pi)) exp(-a^2 r^2)/r - C ]` (radial, along d_ij), `C = erfc(a R_c)/R_c^2 + (2a/sqrt(pi)) exp(-a^2 R_c^2)/R_c`; energy and force zero at `R_c`; no self term; excluded pairs skipped and 1-4 pairs scaled as for plain Coulomb. Input `[force_provider] coulomb = "plain"` (default) or `"dsf"`, `dsf_alpha_per_angstrom` (default 0.2); `"dsf"` requires a cutoff.
- SciPy becomes a declared runtime dependency (`scipy>=1.11`) in `environment.yml` and `pyproject.toml`; `environment.lock.txt` is re-exported in the same branch.
- `.gitattributes` forces LF; keep LF line endings.
- Work on branch `npt-stage-b`; commit after each task; merging into `main` needs the owner's explicit OK.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (an implementer whose harness requires its own model name in the trailer may use that and say so in its report).

## File Structure

- Modify `gqteaMD/forces/neighbors.py`: read-only pair arrays; memory comment.
- Modify `gqteaMD/forces/pair_kernels.py`: zero-distance note (Task 1); `coulomb_dsf` (Task 3).
- Modify `gqteaMD/forces/classical.py`: bonded keys precomputed; neighbor-list metadata.
- Modify `gqteaMD/forces/uff.py`: docstring (Task 1); `_NonbondedPairs` + `_nonbonded_pairs` replacing `_scaled_pairs` (Task 2); `coulomb`, `dsf_alpha_per_angstrom` (Task 4).
- Modify `gqteaMD/cli.py`: UFF keys `coulomb`, `dsf_alpha_per_angstrom` (Task 4).
- Modify `environment.yml`, `pyproject.toml`, `environment.lock.txt` (Task 3).
- Tests: `tests/test_neighbors.py`, `tests/test_classical_force_provider.py`, `tests/test_uff.py`, `tests/test_pair_kernels.py`.
- Docs (Task 5): `USER_MANUAL.md` (+ regenerated `docs/manual.html`, `docs/USER_MANUAL.md`), `README.md`, `CHANGELOG.md`, `CLAUDE.md`; companion GUI `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py`.

---

### Task 0: Branch (controller)

- [ ] `cd /c/gqteaMD/venv/src && git checkout main && git checkout -b npt-stage-b` (the plan file in `design/` is committed by Task 5).

---

### Task 1: Stage A polish

**Files:**
- Modify: `gqteaMD/forces/neighbors.py`, `gqteaMD/forces/pair_kernels.py` (docstring only), `gqteaMD/forces/classical.py`, `gqteaMD/forces/uff.py` (docstring only)
- Test: `tests/test_neighbors.py`, `tests/test_classical_force_provider.py`, `tests/test_uff.py` (append)

**Interfaces:**
- Produces: `VerletList.pairs` returns read-only arrays; classical `ForceResult.metadata` gains `use_neighbor_list`, `neighbor_skin_angstrom`, `neighbor_pair_count`, `neighbor_list_rebuilds` (same meaning as UFF's: `neighbor_pair_count` = listed pairs once a list has been built, else N(N-1)/2; rebuilds 0 without a list).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_neighbors.py`:

```python
def test_listed_pairs_are_read_only():
    """Callers get the list's own arrays; writing into them would corrupt the cached list."""
    cell, positions = _random_box()
    i, j = VerletList(4.0, 1.0).pairs(cell, positions)
    with pytest.raises(ValueError):
        i[0] = 1
    with pytest.raises(ValueError):
        j[0] = 1
```

Append to `tests/test_classical_force_provider.py`:

```python
def test_classical_metadata_reports_the_neighbor_list():
    from gqteaMD.forces.classical import ClassicalForceProvider

    system, state, types, lj, bonds = _mixed_box()
    listed = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, neighbor_skin_angstrom=1.5)
    metadata = listed.compute(system, state).metadata
    assert metadata["use_neighbor_list"] is True and metadata["neighbor_skin_angstrom"] == 1.5
    assert metadata["neighbor_list_rebuilds"] == 1
    assert 0 < metadata["neighbor_pair_count"] < system.natoms * (system.natoms - 1) // 2

    plain = ClassicalForceProvider(types, bonds, lj, cutoff_angstrom=8.5, use_neighbor_list=False)
    metadata = plain.compute(system, state).metadata
    assert metadata["neighbor_list_rebuilds"] == 0
    assert metadata["neighbor_pair_count"] == system.natoms * (system.natoms - 1) // 2


@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_a_classical_pair_exactly_at_the_cutoff_counts(use_neighbor_list):
    """The cutoff is inclusive (r <= cutoff), with and without the neighbor list."""
    from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType

    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    lj = {"Ar": LennardJonesType(0.0104, 3.40)}
    provider = ClassicalForceProvider(["Ar", "Ar"], [], lj, cutoff_angstrom=8.5, use_neighbor_list=use_neighbor_list)
    at = State(np.array([[1.0, 1.0, 1.0], [9.5, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    s6 = (3.40 / 8.5) ** 6
    assert provider.compute(system, at).energy == pytest.approx(4.0 * 0.0104 * (s6 * s6 - s6), rel=1e-12)
    beyond = State(np.array([[1.0, 1.0, 1.0], [9.5001, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    assert provider.compute(system, beyond).energy == 0.0
```

Append to `tests/test_uff.py`:

```python
@pytest.mark.parametrize("use_neighbor_list", [True, False])
def test_a_uff_pair_exactly_at_the_cutoff_counts(use_neighbor_list):
    """The cutoff is inclusive (r <= cutoff), with and without the neighbor list."""
    from gqteaMD.forces.uff import _params
    from gqteaMD.forces.uff_parameters import KCAL_PER_MOL_TO_EV

    system = System(["H", "H"], np.array([1.008, 1.008]), Cell(20.0, 20.0, 20.0))
    provider = UFFForceProvider(cutoff_angstrom=6.0, atom_types=["H_", "H_"], bonds=[],
                                use_neighbor_list=use_neighbor_list)
    at = State(np.array([[1.0, 1.0, 1.0], [7.0, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    p = _params("H_")
    x, depth = p.x1, p.d1_kcal_per_mol * KCAL_PER_MOL_TO_EV
    expected = depth * ((x / 6.0) ** 12 - 2.0 * (x / 6.0) ** 6)
    assert provider.compute(system, at).metadata["lennard_jones_energy"] == pytest.approx(expected, rel=1e-12)
    beyond = State(np.array([[1.0, 1.0, 1.0], [7.0001, 1.0, 1.0]]), np.zeros((2, 3)), np.zeros((2, 3)))
    assert provider.compute(system, beyond).metadata["lennard_jones_energy"] == 0.0
```

- [ ] **Step 2: Run them and watch the right ones fail**

Run: `PYTEST tests/test_neighbors.py tests/test_classical_force_provider.py tests/test_uff.py -q`
Expected: `test_listed_pairs_are_read_only` fails (`DID NOT RAISE`), `test_classical_metadata_reports_the_neighbor_list` fails (`KeyError: 'use_neighbor_list'`). The four at-cutoff tests already PASS (they pin existing behavior that Stage A never tested); everything else passes.

- [ ] **Step 3: Implement**

`gqteaMD/forces/neighbors.py`:
- Change the module constant comment to `_BLOCK_PAIRS = 1_000_000  # candidate pairs per vectorized row block (peak memory ~100 MB with temporaries)`.
- In `VerletList.pairs`, right after `self._i, self._j = minimum_image_pairs(...)`, add:

```python
            # callers get these arrays themselves: make writes fail instead of corrupting the list
            self._i.flags.writeable = False
            self._j.flags.writeable = False
```

`gqteaMD/forces/pair_kernels.py`: append to the module docstring (before its closing `"""`) the paragraph:

```
Kernels do not guard r = 0: callers remove (or refuse) zero-distance pairs first; the providers
raise a clear error for coincident atoms.
```

`gqteaMD/forces/classical.py`:
- In `__init__`, after `self._bonded_pairs = {...}`, add:

```python
        natoms = len(self.atom_types)
        self._bonded_keys = np.array(sorted(a * natoms + b for a, b in self._bonded_pairs), dtype=np.int64)
```

- In `_compute_lennard_jones`, replace the two lines that build `bonded_keys` and filter with:

```python
        if self.exclude_bonded and self._bonded_keys.size:
            keep &= ~np.isin(i.astype(np.int64) * natoms + j, self._bonded_keys)
```

- In `compute`, extend the metadata dict with:

```python
                "use_neighbor_list": self.use_neighbor_list,
                "neighbor_skin_angstrom": self.neighbor_skin_angstrom,
                "neighbor_pair_count": self._neighbor_pair_count(system),
                "neighbor_list_rebuilds": 0 if self._neighbor_list is None else self._neighbor_list.rebuilds,
```

- Add the method (same meaning as UFF's):

```python
    def _neighbor_pair_count(self, system: System) -> int:
        """Return the current number of candidate nonbonded pairs."""
        if self._neighbor_list is not None and self._neighbor_list.rebuilds > 0:
            return self._neighbor_list.pair_count
        return system.natoms * (system.natoms - 1) // 2
```

`gqteaMD/forces/uff.py`: in `_check_cutoff_against_cell`, replace the docstring with:

```python
        """Refuse a nonbonded cutoff beyond the minimum-image limit.

        The skin does not enter: the neighbor list stores atom pairs, and every force
        evaluation recomputes the minimum-image distance from the current positions. The
        minimum-image distance is a metric on the periodic cell, and ``VerletList`` rebuilds
        the list before any pair left out of it can come within the cutoff (also when the box
        is rescaled), so a pair outside the list is still beyond the cutoff.
        """
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_neighbors.py tests/test_classical_force_provider.py tests/test_uff.py tests/test_pair_kernels.py -q`
Expected: all pass. Then the full suite `PYTEST -q`: 276 passed (270 + 6).

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/neighbors.py gqteaMD/forces/pair_kernels.py gqteaMD/forces/classical.py gqteaMD/forces/uff.py tests/test_neighbors.py tests/test_classical_force_provider.py tests/test_uff.py
git commit -m "Stage A polish: read-only neighbor arrays, classical neighbor metadata, inclusive-cutoff tests

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: One shared UFF nonbonded pair pipeline

**Files:**
- Modify: `gqteaMD/forces/uff.py` (add `_NonbondedPairs`; replace `_scaled_pairs` with `_nonbonded_pairs`; `_compute_lennard_jones`, `_compute_electrostatics`, `compute`)
- Test: `tests/test_uff.py` (append)

**Interfaces:**
- Produces: `_NonbondedPairs(i, j, d, lj_scale, coulomb_scale)` (frozen dataclass of arrays; pairs within the cutoff that count for LJ or Coulomb); `UFFForceProvider._nonbonded_pairs(system, state) -> _NonbondedPairs`; `_compute_lennard_jones(system, state, forces, pairs=None) -> float` and `_compute_electrostatics(system, state, forces, pairs=None) -> float` (with `pairs=None` they build the pairs themselves, so Stage A's reference tests keep calling them with three arguments). Task 4 adds the DSF branch inside `_compute_electrostatics`.

Behavior to keep: scales as before (0 for excluded pairs, the 1-4 scale for 1-4 pairs, else 1; Coulomb scales all 0 when electrostatics is off); a pair whose two scales are both 0 is dropped before the zero-distance check; a coincident pair with a nonzero LJ scale raises `"UFF Lennard-Jones pair has zero atom-atom distance"`, else with a nonzero Coulomb scale `"UFF Coulomb pair has zero atom-atom distance"` (LJ first, as the old order of the two terms); cutoff inclusive. One deliberate change: with electrostatics on, no charges and a coincident Coulomb pair, the zero-distance error now comes before the missing-charges error (both are input errors; recorded as a ruling).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_uff.py`)

```python
def test_uff_builds_its_nonbonded_pairs_once_per_force_call(monkeypatch):
    """LJ and Coulomb share one pair search and one set of displacements."""
    import gqteaMD.forces.uff as uff_module

    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges)
    calls = []
    original = uff_module.pair_displacements
    monkeypatch.setattr(uff_module, "pair_displacements", lambda *a: calls.append(1) or original(*a))
    provider.compute(system, state)
    assert len(calls) == 1


@pytest.mark.parametrize("lj_14, expected", [(0.5, "Lennard-Jones"), (0.0, "Coulomb")])
def test_uff_coincident_one_four_atoms_name_the_term_that_counts_them(lj_14, expected):
    """A 1-4 pair moved onto one atom: the error names LJ if LJ counts the pair, else Coulomb."""
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(charges=charges, lj_14_scale=lj_14, electrostatic_14_scale=0.5,
                                use_neighbor_list=False)
    provider.compute(system, state)  # builds the topology
    a, b = sorted(provider.topology.one_four_pairs)[0]
    positions = state.positions.copy()
    positions[b] = positions[a]
    with pytest.raises(ValueError, match=f"UFF {expected} pair has zero atom-atom distance"):
        provider._nonbonded_pairs(system, state.with_updates(positions=positions))
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_uff.py -q -k "once_per_force_call or coincident_one_four"`
Expected: the first fails with `assert 2 == 1`; the two parametrized ones fail with `AttributeError: 'UFFForceProvider' object has no attribute '_nonbonded_pairs'`.

- [ ] **Step 3: Implement in `gqteaMD/forces/uff.py`**

After the `UFFTopology` dataclass add:

```python
@dataclass(frozen=True)
class _NonbondedPairs:
    """Pairs within the cutoff that count for LJ or Coulomb: indices (i < j), minimum-image
    d = r_i - r_j, and the scale of each pair for each term (0 where that term skips it)."""

    i: np.ndarray
    j: np.ndarray
    d: np.ndarray
    lj_scale: np.ndarray
    coulomb_scale: np.ndarray
```

In `compute`, replace the two lines computing `lj_energy` and `electrostatic_energy` with:

```python
        pairs = self._nonbonded_pairs(system, state)
        lj_energy = self._compute_lennard_jones(system, state, forces, pairs)
        electrostatic_energy = self._compute_electrostatics(system, state, forces, pairs)
```

Replace `_compute_lennard_jones`, `_compute_electrostatics` and `_scaled_pairs` with:

```python
    def _compute_lennard_jones(
        self, system: System, state: State, forces: np.ndarray, pairs: _NonbondedPairs | None = None
    ) -> float:
        """Accumulate UFF Lennard-Jones energy and forces (vectorized over pairs)."""
        if pairs is None:
            pairs = self._nonbonded_pairs(system, state)
        use = pairs.lj_scale != 0.0
        i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.lj_scale[use]
        tables = self._nonbonded_tables(system.natoms)
        x = np.sqrt(tables["x1"][i] * tables["x1"][j])
        depth = np.sqrt(tables["d1"][i] * tables["d1"][j]) * KCAL_PER_MOL_TO_EV
        shift = self.cutoff_angstrom if self.cutoff_angstrom is not None and self.lj_cutoff_mode == "shift" else None
        pair_energy, pair_force = uff_lennard_jones(d, x, depth, shift)
        energy, pair_forces, _virial = reduce_pairs(
            system.natoms, i, j, d, scale * pair_energy, scale[:, None] * pair_force
        )
        forces += pair_forces
        return float(energy)

    def _compute_electrostatics(
        self, system: System, state: State, forces: np.ndarray, pairs: _NonbondedPairs | None = None
    ) -> float:
        """Accumulate Coulomb energy and forces for explicit fixed charges (vectorized over pairs)."""
        assert self._topology is not None
        if not self.electrostatics:
            return 0.0
        if self._topology.charges is None:
            raise ValueError("UFF electrostatics requires per-atom charges")
        if pairs is None:
            pairs = self._nonbonded_pairs(system, state)
        use = pairs.coulomb_scale != 0.0
        i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.coulomb_scale[use]
        charges = np.asarray(self._topology.charges, dtype=float)
        pair_energy, pair_force = coulomb_plain(d, scale * charges[i] * charges[j])
        energy, pair_forces, _virial = reduce_pairs(system.natoms, i, j, d, pair_energy, pair_force)
        forces += pair_forces
        return float(energy)

    def _nonbonded_pairs(self, system: System, state: State) -> _NonbondedPairs:
        """The pairs that count for LJ or Coulomb within the cutoff, with both scales.

        Built once per force call and shared by both terms. A pair that neither term counts is
        dropped before the zero-distance check; a coincident pair that LJ counts names LJ in the
        error, else Coulomb (the order in which the two terms used to be computed).
        """
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(system.natoms, k=1)
        tables = self._nonbonded_tables(system.natoms)
        keys = i.astype(np.int64) * system.natoms + j
        excluded = np.isin(keys, tables["excluded_keys"])
        one_four = np.isin(keys, tables["one_four_keys"])

        def scales(one_four_scale: float) -> np.ndarray:
            return np.where(excluded, 0.0, np.where(one_four, one_four_scale, 1.0))

        lj_scale = scales(self.lj_14_scale)
        coulomb_scale = scales(self.electrostatic_14_scale) if self.electrostatics else np.zeros(i.size)
        keep = (lj_scale != 0.0) | (coulomb_scale != 0.0)
        i, j, lj_scale, coulomb_scale = i[keep], j[keep], lj_scale[keep], coulomb_scale[keep]
        d = pair_displacements(system.cell, state.positions, i, j)
        distance2 = np.einsum("pk,pk->p", d, d)
        coincident = distance2 == 0.0
        if np.any(coincident & (lj_scale != 0.0)):
            raise ValueError("UFF Lennard-Jones pair has zero atom-atom distance")
        if np.any(coincident & (coulomb_scale != 0.0)):
            raise ValueError("UFF Coulomb pair has zero atom-atom distance")
        if self.cutoff_angstrom is not None:
            inside = distance2 <= self.cutoff_angstrom**2
            i, j, d, lj_scale, coulomb_scale = i[inside], j[inside], d[inside], lj_scale[inside], coulomb_scale[inside]
        return _NonbondedPairs(i, j, d, lj_scale, coulomb_scale)
```

Check: `grep -n "_scaled_pairs" gqteaMD tests -r` → no output.

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_uff.py tests/test_cli.py -q` → all pass (Stage A's `test_vectorized_uff_nonbonded_equals_the_pair_loops` included, unchanged). Then `PYTEST -q`: 279 passed (276 + 3).

- [ ] **Step 5: Timing** (WSL, env active): `python /mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad/timing.py` — note the UFF ethanol x27 number (was 49.6 ms after Stage A); it must not be slower. If the script is missing, skip this step and say so in the report.

- [ ] **Step 6: Commit**

```bash
git add gqteaMD/forces/uff.py tests/test_uff.py
git commit -m "UFF: one nonbonded pair pipeline per force call, shared by LJ and Coulomb

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: SciPy dependency and the DSF kernel

**Files:**
- Modify: `environment.yml`, `pyproject.toml`, `environment.lock.txt` (re-export)
- Modify: `gqteaMD/forces/pair_kernels.py` (add `coulomb_dsf`)
- Test: `tests/test_pair_kernels.py` (append)

**Interfaces:**
- Produces: `coulomb_dsf(d: np.ndarray, charge_products: np.ndarray, alpha: float, cutoff: float) -> tuple[np.ndarray, np.ndarray]` (per-pair energies, force on atom i), the spec's DSF formulas, for pairs with `r <= cutoff` (the caller filters the cutoff).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_pair_kernels.py`)

```python
def test_dsf_force_is_minus_the_energy_gradient():
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    d = _vectors(high=8.5)
    charge_products = np.random.default_rng(6).uniform(-0.5, 0.5, len(d))
    _assert_force_is_minus_gradient(coulomb_dsf, d, charge_products, 0.2, 9.0)
    _assert_force_is_minus_gradient(coulomb_dsf, d, charge_products, 0.0, 9.0)


def test_dsf_energy_and_force_vanish_at_the_cutoff():
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    energy, force = coulomb_dsf(np.array([[0.0, 9.0, 0.0]]), np.array([0.7]), 0.25, 9.0)
    assert energy[0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(force, 0.0, atol=1e-12)
    inside, _ = coulomb_dsf(np.array([[0.0, 8.99, 0.0]]), np.array([0.7]), 0.25, 9.0)
    assert abs(inside[0]) < 1e-5  # the energy approaches zero quadratically


def test_dsf_without_damping_is_shifted_force_coulomb():
    """alpha = 0: E = k q_i q_j (1/r - 1/R_c + (r - R_c)/R_c^2)."""
    from gqteaMD.forces.pair_kernels import coulomb_dsf

    r, cutoff = 4.0, 9.0
    energy, force = coulomb_dsf(np.array([[r, 0.0, 0.0]]), np.array([-0.8]), 0.0, cutoff)
    k = COULOMB_EV_ANGSTROM_PER_E2 * -0.8
    assert energy[0] == pytest.approx(k * (1.0 / r - 1.0 / cutoff + (r - cutoff) / cutoff**2), rel=1e-12)
    assert force[0, 0] == pytest.approx(k * (1.0 / r**2 - 1.0 / cutoff**2), rel=1e-12)
```

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_pair_kernels.py -q`
Expected: the three new tests fail with `ImportError: cannot import name 'coulomb_dsf'`.

- [ ] **Step 3: Declare SciPy**

`environment.yml`, in the `# runtime` block after `- cclib>=1.8.1`, add:

```yaml
  # the damped shifted-force Coulomb of UFF (scipy.special.erfc)
  - scipy>=1.11
```

`pyproject.toml`, `dependencies`: add `"scipy>=1.11",` after `"cclib>=1.8.1",`.

Then in WSL (env active, repo root): `pip install -e . --no-deps` and
`conda list -n gqteamd-dev --explicit --md5 > environment.lock.txt`; check `git diff --stat environment.lock.txt` (SciPy is already installed, so the lock is expected to be unchanged; if it changed, keep the new export and mention it in the report).

- [ ] **Step 4: Implement** — in `gqteaMD/forces/pair_kernels.py` add `from scipy.special import erfc` to the imports and append:

```python
def coulomb_dsf(
    d: np.ndarray, charge_products: np.ndarray, alpha: float, cutoff: float
) -> tuple[np.ndarray, np.ndarray]:
    """Damped shifted-force Coulomb (Fennell and Gezelter, J. Chem. Phys. 124, 234104, 2006).

    E(r) = k q_i q_j [erfc(a r)/r - erfc(a R_c)/R_c + C (r - R_c)] for r <= R_c, with
    C = erfc(a R_c)/R_c^2 + (2a/sqrt(pi)) exp(-a^2 R_c^2)/R_c, so that energy and force are
    zero at the cutoff. The caller passes only pairs within the cutoff. alpha = 0 gives the
    shifted-force Coulomb potential.
    """
    distance2 = _distance2(d)
    distance = np.sqrt(distance2)
    gaussian_factor = 2.0 * alpha / np.sqrt(np.pi)
    shift_force = erfc(alpha * cutoff) / cutoff**2 + gaussian_factor * np.exp(-((alpha * cutoff) ** 2)) / cutoff
    prefactor = COULOMB_EV_ANGSTROM_PER_E2 * charge_products
    energy = prefactor * (erfc(alpha * distance) / distance - erfc(alpha * cutoff) / cutoff + shift_force * (distance - cutoff))
    radial = prefactor * (
        erfc(alpha * distance) / distance2 + gaussian_factor * np.exp(-((alpha * distance) ** 2)) / distance - shift_force
    )
    return energy, (radial / distance)[:, None] * d
```

- [ ] **Step 5: Run the tests and watch them pass**

Run: `PYTEST tests/test_pair_kernels.py -q` → all pass. Then `PYTEST -q`: 282 passed (279 + 3).

- [ ] **Step 6: Commit**

```bash
git add environment.yml pyproject.toml environment.lock.txt gqteaMD/forces/pair_kernels.py tests/test_pair_kernels.py
git commit -m "Damped shifted-force Coulomb kernel; SciPy becomes a declared dependency

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: `coulomb = "dsf"` for UFF

**Files:**
- Modify: `gqteaMD/forces/uff.py` (constructor, `compute` metadata, `_compute_electrostatics`), `gqteaMD/cli.py` (`_build_uff_force_provider`)
- Test: `tests/test_uff.py` (append)

**Interfaces:**
- Consumes: `coulomb_dsf` (Task 3), `_NonbondedPairs` / `_nonbonded_pairs` (Task 2).
- Produces: `UFFForceProvider(..., coulomb: str = "plain", dsf_alpha_per_angstrom: float = 0.2)`; metadata keys `coulomb`, `dsf_alpha_per_angstrom`; TOML `[force_provider] coulomb`, `dsf_alpha_per_angstrom`.

Validation messages (exact): `UFF coulomb must be one of ['dsf', 'plain']` for an unknown method; `UFF coulomb = "dsf" requires cutoff_angstrom`; `UFF dsf_alpha_per_angstrom must be non-negative`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_uff.py`)

```python
def _reference_scale(provider, pair, one_four):
    topology = provider.topology
    if provider.nonbonded_exclusions in {"exclude_12", "exclude_12_13"} and pair in topology.bonded_pairs:
        return 0.0
    if provider.nonbonded_exclusions == "exclude_12_13" and pair in topology.angle_pairs:
        return 0.0
    return one_four if pair in topology.one_four_pairs else 1.0


def _reference_dsf(provider, system, state, alpha):
    """Damped shifted-force Coulomb as a plain pair loop (math.erfc)."""
    from math import erfc, exp, pi

    cutoff = provider.cutoff_angstrom
    shift = erfc(alpha * cutoff) / cutoff**2 + 2.0 * alpha / _sqrt(pi) * exp(-((alpha * cutoff) ** 2)) / cutoff
    energy, forces = 0.0, np.zeros_like(state.positions)
    for a, b in _combinations(range(system.natoms), 2):
        d = system.cell.minimum_image_displacement(state.positions[a] - state.positions[b])
        r = _sqrt(float(np.dot(d, d)))
        scale = _reference_scale(provider, (a, b), provider.electrostatic_14_scale)
        if r > cutoff or scale == 0.0:
            continue
        k = scale * COULOMB_EV_ANGSTROM_PER_E2 * provider.topology.charges[a] * provider.topology.charges[b]
        energy += k * (erfc(alpha * r) / r - erfc(alpha * cutoff) / cutoff + shift * (r - cutoff))
        radial = k * (erfc(alpha * r) / r**2 + 2.0 * alpha / _sqrt(pi) * exp(-((alpha * r) ** 2)) / r - shift)
        forces[a] += radial / r * d
        forces[b] -= radial / r * d
    return energy, forces


@pytest.mark.parametrize("exclusions, coulomb_14", [("exclude_12_13", 1.0), ("exclude_12", 0.8333)])
@pytest.mark.parametrize("use_list", [True, False])
def test_uff_dsf_equals_a_pair_loop(exclusions, coulomb_14, use_list):
    system, state, charges = _ethanol_box()
    provider = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, nonbonded_exclusions=exclusions,
                                electrostatic_14_scale=coulomb_14, coulomb="dsf", dsf_alpha_per_angstrom=0.25,
                                use_neighbor_list=use_list)
    result = provider.compute(system, state)
    forces = np.zeros_like(state.positions)
    energy = provider._compute_electrostatics(system, state, forces)
    expected_energy, expected_forces = _reference_dsf(provider, system, state, 0.25)
    assert energy == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    assert result.metadata["electrostatic_energy"] == pytest.approx(expected_energy, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(forces, expected_forces, rtol=1e-10, atol=1e-10)


def test_uff_coulomb_options_are_checked_and_reported():
    with pytest.raises(ValueError, match=r"UFF coulomb must be one of \['dsf', 'plain'\]"):
        UFFForceProvider(cutoff_angstrom=6.0, coulomb="ewald")
    with pytest.raises(ValueError, match='UFF coulomb = "dsf" requires cutoff_angstrom'):
        UFFForceProvider(coulomb="dsf")
    with pytest.raises(ValueError, match="UFF dsf_alpha_per_angstrom must be non-negative"):
        UFFForceProvider(cutoff_angstrom=6.0, coulomb="dsf", dsf_alpha_per_angstrom=-0.1)
    system, state, charges = _ethanol_box()
    metadata = UFFForceProvider(cutoff_angstrom=6.5, charges=charges, coulomb="dsf",
                                dsf_alpha_per_angstrom=0.3).compute(system, state).metadata
    assert metadata["coulomb"] == "dsf" and metadata["dsf_alpha_per_angstrom"] == 0.3
    assert UFFForceProvider().coulomb == "plain"


def test_toml_uff_coulomb_keys():
    from gqteaMD.cli import _build_uff_force_provider

    provider = _build_uff_force_provider({"type": "uff", "cutoff_angstrom": 6.0, "coulomb": "DSF",
                                          "dsf_alpha_per_angstrom": 0.15})
    assert provider.coulomb == "dsf" and provider.dsf_alpha_per_angstrom == 0.15
    default = _build_uff_force_provider({"type": "uff"})
    assert default.coulomb == "plain" and default.dsf_alpha_per_angstrom == 0.2


def _water_box(seed=0):
    """27 randomly rotated waters on a 3 x 3 x 3 grid (3.1 angstrom) in a 9.3 angstrom box, with
    TIP3P-like charges and explicit O-H bonds."""
    from pathlib import Path

    from gqteaMD.core.masses import masses_for_symbols
    from gqteaMD.io.xyz import read_xyz

    symbols, water, _ = read_xyz(Path(__file__).resolve().parents[1] / "examples" / "water.xyz")
    assert symbols == ["O", "H", "H"]
    water = water - water[0]
    rng = np.random.default_rng(seed)
    blocks = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                blocks.append((np.array([a, b, c]) + 0.5) * 3.1 + water @ q.T)
    positions = np.concatenate(blocks)
    system = System(symbols * 27, np.array(masses_for_symbols(symbols * 27)), Cell(9.3, 9.3, 9.3))
    kwargs = {
        "atom_types": ["O_3", "H_", "H_"] * 27,
        "bonds": [pair for m in range(27) for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2))],
        "charges": [-0.834, 0.417, 0.417] * 27,
    }
    return system, positions, kwargs


def _nve_total_energy_range(coulomb):
    from gqteaMD.core.velocities import initial_velocities
    from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator

    system, positions, kwargs = _water_box()
    provider = UFFForceProvider(cutoff_angstrom=4.5, coulomb=coulomb, dsf_alpha_per_angstrom=0.2, **kwargs)
    state = State(positions, initial_velocities(system, positions, 300.0, seed=4), np.zeros_like(positions))
    result = provider.compute(system, state)
    state = state.with_updates(forces=result.forces, energy=result.energy)
    integrator = VelocityVerletIntegrator(0.5)
    totals = []
    for _ in range(300):
        state = integrator.step(system, state, provider)
        totals.append(state.kinetic_energy(system.masses) + state.energy)
    return float(np.ptp(totals))


def test_dsf_conserves_energy_far_better_than_a_plain_coulomb_cutoff():
    """A 27-water box, 4.5 angstrom cutoff, 150 fs NVE: plain Coulomb jumps whenever a pair
    crosses the cutoff; DSF goes smoothly to zero there."""
    plain, dsf = _nve_total_energy_range("plain"), _nve_total_energy_range("dsf")
    assert dsf < 0.2 * plain
```

(`_combinations`, `_sqrt`, `_ethanol_box`, `COULOMB_EV_ANGSTROM_PER_E2`, `System`, `State`, `Cell` are already defined or imported in `tests/test_uff.py` by Stage A.)

- [ ] **Step 2: Run them and watch them fail**

Run: `PYTEST tests/test_uff.py -q -k "dsf or coulomb_options or coulomb_keys"`
Expected: failures with `TypeError: ... unexpected keyword argument 'coulomb'` (and the TOML test with `AttributeError: ... 'coulomb'`).

- [ ] **Step 3: Implement**

`gqteaMD/forces/uff.py`:
- Imports: `from gqteaMD.forces.pair_kernels import coulomb_dsf, coulomb_plain, pair_displacements, reduce_pairs, uff_lennard_jones`.
- Module constant next to `LJ_CUTOFF_MODES`: `COULOMB_METHODS = {"plain", "dsf"}`.
- Constructor: add parameters `coulomb: str = "plain"` and `dsf_alpha_per_angstrom: float = 0.2` after `neighbor_skin_angstrom`; store `self.coulomb = str(coulomb).strip().lower()` and `self.dsf_alpha_per_angstrom = float(dsf_alpha_per_angstrom)`; at the end of the validation block add:

```python
        if self.coulomb not in COULOMB_METHODS:
            raise ValueError(f"UFF coulomb must be one of {sorted(COULOMB_METHODS)}")
        if self.coulomb == "dsf" and self.cutoff_angstrom is None:
            raise ValueError('UFF coulomb = "dsf" requires cutoff_angstrom')
        if self.dsf_alpha_per_angstrom < 0.0:
            raise ValueError("UFF dsf_alpha_per_angstrom must be non-negative")
```

- `compute` metadata: add `"coulomb": self.coulomb,` and `"dsf_alpha_per_angstrom": self.dsf_alpha_per_angstrom,` after `"electrostatic_14_scale"`.
- `_compute_electrostatics`: replace the `pair_energy, pair_force = coulomb_plain(...)` line with:

```python
        charge_products = scale * charges[i] * charges[j]
        if self.coulomb == "dsf":
            assert self.cutoff_angstrom is not None  # checked in the constructor
            pair_energy, pair_force = coulomb_dsf(d, charge_products, self.dsf_alpha_per_angstrom, self.cutoff_angstrom)
        else:
            pair_energy, pair_force = coulomb_plain(d, charge_products)
```

`gqteaMD/cli.py`, `_build_uff_force_provider`: add to the `UFFForceProvider(...)` call, after `neighbor_skin_angstrom=...`:

```python
        coulomb=str(provider_config.get("coulomb", "plain")),
        dsf_alpha_per_angstrom=float(provider_config.get("dsf_alpha_per_angstrom", 0.2)),
```

- [ ] **Step 4: Run the tests and watch them pass**

Run: `PYTEST tests/test_uff.py tests/test_cli.py -q` → all pass. Then `PYTEST -q`: 289 passed (282 + 7).

- [ ] **Step 5: Commit**

```bash
git add gqteaMD/forces/uff.py gqteaMD/cli.py tests/test_uff.py
git commit -m "UFF: damped shifted-force Coulomb (coulomb = \"dsf\") for periodic polar liquids

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Measurement, docs, companion GUI

**Files:**
- Modify: `USER_MANUAL.md` (UFF section; install package list ~line 86), then regenerate `docs/manual.html`, `docs/USER_MANUAL.md`; `README.md` (~line 59); `CHANGELOG.md`; `CLAUDE.md`
- Modify: `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (branch `gqteamd-dsf-coulomb`)
- Commit: also `design/2026-12-01-npt-stage-b-dsf-coulomb-plan.md`

- [ ] **Step 1: Measure** — write `$SCRATCH/dsf_water.py` (`$SCRATCH` = `/mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad`):

```python
"""Total-energy range of a 27-water box (4.5 A cutoff, 0.5 fs, 150 fs NVE): plain vs DSF Coulomb."""
import sys

sys.path.insert(0, "/mnt/c/gqteaMD/venv/src/tests")
from test_uff import _nve_total_energy_range  # noqa: E402

for method in ("plain", "dsf"):
    print(f"{method}: total-energy range {_nve_total_energy_range(method) * 1000:.1f} meV")
```

Run it in WSL (env active, from the repo root) and note both numbers (call them P and Q, in meV).

- [ ] **Step 2: Manual, UFF section** — in the UFF TOML example, after `electrostatics = true`, add:

```toml
# Coulomb method: "plain" (default; the bare 1/r cut at cutoff_angstrom) or
# "dsf" (damped shifted force; needs cutoff_angstrom; for periodic liquids).
coulomb = "plain"
dsf_alpha_per_angstrom = 0.2
```

and after the `electrostatics` field description add:

```markdown
- `coulomb`: `"plain"` (the default) cuts the bare Coulomb interaction at
  `cutoff_angstrom`, so the energy jumps whenever a pair crosses the cutoff.
  `"dsf"` uses the damped shifted-force potential of Fennell and Gezelter
  (J. Chem. Phys. 124, 234104, 2006): a screened `erfc(alpha r)/r` with energy
  and force both going smoothly to zero at the cutoff. Use it for periodic
  polar liquids such as water boxes; it needs `cutoff_angstrom`. Measured on a
  27-water box (4.5 angstrom cutoff, 0.5 fs, 150 fs NVE): the total energy
  varied by P meV with `"plain"` and Q meV with `"dsf"`.
- `dsf_alpha_per_angstrom`: the damping parameter alpha of `"dsf"` in 1/angstrom
  (default `0.2`, a common choice with 9-12 angstrom cutoffs). `0` gives the
  undamped shifted-force Coulomb potential.
```

(Replace P and Q with Step 1's numbers.)

- [ ] **Step 3: Manual and README, package lists** — in `USER_MANUAL.md` (~line 86, the list of packages with `numpy` and `cclib`) add `scipy` after `cclib`; in `README.md` line 59 change "Python 3.12, NumPy, cclib, ASE" to "Python 3.12, NumPy, SciPy, cclib, ASE".

- [ ] **Step 4: Regenerate the site manual** — WSL, env active: `python tools/site/make_manual.py`.

- [ ] **Step 5: CHANGELOG** — under `## Unreleased` → `### Added`, add first:

```markdown
- UFF damped shifted-force Coulomb: `[force_provider] coulomb = "dsf"` with
  `dsf_alpha_per_angstrom` (default 0.2) and a cutoff. Energy and force go smoothly to zero at
  the cutoff, so periodic polar liquids conserve energy: on a 27-water box the NVE total energy
  varied by Q meV instead of P meV with the plain cutoff. `coulomb = "plain"` stays the default.
  SciPy (`erfc`) becomes a declared dependency; it was already in the locked environment.
```

and under `### Changed` add:

```markdown
- UFF computes its nonbonded pairs once per force call for both Lennard-Jones and Coulomb, and
  the classical provider reports its neighbor list in the metadata like UFF.
```

- [ ] **Step 6: CLAUDE.md**
  - Overview: "numpy, cclib, ase, the `xtb` executable and xtb-python all come from conda" → "numpy, scipy, cclib, ase, the `xtb` executable and xtb-python all come from conda".
  - Architecture `forces/` entry: "`pair_kernels.py` (vectorized LJ/Coulomb kernels;" → "`pair_kernels.py` (vectorized LJ, plain and damped-shifted-force Coulomb kernels;".
  - Gotchas: "The UFF neighbor-list skin does **not** count" → "The neighbor-list skin (classical and UFF) does **not** count".
  - Test count: 289.

- [ ] **Step 7: Companion GUI** (separate repo; Windows Git via the Bash tool for git; WSL Python for `py_compile`)

```bash
cd /c/AJCamargo/gqteaWinToga/venv/src && git checkout main && git checkout -b gqteamd-dsf-coulomb
```

In `gqteaMDinputBuilder.py`:
- Class constants: after `UFF_LJ_CUTOFF_CHOICES = ["plain", "shift"]` add `UFF_COULOMB_CHOICES = ["plain", "dsf"]`.
- `generate_toml`, UFF branch, right after the `lj_cutoff_mode` line add:

```python
            coulomb = (payload.get("uff_coulomb", "plain") or "plain").strip().lower()
            if coulomb not in self.UFF_COULOMB_CHOICES:
                raise ValueError(f"Unsupported UFF Coulomb method: {coulomb}")
            lines.append(f"coulomb = {self.toml_string(coulomb)}")
            if coulomb == "dsf":
                if cutoff is None:
                    raise ValueError("UFF DSF Coulomb requires a cutoff.")
                alpha = self.parse_float(payload.get("uff_dsf_alpha", "0.2"), "UFF DSF alpha")
                lines.append(f"dsf_alpha_per_angstrom = {alpha}")
```

  (check that the UFF branch names its parsed cutoff `cutoff`, as the classical branch does; if it uses another name, use that.)
- UI, UFF branch, after `self.force_options_container.add(scale_row)` add:

```python
            coulomb_row = toga.Box(style=Pack(direction=ROW, margin_bottom=6))
            coulomb_row.add(toga.Label("Coulomb", style=Pack(width=130, margin_top=6)))
            self.uff_coulomb_selection = toga.Selection(
                items=self.builder.UFF_COULOMB_CHOICES,
                value="plain",
                style=Pack(width=90, margin_right=8),
            )
            self.uff_dsf_alpha_input = toga.TextInput(value="0.2", placeholder="DSF alpha 1/A", style=Pack(width=100))
            coulomb_row.add(self.uff_coulomb_selection)
            coulomb_row.add(self.uff_dsf_alpha_input)
            self.force_options_container.add(coulomb_row)
```

- Payload, UFF branch, after the `uff_lj_cutoff_mode` line add:

```python
            payload["uff_coulomb"] = self.uff_coulomb_selection.value or "plain"
            payload["uff_dsf_alpha"] = self.uff_dsf_alpha_input.value or "0.2"
```

- `MANUAL_SUMMARY`: after the `[force_provider]` line add `"- UFF coulomb = \"dsf\" (damped shifted force, needs cutoff_angstrom) for periodic polar liquids; dsf_alpha_per_angstrom default 0.2.\n"`.

Check: `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && python -m py_compile /mnt/c/AJCamargo/gqteaWinToga/venv/src/gqteaMDinputBuilder.py && echo compiled'` → `compiled`; `git diff --stat` (Windows Git) shows only `gqteaMDinputBuilder.py`.

- [ ] **Step 8: Full suite, then commit both repos**

Run `PYTEST -q` → 289 passed.

```bash
cd /c/gqteaMD/venv/src && git add USER_MANUAL.md docs/manual.html docs/USER_MANUAL.md README.md CHANGELOG.md CLAUDE.md design/2026-12-01-npt-stage-b-dsf-coulomb-plan.md
git commit -m "docs: UFF damped shifted-force Coulomb; SciPy in the package lists; Stage B plan

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
cd /c/AJCamargo/gqteaWinToga/venv/src && git add gqteaMDinputBuilder.py
git commit -m "gqteaMDinputBuilder: UFF damped shifted-force Coulomb option

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 9: Ask the owner before merging** `npt-stage-b` (fast-forward) and `gqteamd-dsf-coulomb` (`--no-ff`) into their `main`, and before pushing.
