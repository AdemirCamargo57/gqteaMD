# Classical Force Field Stage D2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the `classical` provider periodic and OPLS dihedrals, AMBER-style impropers, `X` wildcards with most-specific matching, `missing_dihedrals`, and a shifted-LJ cutoff option; add an OPLS-AA ethane example; then bring the input-builder GUI up to the D1+D2 schema.

**Architecture:** `forces/geometry.py` gains a vectorized dihedral angle with its Blondel-Karplus gradient and a `periodic_torsions` term (UFF's scalar `_dihedral_gradient` becomes a wrapper). The type tables move to a new `forces/classical_types.py` with wildcard matching; the provider generates dihedrals and impropers from the bond graph on the first force call and evaluates them with `periodic_torsions`. `classical_params.py` reads `dihedral_types`, `improper_types`, `missing_dihedrals`, `lj_cutoff_mode`.

**Tech Stack:** Python 3.12, NumPy, pytest; conda env `gqteamd-dev` in WSL. GUI: Toga app in a separate repo (validated without Toga).

**Spec:** `design/2026-12-01-classical-force-field-design.md` — sections "Energy terms and conventions" (dihedral, OPLS, improper rows), "TOML schema" (dihedral, improper, wildcard rules), "Testing", "Examples and docs", "Stages" (D2, GUI), and the "Addendum" (shifted LJ, non-finite values, duplicate bonds).

## Global Constraints

- Run Python, tests and tools ONLY in WSL: `wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && <command>'`. Never run `python` on the Windows side (not even an empty `python -`). Git runs on the Windows side (Git Bash, `cd /c/gqteaMD/venv/src && git ...`).
- Internal units: angstrom, eV, radians inside the code; the TOML gives energies in `energy_unit`, angles and phases in degrees. All conversion constants from `gqteaMD/core/units.py`.
- `System`/`State` are frozen.
- Compatibility: `tests/test_force_regression.py` (legacy classical and UFF, 1e-12 against `tests/data/force_baseline.npz`) must stay green; NEVER regenerate the baseline. UFF results stay identical; `tests/test_uff.py` runs unchanged.
- Dihedral form `sum_n k_n [1 + cos(n phi - delta_n)]`, integer `n` 1-6, `phase` in degrees; OPLS `opls = [V1, V2, V3, V4]` means `1/2 [V1(1+cos phi) + V2(1-cos 2phi) + V3(1+cos 3phi) + V4(1-cos 4phi)]`, converted to periodic terms with k = V/2, phase 0 for n = 1, 3 and 180 degrees for n = 2, 4. Impropers use the periodic form on (i, j, k, l) with the central atom third.
- Wildcards: `X` matches any type; dihedral keys match in either direction; the most specific key (fewest `X`) wins; two different keys tied at the best specificity is an error naming both. Impropers: tried on every atom with exactly three bonded neighbors, center third, the three neighbors ordered by type name (ties by atom index), first and second neighbors at positions 1 and 2, the third at position 4; applied only where an `improper_types` key matches (no reversal).
- No `dihedral_types` table: no dihedral term. A dihedral with no match: an error naming the key and atoms, unless `missing_dihedrals = "zero"`.
- `lj_cutoff_mode = "plain"` (default) | `"shift"`; shift needs `cutoff_angstrom` and cannot be combined with `tail_correction`; it does not switch the force-field mode.
- Error messages of the classical provider name it ("Classical ..."); existing messages that tests match stay word for word.
- No new dependencies. LF line endings. Tests prefer physics checks (finite differences, virial vs box strain, energy conservation, analytic values).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never add `.superpowers/` or scratch files. Do not merge or push.

## File Structure

| File | Responsibility | Task |
|---|---|---|
| `gqteaMD/forces/geometry.py` | + `dihedral_angles`, `periodic_torsions`; `harmonic_angles` uses the atan2 form | 1 |
| `gqteaMD/forces/uff.py` | `_dihedral_gradient` wraps `dihedral_angles` | 1 |
| `tests/test_geometry.py` | dihedral tests | 1 |
| `gqteaMD/forces/classical.py` | `lj_cutoff_mode`; dihedral and improper terms; duplicate bonds in force-field mode | 2, 4 |
| `gqteaMD/forces/classical_types.py` (new) | `ClassicalTypeTables` (moved here, re-exported by classical.py), wildcard matching | 3 |
| `gqteaMD/forces/classical_params.py` | `lj_cutoff_mode`, `dihedral_types`, `improper_types`, `missing_dihedrals`, non-finite refusal | 2, 5 |
| `tests/test_classical_force_field.py`, `tests/test_classical_params.py`, `tests/test_classical_types.py` (new) | tests | 2-6 |
| `tools/make_ethane_box.py`, `examples/ethane_box.xyz`, `examples/classical_ethane_opls_npt.toml`, `tests/test_examples_npt.py` | ethane example | 6 |
| `USER_MANUAL.md` (+ site copies), `CLAUDE.md`, `CHANGELOG.md`, `README.md` | docs | 7 |
| `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (separate repo) | GUI | 8 |

---

### Task 1: Vectorized dihedrals in geometry.py

**Files:**
- Modify: `gqteaMD/forces/geometry.py`, `gqteaMD/forces/uff.py` (`_dihedral_gradient`, about line 978)
- Test: `tests/test_geometry.py`, `tests/test_uff.py` (unchanged), `tests/test_force_regression.py`

**Interfaces:**
- Produces:
  - `dihedral_angles(cell, positions, i, j, k, l, label="Classical") -> tuple[np.ndarray, np.ndarray, np.ndarray]`: `phi` (m,) in (-pi, pi] (the convention of UFF's `_dihedral_rad`: trans = pi), `gradient` (m, 4, 3) = dphi/dr for atoms i, j, k, l (zero rows where the angle is undefined: three atoms collinear), and `valid` (m,) bool. A zero central bond raises `ValueError(f"{label} dihedral has zero central-bond distance")`.
  - `periodic_torsions(cell, positions, i, j, k, l, k_const, n, phase, label="Classical") -> tuple[float, np.ndarray, np.ndarray]`: energy `sum k [1 + cos(n phi - phase)]`, forces (N, 3), virial (3, 3) = sum over each term's atoms of (x_a - x_j) (x) F_a with the minimum-image chain. One row per term (a dihedral with several terms has several rows).
  - `harmonic_angles` keeps its signature; theta now from `arctan2(|u x v|, u . v)`.

- [ ] **Step 1: Failing tests** — append to `tests/test_geometry.py`:

```python
from gqteaMD.forces.geometry import dihedral_angles, periodic_torsions

DIHEDRAL_POSITIONS = np.array([
    [3.0, 4.0, 5.0], [3.9, 4.3, 5.2], [4.6, 5.2, 4.8], [5.7, 5.0, 5.3],   # one chain
    [11.6, 6.0, 6.0], [0.45, 6.3, 6.2], [1.2, 7.1, 5.6], [2.1, 7.0, 6.4],  # straddles x = 0 / 12
])
QUADS = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [3, 2, 1, 0]])


def test_dihedral_angles_match_the_uff_scalar_form():
    from gqteaMD.core.state import System
    from gqteaMD.forces.uff import _dihedral_gradient_scalar_reference as reference

    phi, gradient, valid = dihedral_angles(CELL, DIHEDRAL_POSITIONS, *QUADS.T)
    system = System(["A"] * 8, np.ones(8), CELL)
    assert valid.all()
    for row, quad in enumerate(QUADS):
        ref_phi, ref_gradient = reference(system, DIHEDRAL_POSITIONS, tuple(quad))
        assert phi[row] == pytest.approx(ref_phi, abs=1e-12)
        np.testing.assert_allclose(gradient[row], ref_gradient, atol=1e-12)
    assert phi[2] == pytest.approx(phi[0], abs=1e-12)  # i-j-k-l and l-k-j-i: same angle


def test_trans_is_pi_and_cis_is_zero():
    trans = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, -1.0, 0.0]]) + 5.0
    cis = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.0, 0.0]]) + 5.0
    one = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    assert abs(dihedral_angles(CELL, trans, *one)[0][0]) == pytest.approx(np.pi, abs=1e-12)
    assert dihedral_angles(CELL, cis, *one)[0][0] == pytest.approx(0.0, abs=1e-12)


def _torsion_energy(positions):
    i, j, k, l = (np.repeat(QUADS[:2, c], 2) for c in range(4))  # two terms per dihedral
    k_const = np.array([0.05, -0.02, 0.03, 0.01])
    n = np.array([1, 3, 2, 3])
    phase = np.radians([0.0, 180.0, 180.0, 30.0])
    return periodic_torsions(CELL, positions, i, j, k, l, k_const, n, phase)


def test_torsion_forces_are_minus_the_energy_gradient():
    _e, forces, _w = _torsion_energy(DIHEDRAL_POSITIONS)
    h = 1.0e-6
    numeric = np.zeros_like(DIHEDRAL_POSITIONS)
    for a in range(len(DIHEDRAL_POSITIONS)):
        for axis in range(3):
            plus, minus = DIHEDRAL_POSITIONS.copy(), DIHEDRAL_POSITIONS.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            numeric[a, axis] = -(_torsion_energy(plus)[0] - _torsion_energy(minus)[0]) / (2 * h)
    np.testing.assert_allclose(forces, numeric, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


def test_torsion_virial_matches_the_box_strain_derivative():
    provider = SimpleNamespace(compute=lambda system, state: SimpleNamespace(energy=_torsion_energy_in(system, state)))
    system = System(["A"] * 8, np.ones(8), CELL)
    state = State(DIHEDRAL_POSITIONS, np.zeros_like(DIHEDRAL_POSITIONS), np.zeros_like(DIHEDRAL_POSITIONS))
    virial = _torsion_energy(DIHEDRAL_POSITIONS)[2]
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(virial, virial.T, atol=1e-12)


def _torsion_energy_in(system, state):
    i, j, k, l = (np.repeat(QUADS[:2, c], 2) for c in range(4))
    return periodic_torsions(system.cell, state.positions, i, j, k, l, np.array([0.05, -0.02, 0.03, 0.01]),
                             np.array([1, 3, 2, 3]), np.radians([0.0, 180.0, 180.0, 30.0]))[0]


def test_collinear_atoms_give_no_force_and_no_nan():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 1.0, 0.0]]) + 5.0
    one = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]
    _phi, gradient, valid = dihedral_angles(CELL, line, *one)
    assert not valid[0] and not gradient.any()
    energy, forces, virial = periodic_torsions(CELL, line, *one, np.array([0.1]), np.array([3]), np.array([0.0]))
    assert np.isfinite(energy) and not forces.any() and not virial.any()


def test_zero_central_bond_is_an_error():
    bad = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]) + 5.0
    with pytest.raises(ValueError, match="Classical dihedral has zero central-bond distance"):
        dihedral_angles(CELL, bad, np.array([0]), np.array([1]), np.array([2]), np.array([3]))


def test_empty_torsion_list_gives_zero():
    none = np.array([], dtype=int)
    energy, forces, virial = periodic_torsions(CELL, DIHEDRAL_POSITIONS, none, none, none, none,
                                               np.array([]), np.array([], dtype=int), np.array([]))
    assert energy == 0.0 and not forces.any() and not virial.any()


def test_angles_near_linear_keep_their_precision():
    """theta = 179.999 degrees: the atan2 form gives it to ~1e-12 rad (arccos loses ~1e-8)."""
    theta = np.radians(179.999)
    positions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [np.cos(theta), np.sin(theta), 0.0]]) + 5.0
    k_const, theta0 = np.array([2.0]), np.array([np.radians(170.0)])
    energy = harmonic_angles(CELL, positions, np.array([0]), np.array([1]), np.array([2]), k_const, theta0)[0]
    assert energy == pytest.approx(0.5 * 2.0 * (theta - theta0[0]) ** 2, rel=1e-10)
```

`DIHEDRAL_POSITIONS` coordinates must not be exactly collinear for any three consecutive atoms of the quads (they are not). `CELL` is the module's existing 12 A cell; `SimpleNamespace`, `System`, `State`, `strain_virial_diagonal` are already imported at the top of the file (Task D1); import what is missing at the top.

`_dihedral_gradient_scalar_reference` is the current scalar UFF function, renamed and kept in `uff.py` as the test reference (Step 3). Run: FAIL (`ImportError: cannot import name 'dihedral_angles'`).

- [ ] **Step 2: Implement in `geometry.py`**

```python
def dihedral_angles(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, l: np.ndarray,
    label: str = "Classical",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dihedral angles phi of i-j-k-l (trans = pi) and dphi/dr for the four atoms.

    Minimum-image chain: i and k relative to j, l relative to k. The gradient is the closed form
    of Blondel and Karplus (J. Comput. Chem. 17, 1132, 1996): with F = r_i - r_j, G = r_j - r_k,
    H = r_l - r_k, A = F x G, B = H x G, dphi/dr_i = -|G|/A^2 A, dphi/dr_l = |G|/B^2 B, and the
    central atoms take the rest (no net force, no torque). phi is computed exactly as UFF's
    _dihedral_rad does. Where three atoms are (nearly) collinear the gradient is undefined: it is
    zero there and valid is False (UFF then skips the force, as before).
    """
    m = len(i)
    if m == 0:
        return np.zeros(0), np.zeros((0, 4, 3)), np.zeros(0, dtype=bool)
    p_j = positions[j]
    p_i = p_j + cell.minimum_image_displacement(positions[i] - p_j)
    p_k = p_j + cell.minimum_image_displacement(positions[k] - p_j)
    p_l = p_k + cell.minimum_image_displacement(positions[l] - p_k)
    f, g, h = p_i - p_j, p_j - p_k, p_l - p_k
    g_norm = np.sqrt(np.einsum("pk,pk->p", g, g))
    if np.any(g_norm == 0.0):
        raise ValueError(f"{label} dihedral has zero central-bond distance")
    b1_unit = -g / g_norm[:, None]
    v = f - np.einsum("pk,pk->p", f, b1_unit)[:, None] * b1_unit
    w = h - np.einsum("pk,pk->p", h, b1_unit)[:, None] * b1_unit
    x = np.einsum("pk,pk->p", v, w)
    y = np.einsum("pk,pk->p", np.cross(b1_unit, v), w)
    a, b = np.cross(f, g), np.cross(h, g)
    a2, b2 = np.einsum("pk,pk->p", a, a), np.einsum("pk,pk->p", b, b)
    valid = (a2 >= 1.0e-20) & (b2 >= 1.0e-20)
    phi = np.arctan2(y, x)  # atan2(0, 0) = 0 where v or w vanishes: UFF's _dihedral_rad exactly
    gradient = np.zeros((m, 4, 3))
    safe_a2, safe_b2 = np.where(valid, a2, 1.0), np.where(valid, b2, 1.0)
    grad_i = -(g_norm / safe_a2)[:, None] * a
    grad_l = (g_norm / safe_b2)[:, None] * b
    fg = (np.einsum("pk,pk->p", f, g) / (safe_a2 * g_norm))[:, None]
    hg = (np.einsum("pk,pk->p", h, g) / (safe_b2 * g_norm))[:, None]
    gradient[:, 0] = grad_i
    gradient[:, 1] = -grad_i + fg * a - hg * b
    gradient[:, 2] = -grad_l - fg * a + hg * b
    gradient[:, 3] = grad_l
    gradient[~valid] = 0.0
    return phi, gradient, valid


def periodic_torsions(
    cell: Cell, positions: np.ndarray, i: np.ndarray, j: np.ndarray, k: np.ndarray, l: np.ndarray,
    k_const: np.ndarray, n: np.ndarray, phase: np.ndarray, label: str = "Classical",
) -> tuple[float, np.ndarray, np.ndarray]:
    """sum k [1 + cos(n phi - phase)] over torsion terms (one row per term)."""
    natoms = len(positions)
    if len(i) == 0:
        return 0.0, np.zeros((natoms, 3)), np.zeros((3, 3))
    phi, gradient, _valid = dihedral_angles(cell, positions, i, j, k, l, label)
    argument = n * phi - phase
    energy = k_const * (1.0 + np.cos(argument))
    d_energy = -k_const * n * np.sin(argument)  # dE/dphi
    term_forces = -d_energy[:, None, None] * gradient  # (m, 4, 3)
    forces = np.zeros((natoms, 3))
    for slot, atoms in enumerate((i, j, k, l)):
        forces += _scatter(natoms, atoms, term_forces[:, slot])
    p_j = positions[j]
    r_ji = cell.minimum_image_displacement(positions[i] - p_j)
    r_jk = cell.minimum_image_displacement(positions[k] - p_j)
    r_jl = r_jk + cell.minimum_image_displacement(positions[l] - positions[k])
    virial = r_ji.T @ term_forces[:, 0] + r_jk.T @ term_forces[:, 2] + r_jl.T @ term_forces[:, 3]
    return float(np.sum(energy)), forces, virial
```

Note `r_jl` must be built through k exactly as `dihedral_angles` builds `p_l` (chain j -> k -> l), so the virial is consistent with the forces. In `harmonic_angles`, replace `cosine`/`theta` by: `cross = np.cross(u, v)`, `sine_raw = sqrt(sum(cross^2)) / (|u||v|)`, `cosine = dot / (|u||v|)`, `theta = np.arctan2(sine_raw, cosine)`; keep `sine = np.maximum(sine_raw, MINIMUM_SIN_ANGLE)` for the force prefactor and the force formula unchanged.

- [ ] **Step 3: UFF wrapper** — in `uff.py` rename the current `_dihedral_gradient` to `_dihedral_gradient_scalar_reference` (unchanged body, docstring: "The scalar form, kept as the reference of the vectorized geometry.dihedral_angles in the tests.") and add:

```python
def _dihedral_gradient(system, positions, torsion):
    """The dihedral angle and its gradient for one torsion (geometry.dihedral_angles for one row)."""
    i, j, k, l = (np.array([atom]) for atom in torsion)
    phi, gradient, valid = dihedral_angles(system.cell, positions, i, j, k, l, label="UFF")
    return float(phi[0]), (gradient[0] if valid[0] else None)
```

UFF's `_dihedral_rad` stays (its tests use it). If the regression test fails above 1e-12 after this change, stop and report (do not loosen the test).

- [ ] **Step 4: Run** `tests/test_geometry.py tests/test_uff.py tests/test_force_regression.py tests/test_classical_force_field.py`, then the full suite. All pass.

- [ ] **Step 5: Commit** — `git add gqteaMD/forces/geometry.py gqteaMD/forces/uff.py tests/test_geometry.py` — "geometry: vectorized dihedral angles and periodic torsions; atan2 angles; UFF uses them".

---

### Task 2: Shifted Lennard-Jones cutoff (`lj_cutoff_mode`)

**Files:**
- Modify: `gqteaMD/forces/classical.py`, `gqteaMD/forces/classical_params.py`
- Test: `tests/test_classical_force_field.py`, `tests/test_classical_params.py`

**Interfaces:**
- Produces: `ClassicalForceProvider(..., lj_cutoff_mode: str = "plain")` (public attribute; `LJ_CUTOFF_MODES = {"plain", "shift"}` in classical.py); metadata `"lj_cutoff_mode"`; TOML key `lj_cutoff_mode` read by `build_classical_provider` (both modes).

Rules: `"shift"` subtracts, for every LJ pair inside the cutoff, `scale * 4 eps [(sigma/rc)^12 - (sigma/rc)^6]` from the energy (forces unchanged). Errors: `ValueError("Classical lj_cutoff_mode must be one of ['plain', 'shift']")`, `ValueError('Classical lj_cutoff_mode = "shift" requires cutoff_angstrom')`, `ValueError('Classical tail_correction cannot be combined with lj_cutoff_mode = "shift"')`.

- [ ] **Step 1: Failing tests** — append to `tests/test_classical_force_field.py`:

```python
def test_shifted_lj_moves_only_the_energy():
    from gqteaMD.forces.pair_kernels import lennard_jones_12_6

    system, state, bonds, angles, n = _water_box()
    common = dict(angles=angles, charges=[-0.834, 0.417, 0.417] * n, coulomb="dsf", cutoff_angstrom=6.0,
                  nonbonded_exclusions="exclude_12_13")
    plain = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, **common)
    shifted = ClassicalForceProvider(["OW", "HW", "HW"] * n, bonds, TIP3P_LJ, lj_cutoff_mode="shift", **common)
    a, b = plain.compute(system, state), shifted.compute(system, state)
    np.testing.assert_array_equal(a.forces, b.forces)
    np.testing.assert_array_equal(a.virial, b.virial)
    pairs = plain._nonbonded_pairs(system, state, plain.topology)
    count = int(np.count_nonzero(pairs.lj_scale != 0.0))  # O-O pairs inside the cutoff (all scale 1 here)
    u_rc, _ = lennard_jones_12_6(np.array([[6.0, 0.0, 0.0]]), np.array([0.0066]), np.array([3.1507]))
    assert b.metadata["lennard_jones_energy"] - a.metadata["lennard_jones_energy"] == pytest.approx(-count * u_rc[0], rel=1e-10)
    assert b.metadata["lj_cutoff_mode"] == "shift"


def test_shifted_lj_energy_is_continuous_at_the_cutoff():
    system = System(["Ar", "Ar"], np.array([39.948, 39.948]), Cell(20.0, 20.0, 20.0))
    provider = ClassicalForceProvider(["Ar", "Ar"], [], {"Ar": LennardJonesType(0.0104, 3.40)},
                                      cutoff_angstrom=8.5, lj_cutoff_mode="shift")
    at = provider.compute(system, _state([[1.0, 1.0, 1.0], [9.5, 1.0, 1.0]])).energy
    assert at == pytest.approx(0.0, abs=1e-15)


def test_shift_options_are_checked():
    lj = {"Ar": LennardJonesType(0.0104, 3.40)}
    with pytest.raises(ValueError, match=r"Classical lj_cutoff_mode must be one of \['plain', 'shift'\]"):
        ClassicalForceProvider(["Ar"], [], lj, cutoff_angstrom=8.0, lj_cutoff_mode="switch")
    with pytest.raises(ValueError, match='Classical lj_cutoff_mode = "shift" requires cutoff_angstrom'):
        ClassicalForceProvider(["Ar"], [], lj, lj_cutoff_mode="shift")
    with pytest.raises(ValueError, match='Classical tail_correction cannot be combined with lj_cutoff_mode = "shift"'):
        ClassicalForceProvider(["Ar"], [], lj, cutoff_angstrom=8.0, tail_correction=True, lj_cutoff_mode="shift")
```

Append to `tests/test_classical_params.py`:

```python
def test_lj_cutoff_mode_is_read_in_both_modes():
    config = _tip3p()
    config.update({"cutoff_angstrom": 6.0, "lj_cutoff_mode": "shift"})
    assert build_classical_provider(config, SYMBOLS).lj_cutoff_mode == "shift"
    legacy = {"type": "classical", "cutoff_angstrom": 6.0, "lj_cutoff_mode": "shift",
              "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}}
    provider = build_classical_provider(legacy, SYMBOLS)
    assert provider.lj_cutoff_mode == "shift" and provider.nonbonded_exclusions is None
```

Run: FAIL (`unexpected keyword argument 'lj_cutoff_mode'`).

- [ ] **Step 2: Implement.** Constructor keyword + checks (after the cutoff/tail checks). In `_compute_lennard_jones`, after `pair_energy, pair_force = lennard_jones_12_6(d, epsilon, sigma)`:

```python
        if self.lj_cutoff_mode == "shift":
            ratio6 = (sigma / self.cutoff_angstrom) ** 6
            pair_energy = pair_energy - 4.0 * epsilon * (ratio6 * ratio6 - ratio6)
```

Metadata `"lj_cutoff_mode": self.lj_cutoff_mode`. In `classical_params.build_classical_provider` pass `lj_cutoff_mode=str(provider_config.get("lj_cutoff_mode", "plain")).strip().lower()`. Class docstring: one sentence on the shift.

- [ ] **Step 3: Run** the two test files, `tests/test_force_regression.py`, then the full suite. All pass (legacy default "plain" leaves the baseline untouched).

- [ ] **Step 4: Commit** — "classical: lj_cutoff_mode = \"shift\" (LJ energy zero at the cutoff, forces unchanged)".

---

### Task 3: Type tables with dihedrals, impropers and wildcards (`classical_types.py`)

**Files:**
- Create: `gqteaMD/forces/classical_types.py`, `tests/test_classical_types.py`
- Modify: `gqteaMD/forces/classical.py` (remove `ClassicalTypeTables`, import and re-export it from `classical_types`)

**Interfaces:**
- Produces (`gqteaMD.forces.classical_types`):
  - `WILDCARD = "X"`, `MISSING_DIHEDRAL_POLICIES = {"error", "zero"}`, type alias `TorsionTerms = tuple[tuple[float, int, float], ...]` (k in eV, n, phase in rad).
  - `match_torsion(table: dict[tuple[str, str, str, str], TorsionTerms] | None, names: tuple[str, str, str, str], table_name: str, reverse: bool) -> TorsionTerms | None`.
  - `ClassicalTypeTables` (frozen dataclass): `bond_types` (default `{}`), `angle_types` (default None), `dihedral_types: dict[...] | None = None`, `improper_types: dict[...] | None = None`, `missing_dihedrals: str = "error"`; methods `bond(a, b)`, `angle(a, b, c)` (unchanged behavior), `dihedral(a, b, c, d) -> TorsionTerms | None` (`match_torsion(..., "dihedral_types", reverse=True)`), `improper(a, b, c, d) -> TorsionTerms | None` (`reverse=False`).
  - `gqteaMD.forces.classical.ClassicalTypeTables` still importable (re-export).

Matching: a key matches names when every position is `X` or equal; for `reverse=True` a key also matches the reversed names. Specificity = number of non-`X` positions. The best specificity wins; two different keys at the best specificity raise `ValueError(f"Classical {table_name}: {k1} and {k2} match {names} equally well")` with each tuple joined by `-` (k1, k2 in the table's insertion order). A key that matches both directions counts once.

- [ ] **Step 1: Failing tests** — `tests/test_classical_types.py`:

```python
"""Type tables of the classical force field: wildcard matching for dihedrals and impropers."""

import numpy as np
import pytest

from gqteaMD.forces.classical_types import ClassicalTypeTables, match_torsion

T1 = ((0.1, 3, 0.0),)
T2 = ((0.2, 1, np.pi),)
T3 = ((0.3, 2, np.pi),)


def test_exact_key_matches_in_either_direction_for_dihedrals():
    table = {("HC", "CT", "CT", "OH"): T1}
    assert match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T1
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "improper_types", reverse=False) is None


def test_the_most_specific_key_wins():
    table = {("X", "CT", "CT", "X"): T1, ("HC", "CT", "CT", "X"): T2, ("HC", "CT", "CT", "HC"): T3}
    assert match_torsion(table, ("HC", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T3
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T2
    assert match_torsion(table, ("OH", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1


def test_a_tie_between_two_keys_is_an_error():
    table = {("HC", "CT", "CT", "X"): T1, ("X", "CT", "CT", "OH"): T2}
    with pytest.raises(ValueError, match="Classical dihedral_types: HC-CT-CT-X and X-CT-CT-OH match HC-CT-CT-OH equally well"):
        match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True)


def test_a_symmetric_key_matching_both_directions_is_not_a_tie():
    table = {("X", "CT", "CT", "X"): T1}
    assert match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1


def test_no_table_or_no_match_gives_none():
    assert match_torsion(None, ("A", "B", "C", "D"), "dihedral_types", reverse=True) is None
    assert match_torsion({("A", "B", "C", "E"): T1}, ("A", "B", "C", "D"), "dihedral_types", reverse=True) is None


def test_tables_methods():
    tables = ClassicalTypeTables(dihedral_types={("X", "CT", "CT", "X"): T1}, improper_types={("X", "X", "C", "O"): T2})
    assert tables.dihedral("HC", "CT", "CT", "HC") == T1
    assert tables.improper("CT", "N", "C", "O") == T2
    assert tables.improper("O", "N", "C", "CT") is None
    assert ClassicalTypeTables().dihedral("A", "B", "C", "D") is None
    assert tables.missing_dihedrals == "error"


def test_classical_module_still_exports_the_tables():
    from gqteaMD.forces import classical, classical_types

    assert classical.ClassicalTypeTables is classical_types.ClassicalTypeTables
```

Run: FAIL (`ModuleNotFoundError: No module named 'gqteaMD.forces.classical_types'`).

- [ ] **Step 2: Implement** `classical_types.py` (module docstring: "Bonded parameter tables of the classical force field, by atom type, with X wildcards for torsions."), move `ClassicalTypeTables` there (keep its docstring, extend it for the new fields), and in `classical.py` replace the class by `from gqteaMD.forces.classical_types import ClassicalTypeTables  # noqa: F401 (re-exported)`.

```python
def _matches(key: tuple[str, ...], names: tuple[str, ...]) -> bool:
    return all(part == WILDCARD or part == name for part, name in zip(key, names))


def match_torsion(table, names, table_name, reverse):
    """The terms of the most specific key matching names (X matches any type), or None."""
    if not table:
        return None
    best: list[tuple[str, ...]] = []
    best_score = -1
    for key in table:
        if not (_matches(key, names) or (reverse and _matches(key, names[::-1]))):
            continue
        score = sum(part != WILDCARD for part in key)
        if score > best_score:
            best, best_score = [key], score
        elif score == best_score:
            best.append(key)
    if not best:
        return None
    if len(best) > 1:
        raise ValueError(
            f"Classical {table_name}: {'-'.join(best[0])} and {'-'.join(best[1])} match "
            f"{'-'.join(names)} equally well"
        )
    return table[best[0]]
```

- [ ] **Step 3: Run** `tests/test_classical_types.py tests/test_classical_force_field.py tests/test_classical_params.py`, then the full suite. All pass.

- [ ] **Step 4: Commit** — "classical: type tables in classical_types.py with dihedral and improper wildcard matching".

---

### Task 4: Dihedral and improper terms in the provider

**Files:**
- Modify: `gqteaMD/forces/classical.py`
- Test: `tests/test_classical_force_field.py`

**Interfaces:**
- Consumes: `periodic_torsions` (Task 1), `ClassicalTypeTables.dihedral/improper`, `MISSING_DIHEDRAL_POLICIES` (Task 3), `generate_torsions`, `generate_inversions` (topology.py).
- Produces: `ClassicalTopology` gains fields (with empty defaults, after the existing ones): `dihedrals: tuple[tuple[int, int, int, int], ...]`, `impropers: tuple[tuple[int, int, int, int], ...]`, and per-term arrays `dihedral_rows: np.ndarray` (m, 4) int, `dihedral_k`, `dihedral_n` (int), `dihedral_phase`, `improper_rows`, `improper_k`, `improper_n`, `improper_phase`. Metadata gains `dihedral_energy`, `improper_energy`, `dihedral_count`, `improper_count`.

Rules (in `_build_topology`, after the angles):
1. Construction checks of the tables: every term's `n` an integer 1-6 (`ValueError(f"Classical {table} periodicity n must be an integer from 1 to 6")`), `k` and `phase` finite (`ValueError(f"Classical {table} values must be finite numbers")`); `missing_dihedrals` in `MISSING_DIHEDRAL_POLICIES` (`ValueError('Classical missing_dihedrals must be "error" or "zero"')`).
2. If `type_tables.dihedral_types is not None`: for each `(i, j, k, l)` of `generate_torsions(natoms, list(bonds), label="Classical")`, `terms = type_tables.dihedral(types...)`; None and `missing_dihedrals == "error"`: `ValueError(f"Classical dihedral_types has no entry for {a}-{b}-{c}-{d} (needed by atoms {i}-{j}-{k}-{l})")`; None and "zero": skip. A matched dihedral is listed in `dihedrals`; each of its terms with `k != 0` becomes one row.
3. If `type_tables.improper_types is not None`: for each `(center, a, b, c)` of `generate_inversions(natoms, list(bonds), label="Classical")`, order the three neighbors by `(atom_types[atom], atom)`, giving `n1, n2, n3`; the improper is `(n1, n2, center, n3)`; `terms = type_tables.improper(types of that quad)`; None: no improper. Matched ones go to `impropers` and their nonzero terms to the improper rows.
4. In force-field mode (`nonbonded_exclusions` not None) an explicit bond listed twice raises `ValueError(f"Classical bond {i}-{j} is listed twice")` (normalized pair); legacy mode keeps accepting it.
5. `compute` adds `periodic_torsions(...)` for the dihedral rows and the improper rows (forces and virial added like the angles), energies into the total and metadata.

- [ ] **Step 1: Failing tests** — append to `tests/test_classical_force_field.py`:

```python
from gqteaMD.forces.classical_types import ClassicalTypeTables as _Tables  # noqa: E402

KCAL = 0.0433641153087705  # only to build expected values; the code takes units from core/units.py
ETHANE = np.array([
    [0.0, 0.0, 0.7645], [0.0, 0.0, -0.7645],
    *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), 1.1498] for a in (0, 120, 240)],
    *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), -1.1498] for a in (60, 180, 300)],
])
ETHANE_TYPES = ["CT", "CT", "HC", "HC", "HC", "HC", "HC", "HC"]
V3 = 0.300 * KCAL


def _ethane(rotation_deg=0.0, shift=(10.0, 10.0, 10.0)):
    """Staggered ethane (rotation 0); rotating the C1 methyl by 60 degrees eclipses it."""
    positions = ETHANE.copy()
    turn = np.radians(rotation_deg)
    rot = np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    positions[[0, 2, 3, 4]] = positions[[0, 2, 3, 4]] @ rot.T
    system = System(["C", "C"] + ["H"] * 6, np.array([12.011] * 2 + [1.008] * 6), Cell(30.0, 30.0, 30.0))
    return system, _state(positions + np.array(shift))


def _ethane_provider(**options):
    tables = _Tables(
        bond_types={("CT", "CT"): (536.0 * KCAL, 1.529), ("CT", "HC"): (680.0 * KCAL, 1.090)},
        angle_types={("HC", "CT", "HC"): (66.0 * KCAL, np.radians(107.8)),
                     ("CT", "CT", "HC"): (75.0 * KCAL, np.radians(110.7))},
        dihedral_types={("HC", "CT", "CT", "HC"): ((V3 / 2, 3, 0.0),)},
        **options,
    )
    return ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True, type_tables=tables,
                                  nonbonded_exclusions="exclude_12_13")


def test_ethane_eclipsed_minus_staggered_is_nine_v3():
    staggered = _ethane_provider().compute(*_ethane(0.0)).metadata["dihedral_energy"]
    eclipsed = _ethane_provider().compute(*_ethane(60.0)).metadata["dihedral_energy"]
    assert staggered == pytest.approx(0.0, abs=1e-12)
    assert eclipsed - staggered == pytest.approx(9 * V3, rel=1e-9)
    assert _ethane_provider().compute(*_ethane(0.0)).metadata["dihedral_count"] == 9


def test_dihedral_forces_match_finite_differences_across_the_box_face():
    system, state = _ethane(23.0, shift=(29.6, 10.0, 10.0))  # one carbon past x = 30
    state = state.with_updates(positions=state.positions % 30.0)
    provider = _ethane_provider()
    np.testing.assert_allclose(provider.compute(system, state).forces, _numeric_forces(provider, system, state),
                               rtol=1e-6, atol=1e-7)


def test_missing_dihedrals_error_or_zero():
    tables = dict(bond_types={("CT", "CT"): (1.0, 1.529), ("CT", "HC"): (1.0, 1.09)}, dihedral_types={})
    provider = ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True, type_tables=_Tables(**tables),
                                      nonbonded_exclusions="exclude_12_13")
    with pytest.raises(ValueError, match=r"Classical dihedral_types has no entry for HC-CT-CT-HC \(needed by atoms 2-0-1-5\)"):
        provider.compute(*_ethane())
    zero = ClassicalForceProvider(ETHANE_TYPES, [], {}, detect_bonds=True,
                                  type_tables=_Tables(**tables, missing_dihedrals="zero"),
                                  nonbonded_exclusions="exclude_12_13")
    assert zero.compute(*_ethane()).metadata["dihedral_count"] == 0


def _formaldehyde(order=(0, 1, 2, 3), lift=0.0):
    """C (center) with O and two H; ``lift`` pushes C out of the plane (angstrom)."""
    base = {"C": [0.0, 0.0, lift], "O": [1.21, 0.0, 0.0], "H1": [-0.55, 0.94, 0.0], "H2": [-0.55, -0.94, 0.0]}
    names = ["C", "O", "H1", "H2"]
    ordered = [names[a] for a in order]
    types = {"C": "C", "O": "O", "H1": "HA", "H2": "HA"}
    symbols = {"C": "C", "O": "O", "H1": "H", "H2": "H"}
    system = System([symbols[n] for n in ordered], np.array([12.0, 16.0, 1.0, 1.0])[list(order)], Cell(30.0, 30.0, 30.0))
    positions = np.array([base[n] for n in ordered]) + 10.0
    tables = _Tables(bond_types={("C", "O"): (1.0, 1.21), ("C", "HA"): (1.0, 1.09)},
                     improper_types={("X", "X", "C", "O"): ((10.5 * KCAL, 2, np.pi),)})
    provider = ClassicalForceProvider([types[n] for n in ordered], [], {}, detect_bonds=True, type_tables=tables,
                                      nonbonded_exclusions="exclude_12_13")
    return provider, system, _state(positions)


def test_improper_is_zero_when_planar_and_independent_of_atom_order():
    planar = _formaldehyde().__getitem__(0).compute(*_formaldehyde()[1:]).metadata
    assert planar["improper_count"] == 1 and planar["improper_energy"] == pytest.approx(0.0, abs=1e-12)
    energies = []
    for order in [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)]:
        provider, system, state = _formaldehyde(order, lift=0.3)
        energies.append(provider.compute(system, state).metadata["improper_energy"])
    assert energies[0] > 0.0
    np.testing.assert_allclose(energies, energies[0], rtol=1e-12)


def test_improper_forces_match_finite_differences():
    provider, system, state = _formaldehyde(lift=0.3)
    np.testing.assert_allclose(provider.compute(system, state).forces, _numeric_forces(provider, system, state),
                               rtol=1e-6, atol=1e-7)


def test_force_field_virial_with_dihedrals_matches_the_box_strain():
    from virial_checks import strain_virial_diagonal

    system, state = _ethane(23.0, shift=(29.6, 10.0, 10.0))
    state = state.with_updates(positions=state.positions % 30.0)
    provider = _ethane_provider()
    virial = provider.compute(system, state).virial
    np.testing.assert_allclose(np.diag(virial), strain_virial_diagonal(provider, system, state), rtol=1e-6, atol=1e-9)


def test_torsion_table_values_are_checked():
    bad_n = _Tables(dihedral_types={("X", "CT", "CT", "X"): ((0.1, 7, 0.0),)})
    with pytest.raises(ValueError, match="Classical dihedral_types periodicity n must be an integer from 1 to 6"):
        ClassicalForceProvider(ETHANE_TYPES, [], {}, type_tables=bad_n, nonbonded_exclusions="exclude_12_13")
    with pytest.raises(ValueError, match='Classical missing_dihedrals must be "error" or "zero"'):
        ClassicalForceProvider(ETHANE_TYPES, [], {}, type_tables=_Tables(missing_dihedrals="skip"),
                               nonbonded_exclusions="exclude_12_13")


def test_duplicate_explicit_bonds_are_refused_only_in_force_field_mode():
    system, state = _two_waters()
    bonds = [HarmonicBond(0, 1, 48.0, 0.9572), HarmonicBond(1, 0, 48.0, 0.9572)]
    ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}).compute(system, state)  # legacy: allowed
    with pytest.raises(ValueError, match="Classical bond 0-1 is listed twice"):
        ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, nonbonded_exclusions="exclude_12_13").compute(system, state)
```

Note: in `test_improper_is_zero_when_planar...` replace the clumsy `__getitem__` line by unpacking (`provider, system, state = _formaldehyde()`); keep the assertions. The expected atom indices `2-0-1-5` in the missing-dihedral message follow `generate_torsions` order on the detected bonds — if the first generated torsion differs, use the actual first one and say so in the report (the message format is what the test pins). Run: FAIL (`KeyError: 'dihedral_energy'` or similar).

- [ ] **Step 2: Implement** the rules above. Index arrays for the rows are built once in `_ensure_topology` (like `_bond_index`).

- [ ] **Step 3: Run** `tests/test_classical_force_field.py tests/test_classical_types.py tests/test_force_regression.py`, then the full suite.

- [ ] **Step 4: Commit** — "classical: periodic dihedrals and AMBER-ordered impropers from the bond graph; missing_dihedrals".

---

### Task 5: TOML: `dihedral_types`, `improper_types`, `missing_dihedrals`, finite values

**Files:**
- Modify: `gqteaMD/forces/classical_params.py`
- Test: `tests/test_classical_params.py` (the existing refusal case `({"dihedral_types": {}}, "Classical dihedral_types is not supported yet")` is replaced by Task 5's tests: this one existing test case may be removed)

**Interfaces:**
- Consumes: `ClassicalTypeTables` fields (Task 3), `math.radians`, the unit scale of `_energy_unit`.
- Produces: `build_classical_provider` fills `dihedral_types`, `improper_types`, `missing_dihedrals`.

Parsing rules:
- Remove the "not supported yet" refusal. `dihedral_types` and `improper_types` stay force-field keys (`FORCE_FIELD_KEYS` unchanged).
- Keys: 4 names joined by `-`, `X` allowed (`_type_names(table, key, 4)`, message word "four"). `dihedral_types` refuses a key given in both directions (`_check_not_both_directions`); `improper_types` does not reverse.
- Value: a table with exactly one of `terms` / `opls` (`improper_types`: `terms` only).
  - `terms`: a list of tables each with `k`, `n`, `phase` → `(k * energy_scale, int(n), radians(phase))`; missing: `ValueError(f'Classical {table}."{key}" terms need k, n and phase')`; `n` not an integer value 1-6: `ValueError(f'Classical {table}."{key}" periodicity n must be an integer from 1 to 6')`.
  - `opls`: a list of exactly 4 numbers → terms `(V1/2, 1, 0)`, `(V2/2, 2, pi)`, `(V3/2, 3, 0)`, `(V4/2, 4, pi)` scaled by `energy_scale`, zeros dropped; wrong length: `ValueError(f'Classical dihedral_types."{key}" opls must list V1, V2, V3, V4')`.
  - neither: `ValueError(f'Classical {table}."{key}" needs terms or opls')` (impropers: `needs terms`); both: `ValueError(f'Classical dihedral_types."{key}": give terms or opls, not both')`; `opls` in impropers: `ValueError(f'Classical improper_types."{key}" takes terms, not opls')`.
- `missing_dihedrals`: `"error"` | `"zero"` (case-insensitive), only with `dihedral_types` (`ValueError("Classical missing_dihedrals needs dihedral_types")`).
- Every number read by the parser (bond, angle, LJ, torsion values, charges, scales) must be finite: `ValueError(f"Classical {what} must be a finite number")` — add a `_finite(value, what)` helper and use it where the parser converts with `float(...)`.

- [ ] **Step 1: Failing tests** — append to `tests/test_classical_params.py` (and remove the old "not supported yet" case from the parametrized refusal list):

```python
def _ethane_table(**dihedral):
    return {
        "type": "classical", "energy_unit": "kcal/mol", "combining_rule": "geometric",
        "atom_types": {"repeat": ["CT", "CT", "HC", "HC", "HC", "HC", "HC", "HC"]}, "detect_bonds": True,
        "type_charges": {"CT": -0.18, "HC": 0.06},
        "lennard_jones": {"CT": {"epsilon": 0.066, "sigma_angstrom": 3.5}, "HC": {"epsilon": 0.030, "sigma_angstrom": 2.5}},
        "bond_types": {"CT-CT": {"k": 536.0, "r0": 1.529}, "CT-HC": {"k": 680.0, "r0": 1.090}},
        "angle_types": {"HC-CT-HC": {"k": 66.0, "theta0": 107.8}, "CT-CT-HC": {"k": 75.0, "theta0": 110.7}},
        "dihedral_types": {"HC-CT-CT-HC": dihedral or {"opls": [0.0, 0.0, 0.3, 0.0]}},
    }


ETHANE_SYMBOLS = ["C", "C"] + ["H"] * 6


def test_opls_reads_as_periodic_terms():
    provider = build_classical_provider(_ethane_table(), ETHANE_SYMBOLS)
    assert provider.type_tables.dihedral("HC", "CT", "CT", "HC") == ((pytest.approx(0.15 * KCAL_PER_MOL_TO_EV), 3, 0.0),)


def test_opls_and_periodic_terms_give_the_same_energy_at_any_angle():
    """OPLS [V1, V2, V3, V4] against hand-converted periodic terms, at random dihedral angles."""
    from gqteaMD.forces.classical_types import ClassicalTypeTables
    from gqteaMD.forces.geometry import periodic_torsions

    v = [1.2, -0.4, 0.7, 0.25]
    terms = build_classical_provider(_ethane_table(opls=v), ETHANE_SYMBOLS).type_tables.dihedral("HC", "CT", "CT", "HC")
    rng = np.random.default_rng(3)
    for phi in rng.uniform(-np.pi, np.pi, 8):
        expected = 0.5 * KCAL_PER_MOL_TO_EV * (v[0] * (1 + np.cos(phi)) + v[1] * (1 - np.cos(2 * phi))
                                               + v[2] * (1 + np.cos(3 * phi)) + v[3] * (1 - np.cos(4 * phi)))
        got = sum(k * (1 + np.cos(n * phi - phase)) for k, n, phase in terms)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_periodic_terms_and_impropers_are_read():
    config = _ethane_table(terms=[{"k": 0.15, "n": 3, "phase": 0.0}, {"k": 0.05, "n": 1, "phase": 180.0}])
    config["improper_types"] = {"X-X-C-O": {"terms": [{"k": 10.5, "n": 2, "phase": 180.0}]}}
    config["missing_dihedrals"] = "zero"
    tables = build_classical_provider(config, ETHANE_SYMBOLS).type_tables
    assert tables.dihedral("HC", "CT", "CT", "HC") == ((pytest.approx(0.15 * KCAL_PER_MOL_TO_EV), 3, 0.0),
                                                      (pytest.approx(0.05 * KCAL_PER_MOL_TO_EV), 1, pytest.approx(np.pi)))
    assert tables.improper("CT", "N", "C", "O") == ((pytest.approx(10.5 * KCAL_PER_MOL_TO_EV), 2, pytest.approx(np.pi)),)
    assert tables.missing_dihedrals == "zero"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"dihedral_types": {"HC-CT-CT": {"opls": [0, 0, 0.3, 0]}}}, 'Classical dihedral_types key "HC-CT-CT" must name four atom types'),
        ({"dihedral_types": {"HC-CT-CT-HC": {}}}, 'Classical dihedral_types."HC-CT-CT-HC" needs terms or opls'),
        ({"dihedral_types": {"HC-CT-CT-HC": {"opls": [0, 0, 0.3, 0], "terms": []}}}, "give terms or opls, not both"),
        ({"dihedral_types": {"HC-CT-CT-HC": {"opls": [0, 0, 0.3]}}}, "opls must list V1, V2, V3, V4"),
        ({"dihedral_types": {"HC-CT-CT-HC": {"terms": [{"k": 1.0, "n": 3}]}}}, "terms need k, n and phase"),
        ({"dihedral_types": {"HC-CT-CT-HC": {"terms": [{"k": 1.0, "n": 2.5, "phase": 0.0}]}}}, "periodicity n must be an integer from 1 to 6"),
        ({"dihedral_types": {"HC-CT-CT-OH": {"opls": [0, 0, 0.3, 0]}, "OH-CT-CT-HC": {"opls": [0, 0, 0.3, 0]}}}, "Classical dihedral_types has both"),
        ({"improper_types": {"X-X-C-O": {"opls": [0, 0, 0.3, 0]}}}, 'Classical improper_types."X-X-C-O" takes terms, not opls'),
        ({"missing_dihedrals": "skip"}, 'Classical missing_dihedrals must be "error" or "zero"'),
        ({"bond_types": {"CT-CT": {"k": float("nan"), "r0": 1.529}, "CT-HC": {"k": 680.0, "r0": 1.09}}}, "must be a finite number"),
    ],
)
def test_bad_torsion_tables_are_refused(change, message):
    config = _ethane_table()
    config.update(change)
    with pytest.raises(ValueError, match=message):
        build_classical_provider(config, ETHANE_SYMBOLS)


def test_missing_dihedrals_needs_dihedral_types():
    config = _tip3p()
    config["missing_dihedrals"] = "zero"
    with pytest.raises(ValueError, match="Classical missing_dihedrals needs dihedral_types"):
        build_classical_provider(config, SYMBOLS)
```

Run: FAIL (the refusal "not supported yet" fires).

- [ ] **Step 2: Implement** as specified; keep functions small (`_torsion_types(provider_config, table_name, energy_scale, allow_opls, reverse_check)`, `_torsion_terms(...)`, `_finite(...)`).

- [ ] **Step 3: Run** `tests/test_classical_params.py tests/test_classical_force_field.py tests/test_force_regression.py`, then the full suite.

- [ ] **Step 4: Commit** — "classical: dihedral_types (periodic and OPLS), improper_types, missing_dihedrals in the TOML; finite values".

---

### Task 6: OPLS-AA ethane example, NVE with shifted LJ, measured density

**Files:**
- Create: `tools/make_ethane_box.py`, `examples/ethane_box.xyz`, `examples/classical_ethane_opls_npt.toml`
- Modify: `tests/test_examples_npt.py`, `tests/test_classical_force_field.py`

**Interfaces:**
- Consumes: everything above through `gqteaMD run`.

- [ ] **Step 1: Generator.** `tools/make_ethane_box.py` writes 125 ethanes (5 x 5 x 5 grid, randomly oriented, `numpy.random.default_rng(0)`, clash-free: atoms of different molecules at least 2.0 A apart under the minimum image, up to 5000 attempts per molecule) at 0.50 g/cm^3 (box `L = (125 * 30.069 / (0.50 * 0.602214076)) ** (1/3)` = 23.2 A to two decimals; spacing L / 5) to `examples/ethane_box.xyz` (atom order per molecule C, C, H x 6 as in the staggered template below) and the TOML below to `examples/classical_ethane_opls_npt.toml`.

Template (staggered, angstrom): C (0, 0, 0.7645), C (0, 0, -0.7645); H on the first C at z = 1.1498, radius 1.01963, azimuths 0, 120, 240 degrees; H on the second C at z = -1.1498, azimuths 60, 180, 300 (C-H 1.090, C-C 1.529, H-C-C 110.7 degrees).

```toml
# OPLS-AA ethane, 125 molecules, NPT at 184 K (the normal boiling point) and 1 bar: C-rescale
# barostat, Bussi thermostat, damped shifted-force Coulomb, C-H bonds constrained (1 fs steps),
# flexible angles and the H-C-C-H torsion. Parameters: OPLS-AA (Jorgensen et al., J. Am. Chem.
# Soc. 118, 11225, 1996), kcal/mol; OPLS lists K for K (x - x0)^2, gqteaMD uses 1/2 k (x - x0)^2,
# so k = 2 K; geometric combining rule; 1-4 pairs scaled by 0.5. It starts at 0.50 g/cm^3.
# Made by tools/make_ethane_box.py.
[input]
xyz = "ethane_box.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 20000
temperature_K = 184.0
seed = 1
thermostat = "bussi"
thermostat_tau_fs = 100.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 2.0e-4
barostat_interval = 10

[constraints]
h_bonds = true

[force_provider]
type = "classical"
energy_unit = "kcal/mol"
atom_types = {{ repeat = ["CT", "CT", "HC", "HC", "HC", "HC", "HC", "HC"] }}
detect_bonds = true
combining_rule = "geometric"
cutoff_angstrom = 10.0
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
type_charges = {{ CT = -0.18, HC = 0.06 }}
lj_14_scale = 0.5
electrostatic_14_scale = 0.5

[force_provider.lennard_jones.CT]
epsilon = 0.066
sigma_angstrom = 3.5

[force_provider.lennard_jones.HC]
epsilon = 0.030
sigma_angstrom = 2.5

[force_provider.bond_types."CT-CT"]
k = 536.0  # 2 x 268.0
r0 = 1.529

[force_provider.bond_types."CT-HC"]
k = 680.0  # 2 x 340.0
r0 = 1.090

[force_provider.angle_types."HC-CT-HC"]
k = 66.0  # 2 x 33.0
theta0 = 107.8

[force_provider.angle_types."CT-CT-HC"]
k = 75.0  # 2 x 37.5
theta0 = 110.7

[force_provider.dihedral_types."HC-CT-CT-HC"]
opls = [0.0, 0.0, 0.300, 0.0]

[output]
trajectory = "ethane_npt_traj.xyz"
log = "ethane_npt.log"
log_interval = 100

[restart]
interval = 1000
```

(Doubled braces: the template goes through `str.format`.)

- [ ] **Step 2: Example test** — add `("classical_ethane_opls_npt.toml", "ethane_box.xyz", "ethane_npt.log", 10)` to the parametrize list of `tests/test_examples_npt.py`.

- [ ] **Step 3: NVE test with the native shift** — append to `tests/test_classical_force_field.py` a periodic test like D1's periodic TIP3P test but for 27 ethanes (3 x 3 x 3 grid in a box at 0.50 g/cm^3, built with the template above, random orientations from `np.random.default_rng(7)`), through `build_classical_provider` with the example's parameters except `cutoff_angstrom` = 6.5, `lj_cutoff_mode = "shift"`, no `tail_correction`, H-bond RATTLE constraints, 0.5 fs, 600 steps of Bussi at 184 K (pre-relaxation) then 400 NVE steps; assert the total-energy max-min and the linear-fit slope against module constants set to about 5x the measured values (comment with the measured values). If the measured slope exceeds 1e-3 eV/ps or max-min exceeds 0.02 eV, stop and report. Runtime under about 15 s (report it).

- [ ] **Step 4: Measure.** In the scratchpad (`/mnt/c/Users/ajc/AppData/Local/Temp/claude/769e49ee4dcc9bc3/4ea95c0d-22c7-4fd3-afea-8970de76b79e/scratchpad/ethane/`) run the example as is (20000 steps, background). Over the second half report density, pressure (mean ± standard deviation of the logged values), mean temperature, conserved-energy drift and wall time. If the density is outside 0.40-0.65 g/cm^3, stop and report before committing. Add one sentence with the measured density to the TOML template comment ("It settles at about X g/cm^3 after 20 ps (mean of the second half); the experimental density of liquid ethane at its boiling point is about 0.54 g/cm^3."), regenerate.

- [ ] **Step 5: Full suite, commit** — "examples: OPLS-AA ethane box (dihedrals, NPT); periodic ethane NVE with the shifted LJ cutoff".

---

### Task 7: Documentation

**Files:**
- Modify: `USER_MANUAL.md` (section 10; section 20), regenerated `docs/manual.html` and `docs/USER_MANUAL.md`, `CLAUDE.md`, `CHANGELOG.md`, `README.md` (only where it lists classical features)
- Test: `tests/test_site.py`

- [ ] **Step 1: USER_MANUAL section 10** — add to the force-field-table subsection:
  - the dihedral term (periodic `terms` and `opls`, the conversion to periodic terms, the formulas), `X` wildcards and the most-specific rule with the tie error, `missing_dihedrals`;
  - impropers: the AMBER ordering (center third, neighbors ordered by type name; write keys with the outer types in that order, e.g. `"X-X-C-O"`), applied only where a key matches;
  - `lj_cutoff_mode` (plain / shift; shift with a cutoff and without tail correction; when to use it: NVE energy conservation), and update the D1 note about the plain-cutoff drift to point to it;
  - the ethane example with its measured numbers (Task 7 report, passed in the dispatch), stated as measured;
  - non-finite values refused; in force-field mode a bond listed twice is an error.
  Remove every "dihedrals/impropers come in a later version" statement (section 10, section 20, README). Run `python tools/site/make_manual.py`.
- [ ] **Step 2: CLAUDE.md** — architecture: `classical_types.py`; classical gains dihedrals, impropers, wildcard matching, `lj_cutoff_mode`; geometry gains dihedrals. Update the test count.
- [ ] **Step 3: CHANGELOG** `## Unreleased`: Added (dihedrals, impropers, wildcards, missing_dihedrals, lj_cutoff_mode, ethane example); Changed (UFF's dihedral gradient uses the shared vectorized form; angles use atan2; non-finite values and force-field duplicate bonds refused).
- [ ] **Step 4: Run** `tests/test_site.py` and the full suite; commit — "docs: classical dihedrals, impropers, wildcards, shifted LJ, the ethane example".

---

### Task 8: Input-builder GUI (separate repo)

**Files:**
- Modify: `C:\AJCamargo\gqteaWinToga\venv\src\gqteaMDinputBuilder.py` (repo root `C:\AJCamargo\gqteaWinToga\venv\src`, branch `gqteamd-classical-ff` created from `main`)

**Interfaces:**
- Consumes: the classical TOML schema of D1 + D2 (read `gqteaMD/forces/classical_params.py` for every key and rule).

The classical section today has: cutoff, neighbor skin, tail correction, exclude_bonded, atom types (list), a "Bonds TOML lines" text and a "Lennard-Jones tables" text (raw TOML appended after the `[force_provider]` keys). Add, keeping existing behavior for files that use none of the new widgets:
- `CLASSICAL_MODE_CHOICES = ["legacy", "force-field"]` selection "Mode" (default legacy). In force-field mode `exclude_bonded` is NOT written; `nonbonded_exclusions` (selection `["exclude_12_13", "exclude_12", "none"]`), `lj_14_scale` and `electrostatic_14_scale` (text, default 0.5) are written.
- `energy_unit` selection `["eV", "kcal/mol", "kJ/mol"]` (written only when not eV).
- "Atom types repeat" selection (bool): writes `atom_types = { repeat = [...] }` instead of a list.
- `detect_bonds` selection (bool, default false; written only when true; refused together with a non-empty bonds text, matching gqteaMD's error).
- `combining_rule` selection `["lorentz-berthelot", "geometric"]` (written only when geometric).
- `lj_cutoff_mode` selection `["plain", "shift"]` (written only when shift; shift needs a cutoff and refuses the tail correction, with the gqteaMD messages).
- "Type charges" text row, e.g. `OW=-0.834, HW=0.417` → `type_charges = { OW = -0.834, HW = 0.417 }` (force-field mode only; parse errors name the row).
- `coulomb` selection `["plain", "dsf"]` and DSF alpha (written only with type charges; dsf needs a cutoff).
- `missing_dihedrals` selection `["error", "zero"]` (written only when zero).
- The "Lennard-Jones tables" text becomes "Force-field tables (TOML)" with a placeholder showing a `lennard_jones`, a `bond_types`, an `angle_types` and a `dihedral_types` table.
- Payload keys, `generate_toml`, reset, and one `MANUAL_SUMMARY` line on the classical force-field mode and its keys.

- [ ] **Step 1: Implement**, then validate in WSL: `python -m py_compile /mnt/c/AJCamargo/gqteaWinToga/venv/src/gqteaMDinputBuilder.py`. Then in a scratch script (scratchpad), insert a stub `toga` module into `sys.modules` (types.ModuleType with the attributes the file touches at import, e.g. `toga.App`, `toga.Box`, ...; add what the import needs), import the builder class, call `generate_toml` with a force-field payload reproducing `examples/classical_tip3p_water_box_npt.toml`'s `[force_provider]` and with a legacy payload, parse each output with `tomllib`, and pass the `[force_provider]` table to `gqteaMD.forces.classical_params.build_classical_provider` with the matching symbols: both must build. Report the outputs. If the GUI file cannot be imported with a stub, report that and rely on `py_compile` plus reading.
- [ ] **Step 2: Commit** in the GUI repo — "gqteaMDinputBuilder: classical force-field mode, units, charges, dihedral tables, shifted LJ".

---

## Self-review notes

- Spec coverage (D2): dihedral periodic + OPLS (T1, T3-T5), impropers with AMBER ordering (T4), wildcards and ties (T3), `missing_dihedrals` (T4, T5), ethane example and analytic 9 V3 (T4, T6), OPLS-vs-periodic check (T5), docs (T7), GUI after D2 (T8); addendum: shifted LJ (T2), non-finite values (T5), duplicate bonds in force-field mode (T4).
- UFF: T1 changes only how `_dihedral_gradient` computes (shared vectorized code); the regression baseline and test_uff.py guard it.
- D1 deferred minor folded in: atan2 angles (T1).
