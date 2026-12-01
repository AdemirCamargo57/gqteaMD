# A fixed-charge classical force field: angles, dihedrals, impropers and Coulomb

Status: approved design, 2026-12-01. Implementation in two stages (D1, D2), each merged on its
own with the full test suite green; the input-builder GUI follows after D2.

## Goal

Turn the `classical` provider (today: harmonic bonds + Lennard-Jones) into a small
OPLS/AMBER-style fixed-charge force field, so gqteaMD can run fixed-charge water models
(TIP3P, SPC/E, flexible) and simple organic liquids with literature parameters, in NVE, NVT and
NPT (the C-rescale barostat already works with `classical`).

Parameters are given **by atom type**: each atom has a type; bonds are detected or listed;
angles and dihedrals are generated from the bonds; parameters are looked up by type.

Out of scope: rigid water (SETTLE or an automatic H-H constraint), Ewald/PME, reading GROMACS or
AMBER topology files, Urey-Bradley and CMAP terms, polarizable models, per-molecule templates.

## Compatibility rule

A classical TOML file that uses none of the new keys behaves exactly as today: same energies,
forces and virial (to 1e-12), `exclude_bonded` exclusions (1-2 only), no 1-4 scaling.
"New keys" that switch to the full force-field mode: `angle_types`, `dihedral_types`,
`improper_types`, `charges`, `type_charges`, `nonbonded_exclusions`, `lj_14_scale`,
`electrostatic_14_scale`. In force-field mode `exclude_bonded` is an error naming
`nonbonded_exclusions`. Keys that do not change the physics (`energy_unit`, `atom_types`
repeat, `detect_bonds`, `bond_types`, `combining_rule`) are allowed in both modes.

## Energy terms and conventions

E = bonds + angles + dihedrals + impropers + LJ + Coulomb + LJ tail. Each term is absent unless
parameters for it are given.

| Term | Form | Parameters |
|---|---|---|
| Bond | `1/2 k (r - r0)^2` | `k` (energy/A^2), `r0` (A) |
| Angle | `1/2 k (theta - theta0)^2` | `k` (energy/rad^2), `theta0` (degrees) |
| Dihedral, periodic | `sum_n k_n [1 + cos(n phi - delta_n)]` | `terms = [{ k, n, phase }]`, `phase` in degrees, integer `n` 1-6 |
| Dihedral, OPLS | `1/2 [V1(1+cos phi) + V2(1-cos 2phi) + V3(1+cos 3phi) + V4(1-cos 4phi)]` | `opls = [V1, V2, V3, V4]`, converted to periodic terms (k = V/2; phase 0 for n = 1, 3, 180 for n = 2, 4) |
| Improper | periodic form on (i, j, k, l), central atom third (AMBER) | `terms = [{ k, n, phase }]` |
| LJ | `4 eps [(sigma/r)^12 - (sigma/r)^6]` | per type; `combining_rule = "lorentz-berthelot"` (default, as today) or `"geometric"` (OPLS: sigma and eps both geometric) |
| Coulomb | `coulomb = "plain"` (default, as UFF) or `"dsf"` | `dsf_alpha_per_angstrom` (default 0.2), `cutoff_angstrom` (required for DSF) |

- The harmonic convention is gqteaMD's existing `1/2 k` (GROMACS form). AMBER and OPLS tables
  give `K` for `K (x - x0)^2`: the user enters `k = 2 K`. The manual has a conversion table
  (`k = 2K`; AMBER `sigma = 2 (Rmin/2) / 2^(1/6)`; OPLS V in kcal/mol), and the examples show
  the factor of 2 in a comment.
- Exclusions in force-field mode: `nonbonded_exclusions` = `"none"`, `"exclude_12"` or
  `"exclude_12_13"` (default), as in UFF. 1-4 pairs are scaled by `lj_14_scale` and
  `electrostatic_14_scale`, both default 0.5 (OPLS; AMBER uses 0.5 and 0.8333).
- The LJ tail correction stays LJ only and follows `combining_rule`.

## Units

`[force_provider] energy_unit = "eV"` (default) | `"kcal/mol"` | `"kJ/mol"` applies to every
energy parameter (`k`, `epsilon`, dihedral `k` and `opls`). Lengths are always angstrom, angles
degrees, charges elementary charges. Conversion constants live in `core/units.py`:
`KCAL_PER_MOL_TO_EV` (moved there from `uff_parameters.py`, which re-exports it) and
`KJ_PER_MOL_TO_EV`. The old keys `k_ev_per_angstrom2` (bonds) and `epsilon_ev` (LJ) stay valid
and are always read in eV; giving an old and a new key for the same parameter is an error.

## TOML schema

```toml
[force_provider]
type = "classical"
energy_unit = "kcal/mol"
atom_types = { repeat = ["OW", "HW", "HW"] }   # or a full per-atom list
detect_bonds = true
combining_rule = "lorentz-berthelot"
coulomb = "dsf"
cutoff_angstrom = 9.0
type_charges = { OW = -0.834, HW = 0.417 }     # or a per-atom `charges` list
lj_14_scale = 0.5
electrostatic_14_scale = 0.5

[force_provider.lennard_jones.OW]
epsilon = 0.1521
sigma_angstrom = 3.1507

[force_provider.bond_types."OW-HW"]
k = 1059.2          # 2 x 529.6 (AMBER K)
r0 = 0.9572

[force_provider.angle_types."HW-OW-HW"]
k = 68.0
theta0 = 104.52

[force_provider.dihedral_types."HC-CT-CT-HC"]
opls = [0.0, 0.0, 0.3, 0.0]

[force_provider.improper_types."X-X-C-O"]
terms = [{ k = 10.5, n = 2, phase = 180.0 }]
```

Rules:

- `atom_types`: a per-atom list, or `{ repeat = [...] }` whose length divides N (error
  otherwise). Default: the element symbols, as today.
- Bonds: an explicit `bonds` list (as today; a per-bond `k`/`r0` or `k_ev_per_angstrom2`/
  `r0_angstrom` overrides the type table) or `detect_bonds = true` (covalent radii x
  `bond_detection_scale`, default 1.2, minimum image, from the starting geometry: the input XYZ,
  or the resumed positions). Both together: error. Type keys are hyphen-joined type names.
- Every bond and angle must find parameters (in either direction, `A-B` = `B-A`,
  `A-B-C` = `C-B-A`); a missing one is an error naming the key and one atom tuple that needs it.
  Exception: a `bond_types`-less file with per-bond parameters (legacy) and a file without
  `angle_types` (no angle term at all).
- Dihedrals (D2) are generated from the bond graph; lookup in either direction, with `X`
  wildcards; the most specific match wins (fewest `X`; ties: an error naming both keys). No
  match: an error, unless `missing_dihedrals = "zero"`. No `dihedral_types` table: no dihedral
  term.
- Impropers (D2) are tried on every atom with exactly three bonded neighbors: center third, the
  three neighbors ordered by type name (ties by atom index) as in AMBER; the first and second
  neighbors go to positions 1, 2 and the third to position 4. Applied only where an
  `improper_types` key (wildcards allowed, most specific wins) matches.
- Charges: `type_charges` (every type present must have one) or per-atom `charges` (length N);
  both: error. A nonzero total charge prints a note on stderr. DSF needs `cutoff_angstrom`.

## Code structure

- `forces/topology.py` (new): `detect_bonds`, `generate_angles`, `generate_torsions`,
  `generate_inversions`, `one_four_pairs` (moved from `uff.py`, which re-exports them; the
  error text of `detect_bonds` no longer says "UFF").
- `forces/geometry.py` (new): vectorized, minimum-image bonded geometry over arrays of terms:
  bond vectors and lengths, angles, dihedral angles, each with analytic gradients (dihedrals by
  Blondel-Karplus). UFF's scalar `_dihedral_gradient` becomes a wrapper around it.
- `forces/nonbonded.py` (new): the pair pipeline now in UFF's `_nonbonded_pairs` /
  `_nonbonded_tables`: exclusion and 1-4 keys, per-pair LJ and Coulomb scales, the
  zero-distance check, the cutoff. UFF and classical both call it; LJ and Coulomb kernels stay
  in `pair_kernels.py`.
- `forces/classical.py`: keeps `HarmonicBond`, `LennardJonesType`; adds `HarmonicAngle`,
  `PeriodicTorsion` and a `ClassicalTopology`; all terms vectorized (the bond loop too). The
  bonded virial is computed from molecule-local coordinates as UFF does, so the pressure and the
  barostat work unchanged. `molecule_bonds()` returns all bonds (explicit or detected).
- `forces/classical_params.py` (new): TOML -> parameters: unit conversion, `atom_types`
  repeat, type lookup with reversal and wildcards, OPLS -> periodic, AMBER improper ordering,
  error messages. `cli._build_classical_force_provider` calls it.
- UFF keeps its public names and must give identical energies, forces and virials (to 1e-12)
  after the refactor; `tests/test_uff.py` runs unchanged.

## Testing

- Regression: before any change, record energies, forces and virials of the existing classical
  fixtures, `examples/classical_water.toml`, the argon box, and UFF fixtures (an organic
  molecule, charged water, a periodic box); compare to 1e-12 after.
- Finite-difference forces for each new term (angle, periodic and OPLS dihedral, improper,
  plain and DSF Coulomb, 1-4 scaling), also for a molecule split across a box face.
- Virial against the box-strain derivative (`tests/virial_checks.py`) for a periodic molecular
  liquid with every term on.
- Conversions: OPLS against periodic at random phi; one system in eV, kcal/mol and kJ/mol gives
  the same forces; improper ordering independent of atom indices.
- Lookup and errors: reversal, wildcard specificity and ties, missing keys, old/new key
  conflicts, `repeat` length, both charge sources, the nonzero-charge note, `exclude_bonded` in
  force-field mode, `detect_bonds` with a `bonds` list.
- Dynamics: NVE energy conservation for a small flexible water box (D1) and a small OPLS
  ethane box (D2). Analytic: the ethane eclipsed - staggered torsion energy is 9 V3 for the
  H-C-C-H terms, with the 1-4 nonbonded part computed separately.
- Examples run a few steps in a test, like `tests/test_examples_npt.py`.

## Examples and docs

- D1: `examples/classical_tip3p_water_box_npt.toml` (flexible TIP3P, DSF; generated by
  `tools/make_water_box.py`); the measured density is stated as measured (the literature value
  for flexible TIP3P is about 1.0 g/cm^3).
- D2: `examples/classical_ethane_opls.toml` (OPLS-AA ethane box).
- USER_MANUAL: a classical force-field section with the forms, the TOML keys, the unit and
  convention table, the compatibility rule; regenerate the site manual. CLAUDE.md architecture
  and gotchas (the 1/2 k convention, force-field mode), CHANGELOG.

## Stages

- **D1**: shared-module refactor (UFF identical); units and `energy_unit`; type-based bonds,
  angles and LJ with `combining_rule`; `atom_types` repeat; `detect_bonds`; charges, Coulomb,
  exclusions and 1-4 scaling; the TIP3P water example; docs.
- **D2**: periodic and OPLS dihedrals, impropers, wildcards, `missing_dihedrals`; the ethane
  example; docs.
- **GUI** (`gqteaMDinputBuilder.py`, separate repo), after D2: `energy_unit`, `detect_bonds`,
  `combining_rule`, `coulomb`, `dsf_alpha_per_angstrom`, the 1-4 scales and
  `nonbonded_exclusions` as widgets; stub type tables written as comments pointing to the
  manual; `MANUAL_SUMMARY` updated.

## Addendum (2026-12-01, with Stage D2): shifted Lennard-Jones cutoff

The D1 final review showed that the classical provider's plain LJ cutoff makes NVE energy drift
(each pair crossing the cutoff jumps by u(r_c)). D2 adds `[force_provider] lj_cutoff_mode =
"plain"` (default, today's behavior) | `"shift"`, the same key and meaning as UFF's: the LJ pair
energy is shifted by -u(r_c) so it is zero at the cutoff; forces are unchanged. `"shift"` needs
`cutoff_angstrom` and cannot be combined with `tail_correction` (as in UFF). It does not switch
the force-field mode. Also in D2, two deferred D1 review items: non-finite parameter values are
refused, and in force-field mode a bond listed twice is an error (legacy files keep accepting it).
