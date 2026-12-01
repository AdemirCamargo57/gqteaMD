# gqteaMD roadmap: gaps, dependencies and decisions

State of the project after release 0.12.0 (1 December 2026), and what is left to build. Each item
separates what is **confirmed** (checked in the code, the tests or a recorded run) from what **needs
investigation** (believed but not yet checked). Decisions that belong to the project owner are
marked **Decision**. Released features are in [CHANGELOG.md](CHANGELOG.md); the user-facing list of
limits is section 20 of [USER_MANUAL.md](USER_MANUAL.md).

## Where things stand

Done and released in 0.12.0 (502 tests passing, CI green, clean-install check PASS):

- Five force providers: `classical`, `uff`, `xtb` (xtb-python or the executable), `gaussian`, `harmonic`.
- NVE; NVT with Bussi, Nose-Hoover chain and Langevin; NPT with the isotropic C-rescale barostat
  (classical and UFF with a cutoff); thermostat and barostat state in restart files.
- A fixed-charge classical force field: bonds, angles, periodic and OPLS dihedrals, AMBER-ordered
  impropers, Lennard-Jones (plain or shifted cutoff, tail correction), plain or damped
  shifted-force (DSF) Coulomb, exclusions and 1-4 scaling, parameters by atom type with `X`
  wildcards.
- Molecular pressure from the virial; NPT examples for argon, flexible TIP3P water and OPLS-AA
  ethane whose densities match experiment.

Out of scope by design: excited-state and surface-hopping dynamics (they belong to `gqteashmd`).

## Summary

| # | Item | Kind | Size (estimate) | Needs a decision first? |
|---|------|------|-----------------|-------------------------|
| 1 | Improper matching for AMBER/GAFF keys | Correctness gap | Small | Yes (D3) |
| 2 | Force-field topology readers (GROMACS, AMBER) | Feature | Large | Yes (D1, D2) |
| 3 | Long-range electrostatics (Ewald/PME) | Feature | Large | Yes (D1) |
| 4 | Rigid water and angle constraints | Feature | Medium | Yes (D4) |
| 5 | Performance | Investigation, then feature | Unknown until profiled | Yes (D2) |
| 6 | Trajectory formats (DCD, XTC) | Feature | Small to medium | Yes (D2) |
| 7 | Periodic quantum forces (xTB, Gaussian) | Investigation | Unknown | Yes (D6) |
| 8 | xtb 6.7.1 axis-aligned gradient bug | Upstream dependency | Small once unblocked | Yes (D6) |
| 9 | Triclinic boxes, anisotropic barostat | Feature | Large | Yes (D7) |
| 10 | Input-builder GUI checks | Testing and polish | Small | No |
| 11 | UFF water box example not at equilibrium | Example | Small (long run) | Yes (D5) |
| 12 | Deferred minor findings from the D2 reviews | Cleanup | Small | No |

## The items

### 1. Improper matching for AMBER/GAFF keys

**Confirmed.**

- An improper key is matched at fixed positions, after the three neighbors of the center are
  sorted by type name (ties by atom index); this is the rule the design spec fixes, and the manual
  states it ("write the key in that order").
- A key whose specific outer type does not sort last never matches. Example from the D2 final
  review: GAFF's `X-X-c-o` on an ester carbonyl carbon `c` with neighbors `c3`, `o`, `os` sorts
  to (c3, o, c, os), so the key does not match and that improper is left out.
- Nothing reports this: there is no missing-improper check, and the improper count is in the
  force provider's metadata but is not printed or logged.

**Needs investigation.**

- The D2 final reviewer reported that OpenMM's AMBER ordering (`ordering="amber"`) matches the key
  against all permutations of the three outer atoms before ordering them. It believed AMBER's LEaP
  does the same, but this has not been confirmed. Check LEaP's rule (source or documentation)
  before changing anything.

**Decision D3.** Keep the fixed-position rule, or match like LEaP/OpenMM. Changing it adds
impropers that today are silently absent, so existing inputs can change results. A new key (for
example `improper_matching = "sorted" | "permutations"`, default unchanged) keeps old inputs as
they are.

**Next steps.**

1. Print the number of dihedrals and impropers found on stderr at the first force call (no
   decision needed; makes a silent miss visible).
2. Confirm LEaP's rule; then decide D3 and implement it with a test built on the GAFF ester case.

### 2. Force-field topology readers

**Confirmed.**

- All parameters are typed into the TOML file by atom type. Bonds can also be listed per bond
  (`bonds`), but angles, dihedrals and impropers cannot be listed per term from TOML: they come only
  from the bond graph and the type tables (`gqteaMD/forces/classical_params.py`).
- The input-builder GUI takes the type tables as raw TOML text.
- Supported term forms: harmonic bonds and angles (`1/2 k (x - x0)^2`), periodic dihedrals
  (`k [1 + cos(n phi - delta)]`, n = 1-6), OPLS dihedrals, periodic impropers. Not supported:
  Ryckaert-Bellemans dihedrals, harmonic impropers, Urey-Bradley, CMAP (the last two are out of
  scope in the design spec).

**Needs investigation.**

- Which GROMACS directives and function types the OPLS-AA and AMBER force fields shipped with
  GROMACS use. Likely needed: `[ atomtypes ]`, `[ bondtypes ]` and `[ bonds ]` type 1,
  `[ angletypes ]` type 1, `[ dihedraltypes ]` types 1, 3 (Ryckaert-Bellemans, used by GROMACS's
  OPLS-AA), 4 and 9, `[ pairs ]`, `#include` of the force-field directory, and units (kJ/mol, nm).
- Whether a reader should produce per-term parameters (as GROMACS and AMBER files do per molecule)
  or type tables. Per-term parameters need a new input path for explicit angles, dihedrals and
  impropers in the classical provider (the provider class already accepts explicit angles; the
  TOML parser does not).
- Whether ParmEd (conda-forge) reads both formats well enough to use instead of an own parser.

**Dependencies.** Ryckaert-Bellemans dihedrals (or an exact conversion to periodic terms where one
exists) for GROMACS OPLS-AA; possibly ParmEd.

**Decisions.** D1 (order of the large features), D2 (new dependencies).

**Next steps.**

1. Survey one GROMACS OPLS-AA topology (for example ethane or a small protein-free molecule) and one
   AMBER prmtop: list every directive and function type they use.
2. Write a design spec: reader scope, the explicit-term input path, Ryckaert-Bellemans support,
   units, and how the result is checked (the same molecule from TOML tables and from the topology
   must give the same energy and forces).

### 3. Long-range electrostatics (Ewald/PME)

**Confirmed.**

- Classical Coulomb is plain (all pairs or cut) or damped shifted-force (DSF). There is no Ewald or
  PME sum.
- DSF was checked against an Ewald sum on equilibrated TIP3P frames: the Coulomb pressures agree
  within about 50 bar out of about -29,500 bar (USER_MANUAL.md, TIP3P example).
- The barostat needs the virial from every term, so a reciprocal-space sum must provide its virial;
  `tests/virial_checks.py` already checks a virial against the box-strain derivative.

**Needs investigation.**

- Whether DSF is enough for the systems the group wants to run. It is probably not for ionic
  liquids, charged solutes or interfaces; this has not been tested in gqteaMD.
- How fast plain Ewald and smooth PME are in pure NumPy (numpy.fft is available, so no new
  dependency) for 500-3000 atoms, compared with the real-space part.
- How the excluded and scaled 1-4 pairs are corrected in reciprocal space, and how the
  reciprocal-space sum behaves when the barostat changes the box.

**Decision D1.** Whether this or the topology reader comes first.

**Next steps.**

1. Prototype plain Ewald in a scratch script; time it on the TIP3P example box; compare with DSF.
2. Write a design spec: method (Ewald for small boxes, smooth PME for larger), parameters
   (`coulomb = "ewald" | "pme"`, accuracy), virial, exclusion corrections, tests (Madelung constant
   of NaCl, energy and virial against finite differences, DSF agreement on TIP3P).

### 4. Rigid water and angle constraints

**Confirmed.**

- Only fixed bond lengths can be constrained (`[constraints]`, SHAKE/RATTLE in
  `gqteaMD/core/constraints.py`). SETTLE and an automatic H-H constraint are out of scope in the
  classical force-field spec.
- Degrees of freedom are `3N - 3 - N_constraints`, so three constraints per water are counted
  correctly.
- The TIP3P example is flexible, with only the O-H bonds constrained.

**Needs investigation.**

- Whether the existing SHAKE/RATTLE iteration converges reliably for the coupled triangle of
  constraints of a rigid water (O-H, O-H, H-H), at what tolerance, and how many iterations it needs.

**Decision D4.** A rigid water through three distance constraints on the existing RATTLE (less
code), or SETTLE (analytic, faster, more code).

**Next steps.**

1. Test the triangle constraints with the existing RATTLE in a scratch run (energy conservation at
   2 fs, constraint error, iteration count).
2. Then decide D4; compare the rigid TIP3P density with the literature (about 0.98 g/cm^3 with
   Ewald).

### 5. Performance

**Confirmed.**

- gqteaMD computes forces in one process. The classical and UFF nonbonded terms are vectorized with
  NumPy; the bonded terms are vectorized too.
- The pair search is an all-pairs search in blocks, run only when the Verlet list is rebuilt. Its
  docstring argues a cell list gains nothing at the box sizes gqteaMD runs.
- The OPLS-AA ethane example (1000 atoms, 30000 steps) takes about 70 minutes on one core.

**Needs investigation.**

- Where the time goes in that run: pair list, nonbonded kernels, bonded terms, RATTLE, or the
  per-step Python overhead. Nothing has been profiled yet.

**Decision D2.** Whether a compiled dependency (for example numba) is acceptable, or the work stays
in NumPy.

**Next steps.**

1. Profile 1000 steps of the ethane example with `cProfile`; write down the top functions.
2. Decide what to optimize from the profile, not before.

### 6. Trajectory formats

**Confirmed.** Output is XYZ only. NPT frames carry the box as an extended-XYZ `Lattice="..."`
comment (`gqteaMD/simulation/engine.py`).

**Needs investigation.** Whether students' tools (VMD, MDAnalysis, OVITO) read gqteaMD's XYZ
with the lattice correctly for NPT trajectories, or whether a binary format is needed.

**Decision D2.** Write DCD by hand (a simple binary format, no dependency), or depend on
MDAnalysis or mdtraj for DCD and XTC.

**Next step.** Load an NPT trajectory in VMD and in MDAnalysis and record what works.

### 7. Periodic quantum forces

**Confirmed.**

- xTB (both paths) and Gaussian see an isolated molecule with unwrapped coordinates; the MD box is
  never passed as a periodic cell.
- xtb-python cannot run periodic GFN2-xTB or GFN-FF.

**Needs investigation.**

- Whether the `xtb` executable of the environment supports periodic boundary conditions for any
  method (GFN-FF is the likely candidate).
- Whether tblite (conda-forge) supports periodic GFN1/GFN2-xTB with forces and a stress tensor,
  and whether it could replace xtb-python.
- Whether Gaussian's `PBC` keyword gives usable forces for MD.

**Decision D6.** Whether condensed-phase quantum MD is a goal for gqteaMD at all.

**Next step.** A one-day survey of the three options above, with a small periodic test system.

### 8. xtb 6.7.1 axis-aligned gradient bug

**Confirmed.**

- xtb 6.7.1 gives wrong GFN2-xTB and GFN1-xTB gradients for an atom pair lying exactly along a
  Cartesian axis. It is fixed in xtb 6.8.0.
- conda-forge xtb-python 22.1 pins xtb below 6.8, and the owner chose on 2026-11-30 to keep
  6.7.1 with xtb-python. Tests avoid axis-aligned geometries; the manual and the student guide warn
  about it.

**Needs investigation.** Whether a newer xtb-python build, or tblite (item 7), removes the pin.

**Decision D6** (together with item 7).

**Next step.** Check conda-forge for an xtb-python that allows xtb 6.8 at each release.

### 9. Triclinic boxes and an anisotropic barostat

**Confirmed.** Boxes are orthorhombic (`gqteaMD/core/cell.py`); the C-rescale barostat scales the
three box lengths by the same factor. Anisotropic and semi-isotropic coupling are out of scope in
the NPT design spec.

**Needs investigation.** Whether any planned system needs them: crystals with non-orthogonal cells,
membranes, or anisotropic stress. If none does, this item can stay closed.

**Decision D7.** Needed or not.

**Next step.** None until D7 is answered.

### 10. Input-builder GUI checks

The GUI is `gqteaMDinputBuilder.py` in the separate gqteaWinToga repository.

**Confirmed.**

- The classical force-field options were checked by compiling the file and by calling its TOML
  writer with a stub `toga` module. The TOML it writes builds a gqteaMD provider, and a legacy
  file's output is byte-identical to before.
- The real Toga window has not been opened with the new widgets, because toga is not installed in
  the gqteaMD environment.
- Minor findings from review, not fixed:
  - table names are found by substring matching in the raw tables text;
  - negative 1-4 scales and a negative DSF alpha are not refused in the GUI;
  - the GUI does not check that `type_charges` covers every atom type.

  gqteaMD itself refuses all three at run time.

**Next steps.**

1. Open the GUI on Windows; build the TIP3P and ethane inputs with it; run them in WSL.
2. Fix the three minor findings.

### 11. UFF water box example not at equilibrium

**Confirmed.** `examples/uff_water_box_npt.toml` runs 5000 steps. Its density is
0.673 +/- 0.005 g/cm^3 over the second half, still falling from 0.70; the example and the manual say
it is not at equilibrium. UFF is not a water model.

**Decision D5.** Extend the run until the density settles (hours of computing, then update the
numbers), or keep it as a short demonstration.

### 12. Deferred minor findings from the D2 reviews

**Confirmed in the code on 2026-12-01.**

- A torsion `n = true` is accepted as `n = 1` (`_torsion_terms` in `classical_params.py` takes any
  finite number equal to an integer, and a TOML boolean converts to 1).
- `_dihedral_gradient_scalar_reference` in `gqteaMD/forces/uff.py` is kept only as the reference of
  a test (`tests/test_geometry.py`).

**Recorded during review, not re-checked since.**

- A wildcard-tie error names only two of the tied keys.
- The formaldehyde improper test cannot tell the atom-index tie-break apart, because its key is
  symmetric.
- Some USER_MANUAL lines added in D2 are longer than the file's usual width.

**Next step.** Fix them in one small cleanup branch with tests.

## Decisions needed from the owner

| ID | Question | Items |
|----|----------|-------|
| D1 | Which large feature comes next: the topology reader, or Ewald/PME? | 2, 3 |
| D2 | Are new dependencies acceptable (ParmEd, numba, MDAnalysis), or does gqteaMD stay with NumPy, SciPy, cclib, ASE and xtb? | 2, 5, 6 |
| D3 | Keep the fixed-position improper rule, or match like LEaP/OpenMM (behind a new key)? | 1 |
| D4 | Rigid water through RATTLE triangle constraints, or SETTLE? | 4 |
| D5 | Extend the UFF water box example to equilibrium, or keep it short? | 11 |
| D6 | Is periodic quantum MD a goal, and should xtb-python be replaced (for example by tblite)? | 7, 8 |
| D7 | Are triclinic boxes or anisotropic pressure coupling needed? | 9 |

## Next steps, in order

**Now (small, no decision needed):**

1. Print the dihedral and improper counts at the first force call (item 1).
2. Open the GUI on Windows with the new widgets; fix its three minor findings (item 10).
3. Clean up the deferred minor findings (item 12).

**Investigations (a day or less each; their results feed the decisions):**

4. Confirm LEaP's improper matching rule (item 1, D3).
5. Profile the ethane example (item 5, D2).
6. Survey a GROMACS OPLS-AA topology and an AMBER prmtop (item 2, D1).
7. Prototype and time plain Ewald on the TIP3P box (item 3, D1).
8. Test rigid water with RATTLE triangle constraints (item 4, D4).
9. Check NPT trajectories in VMD and MDAnalysis (item 6).
10. Survey periodic xTB options: the xtb executable, tblite (items 7 and 8, D6).

**Features (after the decisions; each gets a design spec, a plan and reviews, as D1 and D2 did):**

11. The first of the topology reader and Ewald/PME, as decided in D1; then the other.
12. The improper matching change, if D3 chooses it.
13. Rigid water (D4).
14. Trajectory formats and performance work, as the investigations show the need.
