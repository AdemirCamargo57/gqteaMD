# NPT for gqteaMD: fast nonbonded forces, DSF Coulomb, pressure and a C-rescale barostat

Status: approved design, 2026-12-01. Implementation in three stages (A, B, C), each merged on
its own with the full test suite green.

## Goal

Run NPT molecular dynamics of periodic liquids with the providers that see a periodic box:
Lennard-Jones fluids (e.g. liquid argon) with the `classical` provider, and molecular liquids,
polar ones included (e.g. water), with `uff`. xTB and Gaussian see isolated molecules and stay
NVE/NVT only.

Why three stages: the classical provider takes 460 ms per force call for a 256-atom argon box
(pure-Python loop over all pairs), so an NPT run long enough to reach the density would take
hours; and polar liquids need a better Coulomb treatment than UFF's plain minimum-image cutoff.

Out of scope: anisotropic and semi-isotropic boxes, Ewald/PME, Coulomb terms in the classical
provider, MTK and Monte Carlo barostats, NPH (barostat without thermostat), new `gqteaMD
ensemble` summary columns.

## Stage A: fast nonbonded forces

### Neighbor list (`gqteaMD/forces/neighbors.py`, new)

- `VerletList(cutoff_angstrom, skin_angstrom)`: a vectorized NumPy all-pairs search in row blocks (a cell list has fewer than three cells per axis at the target sizes) of all pairs within
  `cutoff + skin` under the minimum-image convention (orthorhombic cell, non-periodic axes
  allowed), stored as two index arrays `i < j`. No new dependency.
- Validity across box rescaling: with reference positions `r_ref`, reference lengths `L_ref`,
  current lengths `L` and `s = min(1, min_k L_k / L_ref,k)`, the list stays valid while
  `(cutoff + skin) * s - 2 * max_i |mic(r_i - r_ref,i * L / L_ref)| >= cutoff`; otherwise it is
  rebuilt. Without rescaling (`s = 1`) this is the current criterion `max displacement <= skin/2`.
- Counts rebuilds (UFF already reports `neighbor_list_rebuilds` in its metadata).

### Pair kernels (`gqteaMD/forces/pair_kernels.py`, new)

Vectorized functions over pair arrays that return `(energy, forces, virial)`, the virial being
the 3x3 tensor `sum d_ij (x) f_ij` (see Stage C):

- `lennard_jones_12_6(d, epsilon, sigma)` for the classical provider;
- `uff_lennard_jones(d, x_ij, d_ij, shift_cutoff=None)` for UFF (`D[(x/r)^12 - 2(x/r)^6]`,
  optionally shifted to zero at the cutoff, as the current `lj_cutoff_mode = "shift"`);
- `coulomb_plain(d, qq)` (the current UFF Coulomb) and, in Stage B, `coulomb_dsf(d, qq, alpha,
  cutoff)`.

Per-pair parameters (`epsilon`, `sigma`, `x_ij`, `D_ij`, charge products, and the UFF
exclusion/1-4 scale) are gathered with index arrays from per-type tables; the UFF scale lookup is
a precomputed sorted array of excluded and 1-4 pair keys (`i * N + j`) searched with
`np.searchsorted`.

### Providers

- `ClassicalForceProvider`: gains `use_neighbor_list` (default true when a cutoff is set) and
  `neighbor_skin_angstrom` (default 2.0), the same keys UFF has; LJ through the kernel (all
  pairs when there is no cutoff). Bonds stay a loop: there are few of them.
- `UFFForceProvider`: the LJ and Coulomb loops call the kernels on the neighbor-list pairs (or on
  all pairs without a cutoff). Bonded terms unchanged in Stage A.
- Results unchanged: energies and forces equal to the current loops to 1e-10.

Target (reported, not a test): the 256-atom argon box below 10 ms per force call.

## Stage B: damped shifted-force (DSF) Coulomb for UFF

Fennell and Gezelter, J. Chem. Phys. 124, 234104 (2006). For `r <= R_c`, with `k` the Coulomb
constant (`COULOMB_EV_ANGSTROM_PER_E2`):

    E(r) = k q_i q_j [ erfc(a r)/r - erfc(a R_c)/R_c + C (r - R_c) ]
    F(r) = k q_i q_j [ erfc(a r)/r^2 + (2a/sqrt(pi)) exp(-a^2 r^2)/r - C ]     (radial, along d_ij)
    C    = erfc(a R_c)/R_c^2 + (2a/sqrt(pi)) exp(-a^2 R_c^2)/R_c

Energy and force are zero at `R_c`. The constant self term of the original paper is left out:
it changes neither forces nor pressure. Excluded pairs are skipped and 1-4 pairs scaled, as for
plain Coulomb.

- Input: `[force_provider] coulomb = "plain"` (default, the current behavior) or `"dsf"`, and
  `dsf_alpha_per_angstrom` (default 0.2). `"dsf"` requires a cutoff.
- `erfc` comes from `scipy.special.erfc`. SciPy is already in the locked environment (ASE needs
  it); it becomes a declared runtime dependency in `environment.yml` and `pyproject.toml`, and
  `environment.lock.txt` is re-exported in the same branch.

## Stage C: pressure and the C-rescale barostat

### Virial

- `ForceResult` gains `virial: np.ndarray | None = None`: the 3x3 tensor
  `W = sum over terms sum over the term's displacement vectors d of d (x) f_d`, in eV.
- Pair terms (bonds, LJ, Coulomb, DSF) add `d_ij (x) f_ij` (from the kernels).
- UFF angles, torsions and inversions add `sum_a x_a (x) F_a` over the term's atoms, with `x_a`
  the atoms placed by chaining minimum-image vectors from the term's first atom (correct for
  terms that cross the box face).
- xTB, Gaussian and the harmonic mock return `None`.

### Molecular pressure

- Molecules: connected components of the bond graph (classical `bonds`, UFF topology bonds, bond
  constraints). An atom with no bonds is its own molecule. Molecule-local coordinates come from
  walking the graph with minimum-image steps; a molecule wider than half the shortest box side is
  refused.
- `P = (2 K_com + tr W_mol) / (3 V)` with `K_com` the kinetic energy of the molecules' centers of
  mass and `W_mol = W - sum_i (r_i - R_mol(i)) (x) F_i`: intramolecular and constraint forces drop
  out, so no constraint virial is needed. For a monatomic fluid this is the atomic pressure.
- New constants in `core/units.py`: eV/angstrom^3 to bar, and amu/angstrom^3 to g/cm^3.

### LJ tail correction

`[force_provider] tail_correction = true` (classical and UFF, needs a cutoff; default false):

    E_tail = (8 pi / (3 V))   sum_ab N_a N_b eps_ab sigma_ab^3 [ (1/3)(sigma_ab/R_c)^9 - (sigma_ab/R_c)^3 ]
    P_tail = (16 pi / (3 V^2)) sum_ab N_a N_b eps_ab sigma_ab^3 [ (2/3)(sigma_ab/R_c)^9 - (sigma_ab/R_c)^3 ]

(sums over ordered type pairs; for one type these are the textbook
`E_tail = (8/3) pi N rho eps sigma^3 [(1/3)(sigma/R_c)^9 - (sigma/R_c)^3]` and
`P_tail = (16/3) pi rho^2 eps sigma^3 [(2/3)(sigma/R_c)^9 - (sigma/R_c)^3]`, which the tests check). UFF parameters map as `eps = D`, `sigma = x / 2^(1/6)`. The pressure term
enters the virial as `3 V P_tail` on the trace. Refused with `lj_cutoff_mode = "shift"`.

### Logging pressure

- With a barostat, the log gains `volume_A3`, `pressure_bar`, `density_g_cm3` before
  `conserved_eV` (which stays last).
- Without one, `[output] log_pressure = true` adds the same columns to NVE/NVT runs with a
  provider that returns a virial (refused otherwise).

### C-rescale barostat (`gqteaMD/barostats/c_rescale.py`, new package with `base.py`)

Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), isotropic, `eps = ln V`:

    d eps = -(beta_T / tau_p) (P_0 - P - kT/V) dt + sqrt(2 kT beta_T / (V tau_p)) dW

Every `barostat_interval` steps (after the velocity-Verlet step and the thermostat), with
`dt_p = barostat_interval * timestep_fs` and `kT` from the target temperature:

1. draw `d eps` from the equation above (the noise from the barostat's own RNG, seeded by `seed`);
2. `mu = exp(d eps / 3)`; box lengths `L <- mu L`; each molecule's center of mass `R <- mu R`
   with its internal geometry unchanged; its center-of-mass velocity `V <- V / mu` with internal
   velocities unchanged (bonds and RATTLE constraints stay exactly satisfied);
3. recompute forces, energy and virial at the new positions (one extra force call per interval).

Energy bookkeeping: `heat += -(dK + dU + P_0 dV)` over step 2-3; `conserved_energy_term() =
P_0 V + heat`; the engine adds it to `conserved_eV` like the thermostat term, so between barostat
steps (fixed box) `conserved_eV` checks the integration error.

Interface (mirrors the thermostats): `apply(system, state, force_provider) -> (System, State)`,
`conserved_energy_term()`, `restart_state()`, `load_restart_state(saved)`; the engine replaces
`self.system` with the returned one.

Requirements, each a clear error: a thermostat and `temperature_K` (no NPH); a provider that
returns a virial; all three axes periodic; a nonbonded cutoff. A box compressed below twice the
cutoff fails in `Cell.check_cutoff`, whose message is extended for barostat runs.

Parameters, in `[dynamics]`:

| key | default | meaning |
| --- | --- | --- |
| `barostat` | `"none"` | `"c-rescale"` enables NPT |
| `pressure_bar` | 1.0 | target pressure |
| `barostat_tau_fs` | 2000.0 | coupling time |
| `barostat_compressibility_per_bar` | 4.5e-5 | beta_T (only beta_T/tau_p matters) |
| `barostat_interval` | 10 | steps between barostat moves |

Command line (XYZ runs): `--barostat c-rescale`, `--pressure-bar`, `--barostat-tau-fs`.

## Input, output and restarts

- `RESTART` already stores the cell lengths; the barostat state (`kind`, heat, RNG as JSON) is
  saved as `barostat_*` arrays and restored on resume like the thermostat state (same notes when it
  starts fresh). `write_restart` gains `barostat=`.
- `GEOMETRY` comment lines gain `cell=a,b,c`; `resume_from_GEOMETRY` uses it, and falls back to
  the TOML `[cell]` for older files.
- Barostat runs add `Lattice="a 0 0 0 b 0 0 0 c"` (extended-XYZ key) to every trajectory frame
  comment; other runs write the same files as before.
- Examples: `examples/classical_argon_npt.toml` with a 256-atom fcc argon box generated by
  `tools/make_argon_box.py`; `examples/uff_water_box_npt.toml` (DSF, H-bond constraints, 1 fs).
- Companion GUI (`gqteaMDinputBuilder.py`, separate repo): barostat row (none/c-rescale, pressure,
  tau, compressibility, interval), UFF Coulomb method and alpha, tail correction, `log_pressure`,
  classical neighbor-list skin, `MANUAL_SUMMARY`; checked with `py_compile` and a
  `generate_toml` run.
- Docs: manual section "Barostat (NPT)", DSF, tail correction, pressure logging; Current
  Limitations loses "Barostats" and "Neighbor lists for large classical simulations"; README,
  website, student guide (box -> NVT -> NPT workflow), CHANGELOG, CLAUDE.md.

## Testing

### Stage A

- Kernels and providers equal a straightforward pair-loop reference to 1e-10 (energy, forces):
  classical and UFF, exclusions and 1-4 scales, `shift` mode, pairs at the cutoff, pairs across
  the box face. All existing tests unchanged.
- The neighbor list equals all pairs within the cutoff, also after the box shrinks and grows.

### Stage B

- DSF force equals -dE/dr (finite differences); energy and force are zero at the cutoff.
- NVE water box: energy drift far below plain-cutoff Coulomb.

### Stage C

- Virial against finite differences of the energy under box strain, `W_xx = -L_x dU/dL_x` with
  atoms scaled along x, for every term type (bond, angle, torsion, inversion, LJ, Coulomb, DSF),
  including molecules across the box face. The tail correction is checked against the
  single-type formulas above.
- Molecular pressure: equals the atomic one for a monatomic fluid; unchanged by intramolecular
  forces and constraints.
- NVT LJ fluid: pressure against the Johnson-Kolafa-Gubbins (1993) equation of state at a liquid
  state point, within statistical error.
- Exact barostat test: non-interacting particles (epsilon = 0) give
  `P(V) ~ V^N exp(-P_0 V / kT)`, so `<V> = (N + 1) kT / P_0` and `Var(V) = (N + 1) (kT / P_0)^2`,
  with N the number of molecules (total momentum zero, so the center-of-mass kinetic energy has
  3N - 3 degrees of freedom and the kT/V term supplies the rest).
- NPT LJ fluid: `<P> = P_0` within statistical error; `conserved_eV` varies only by the
  integration error.
- Constraints stay satisfied through rescaling; restarts continue bit for bit (box included);
  GEOMETRY carries the cell; every refusal has its message.

### Reported runs for the documentation

- 256 argon atoms, 87 K, 1 bar, tail correction: density against experiment (1.395 g/cm^3) and
  literature values for the LJ model.
- UFF water box, 300 K, 1 bar: the density, reported as UFF's result (UFF is not parameterized
  for liquid water; the manual says so).

Success: all tests pass; NPT argon reaches its density in minutes of wall time; the examples run
as documented.
