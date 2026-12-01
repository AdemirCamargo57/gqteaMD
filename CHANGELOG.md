# Changelog

All notable changes to gqteaMD. Versions follow [semantic versioning](https://semver.org/) in
spirit: before 1.0, a minor version may change the input or the results.

## Unreleased

## 0.12.0 — 2026-12-01

NPT with the C-rescale barostat and a logged molecular pressure, a Langevin thermostat, thermostat state in restart files, and a fixed-charge classical force field (angles, dihedrals, impropers, Coulomb, 1-4 scaling, by atom type).

### Added
- Classical force-field tables: bonds and angles by atom type (`bond_types`, `angle_types`),
  `energy_unit` (`eV`, `kcal/mol`, `kJ/mol`), fixed charges (`charges`, `type_charges`) with plain or
  damped shifted-force Coulomb, 1-2/1-3 exclusions and 1-4 scaling (`nonbonded_exclusions`,
  `lj_14_scale`, `electrostatic_14_scale`), `combining_rule`, `atom_types = { repeat = [...] }` and
  `detect_bonds` (bonds from the geometry). Harmonic terms are `1/2 k`; a table without these keys
  behaves as before.
- Classical dihedrals and impropers: `[force_provider.dihedral_types."A-B-C-D"]` with periodic
  `terms = [{ k, n, phase }]` or `opls = [V1, V2, V3, V4]` (converted to periodic terms), and
  `[force_provider.improper_types."A-B-C-D"]` (AMBER ordering, center third). `X` wildcards match
  any type; the most specific key wins and a tie is an error. `missing_dihedrals = "error" | "zero"`
  decides what a dihedral with no matching key does.
- Classical `lj_cutoff_mode = "shift"` (as in UFF): the LJ energy is zero at the cutoff, forces
  unchanged, so periodic NVE runs conserve energy (needs a cutoff, not with `tail_correction`).
- Examples: a flexible TIP3P water box in NPT (`examples/classical_tip3p_water_box_npt.toml`;
  1.011 g/cm^3 over the second half of 20 ps), an OPLS-AA ethane box in NPT
  (`examples/classical_ethane_opls_npt.toml`; 0.540 g/cm^3 at 184 K, experiment about 0.54), and
  NVE energy-conservation tests.
- NPT: a stochastic cell-rescaling barostat, `[dynamics] barostat = "c-rescale"` with
  `pressure_bar`, `barostat_tau_fs`, `barostat_compressibility_per_bar` and `barostat_interval`
  (classical and UFF with a cutoff, with a thermostat). It scales the box and the molecular
  centers of mass, keeps constraints, books its energy in `conserved_eV`, and restarts exactly;
  trajectories carry `Lattice=` and GEOMETRY the cell. Examples: liquid argon (1.407 g/cm^3 at
  87 K and 1 bar; experiment 1.395) and a UFF water box.
- Pressure: `[output] log_pressure = true` adds `volume_A3`, `pressure_bar` and `density_g_cm3`
  to the log for classical and UFF runs. The pressure is the molecular one (molecules from bonds
  and constraints) from the virial that both providers now return; on a dilute Lennard-Jones gas
  it gives Z = 0.921 against 0.920 from the second virial coefficient (a check of the virial and
  the kinetic part; the tail-correction formulas are tested on their own).
- `[force_provider] tail_correction = true` (classical and UFF, with a cutoff): the Lennard-Jones
  energy and pressure beyond the cutoff.
- UFF damped shifted-force Coulomb: `[force_provider] coulomb = "dsf"` with
  `dsf_alpha_per_angstrom` (default 0.2) and a cutoff. Energy and force go smoothly to zero at
  the cutoff, so periodic polar liquids conserve energy: on a 27-water box (5.0 angstrom cutoff,
  shifted Lennard-Jones, 0.5 fs, 150 fs NVE) the total energy varied by about 52 meV instead of
  about 176 eV with the plain cutoff. `coulomb = "plain"` stays the default.
  SciPy (`erfc`) becomes a declared dependency; it was already in the locked environment.
- A Langevin thermostat: `[dynamics] thermostat = "langevin"` (`--thermostat langevin`), with
  `thermostat_tau_fs` as the friction time 1/gamma. After every step each velocity is damped and
  given new noise, the exact Ornstein-Uhlenbeck step (the OBABO scheme of Bussi and Parrinello,
  2007), so every atom is thermalized on its own. The noise has no center-of-mass part and is
  projected onto bond constraints, so the temperature is canonical over
  `System.degrees_of_freedom`. `conserved_eV` = K + V + the heat exchanged; `seed` makes the
  noise reproducible, and restart files continue it exactly.
- Restart files store the thermostat's state: the Nose-Hoover chain's positions and momenta, or
  the heat the Bussi thermostat exchanged and its random-number stream. A run resumed from
  `RESTART` with the same thermostat now continues the interrupted run exactly (the same
  trajectory and `conserved_eV` as a run that was never stopped) instead of restarting the
  thermostat. With another thermostat or chain length, an older `RESTART`, or a `GEOMETRY` from a
  later step than `RESTART`, the thermostat starts fresh as before, and the run prints a note.

### Changed
- UFF and the classical provider share the topology and nonbonded pair code
  (`forces/topology.py`, `forces/nonbonded.py`); results are unchanged.
- UFF computes its nonbonded pairs once per force call for both Lennard-Jones and Coulomb, and
  the classical provider reports its neighbor list in the metadata like UFF.
- Classical and UFF nonbonded forces (Lennard-Jones, Coulomb) are vectorized over pairs, and the
  classical provider gains the Verlet neighbor list UFF had (`use_neighbor_list`,
  `neighbor_skin_angstrom`, on by default with a cutoff): a 256-atom liquid-argon box takes
  1.3 ms per force call instead of 440 ms, and UFF boxes are about 9 times faster, with the same
  energies and forces (to 1e-10). Invalid classical Lennard-Jones parameters are now refused
  when the input is read.
- Classical TOML parsing, legacy tables: `exclude_bonded = "false"` (a string) now means false (it
  was read as true); a missing `epsilon_ev` or `sigma_angstrom` is a clear ValueError; a `bonds`
  entry with only `atoms` takes its parameters from `bond_types`.
- Bond detection (`detect_bonds`, shared with UFF) is vectorized: 648 atoms take 0.02 s instead
  of 1.7 s, and 5184 atoms 0.6 s instead of about 110 s; the bonds are the same. The error for an
  element without a covalent radius now reads "bond detection has no covalent radius for A-B".
- Classical `coulomb` or `dsf_alpha_per_angstrom` without `charges` or `type_charges` is now an
  error. A classical table without force-field keys that uses `bond_types`, `detect_bonds`,
  `energy_unit` or `combining_rule` prints a note on stderr that it runs in the old mode (1-2
  exclusions only, no 1-4 scaling); tables with only the old keys print nothing.
- UFF's dihedral gradient now uses the shared vectorized form (`forces/geometry.py`, also used by
  the classical torsions); UFF results are unchanged. The classical harmonic angles now use the
  atan2 form, which is more precise near 180 degrees.
- The classical provider refuses non-finite parameter values (`nan`, `inf`), and in force-field
  mode a bond listed twice is an error (legacy tables still accept it).
- The molecular NPT examples (TIP3P, UFF water box, ethane) use the Langevin thermostat: a global
  thermostat (Bussi) left whole-molecule translation and rotation hot and vibrations cold for tens
  of ps in flexible molecules, which biased the density (the manual's thermostat section has the
  numbers). Liquid argon stays on Bussi.

### Fixed
- The Bussi and Langevin thermostats and the barostat draw their noise from their own random
  streams derived from `seed` (before, they shared the initial velocities' stream, so a Langevin
  run's first noise kick repeated the initial velocities and heated the system). Seeded NVE runs
  are unchanged; seeded thermostat runs follow different trajectories than in 0.11.

## 0.11.0 — 2026-11-30

Ensembles of runs, a Nose-Hoover chain thermostat with a logged conserved energy, and analytic (7x faster) UFF forces.

### Added
- `gqteaMD ensemble input.toml --runs N [--parallel P] [--seed-start S]`: the same input run
  N times with different seeds, P at a time, each in its own folder with a standalone
  `input.toml`, and an `ensemble_summary.txt` with every run's seed, status, steps, mean
  temperature and total-energy range and drift, plus the mean and spread over the runs.
- `gqteaMD.config.dump_config`, which writes a configuration back as TOML.
- A Nose-Hoover chain thermostat: `[dynamics] thermostat = "nose-hoover"`, with
  `thermostat_chain_length` (default 3) and `thermostat_tau_fs`; `--thermostat nose-hoover`
  and `--thermostat-chain-length` for runs from an XYZ file. Deterministic canonical sampling
  (Martyna-Klein-Tuckerman chains, time-reversible integration). UFF ethanol at 300 K over
  10 ps: mean 297 K with canonical kinetic-energy fluctuations.
- With a thermostat, the MD log gains a last column `conserved_eV`: K + V plus the
  thermostat's energy (the heat the Bussi thermostat exchanged, or the Nose-Hoover chain's
  energy), which only the integration error changes. `gqteaMD ensemble` reports its range
  and drift for thermostatted runs.

### Changed
- UFF torsion and inversion forces are analytic instead of finite differences: UFF runs are
  about 7 times faster (ethanol and ethene, 1000 steps), with the same forces to 1e-11
  eV/angstrom and the same trajectories.

## 0.10.0 — 2026-11-30

Bond constraints for 1 fs time steps, and velocity and force trajectories from TOML runs.

### Added
- Bond constraints with RATTLE: `[constraints] h_bonds = true` keeps every bond to hydrogen at
  its length in the input geometry, and `bonds = [...]` adds pairs (with optional lengths);
  `--constrain-h-bonds` for runs from an XYZ file. A 1 fs time step then conserves the energy
  about as well as 0.5 fs without constraints (ethanol, GFN2-xTB: total energy within 4.1 meV
  over 500 fs, against 3.0 meV at 0.5 fs and 11.4 meV at 1 fs without constraints), which
  halves the number of xTB or Gaussian calculations. The temperature, the initial velocities
  and the Bussi thermostat count 3N - 3 - N_constraints degrees of freedom.
- Covalent radii for every element (core/covalent_radii.py), for bond detection.
- `[output] velocity_trajectory` and `force_trajectory` in TOML runs: velocity and force
  trajectories, one frame every `log_interval` steps (until now only runs from an XYZ file
  could write them, with `--velocities` and `--forces`).
- `gqteaMD run ... --traceback` shows the full Python traceback of an error instead of the
  one-line message, which now mentions the option.

## 0.9.0 — 2026-11-30

The first release published on GitHub, with a wheel and the exact tested environment
(`environment.lock.txt`).

### Changed — please read before upgrading
- **Linux only.** gqteaMD runs on Oracle Linux 9 (workstation or cluster), other x86-64 Linux,
  or Linux under WSL2; `gqteaMD` stops with an error on Windows and macOS. The Windows-only
  Gaussian code (the `.exe` launchers, the 32-bit memory check) is gone; `--gaussian-home` now
  looks for `g16`, `g09` or `g03` and fails clearly if none is there.
- **Conda environment.** The environment comes from conda-forge: `environment.lock.txt` (exact,
  tested) and `environment.yml` (loose, for development). Python 3.12. xTB (the `xtb`
  executable, xtb-python and ASE) is part of it; the pip extra `[xtb]` is gone.
- **Excited-state dynamics removed.** Surface hopping (`[surface_hopping]`, the `tully_model`
  and `gaussian_td` providers) moved to the separate program gqteashmd.
- **xtb-python sees an isolated molecule.** The xtb-python path no longer passes the MD box as
  a periodic cell, like the xtb executable and Gaussian paths. Periodic GFN2-xTB and GFN-FF
  failed in xtb-python, and periodic GFN1-xTB gave a different energy.
- **Hydrogen mass 1.008** (the IUPAC conventional value) instead of 1.00784: runs with
  hydrogen differ slightly from earlier ones started from the same state.

### Added
- Gaussian: every SCF after the first starts from the previous step's orbitals (`Guess=Read`,
  `%OldChk`); TOML `reuse_guess` (default `true`) and `--no-reuse-guess`. Same energies (within
  4e-8 eV in the measured runs) with 20-30 % fewer SCF cycles.
- Atomic masses for every element 1-118 (IUPAC 2016, via ASE), instead of 25 elements.
- A nonbonded cutoff longer than half the shortest periodic box length is refused (classical
  and UFF providers); before, the minimum-image convention silently missed interactions.
- The project website, https://ademircamargo57.github.io/gqteaMD/, with a usage guide for
  students and the manual as HTML; the example `examples/xtb_ethanol_nve.toml` behind it.
- Tests that run the real programs: the xtb executable and xtb-python (forces against finite
  differences, the two paths against each other, every method name), and Gaussian 16 where
  `g16` is on `PATH`. Continuous integration on GitHub in an Oracle Linux 9 container with the
  lock environment.
- MIT license.

### Fixed
- GFN0-xTB could not run in the conda environment (its parameter file was not found):
  gqteaMD sets `XTBPATH` to the environment's xtb parameters when it is unset. GFN0-xTB needs
  the xtb executable (`command`); xtb-python cannot run it.

### Known issues
- xtb 6.7.1, which conda-forge's xtb-python requires, gives wrong GFN2-xTB and GFN1-xTB forces
  for an atom pair exactly along a Cartesian axis (fixed in xtb 6.8.0). In dynamics this
  affects at most the first step of such a starting geometry; see the manual, section 12.
- No barostat, no constraints, no thermostat other than Bussi; no periodic quantum
  calculation (xTB and Gaussian see an isolated molecule or cluster).

## Earlier versions

Not published as GitHub releases; summarised from the git history.

- **0.8.0** (2026-06-30): Tully fewest-switches surface hopping (removed again in 0.9.0).
- **0.6.0-0.7.0** (2026-06-29/30): the Bussi-Donadio-Parrinello (CSVR) thermostat for NVT.
- **0.3.0-0.3.2** (2026-05-05/09): the xTB force provider; CPU time in the MD log;
  `omp_num_threads` for xTB.
- **0.2.1** (2026-05-03): the first packaged version: velocity Verlet with harmonic,
  classical, UFF and Gaussian forces.
