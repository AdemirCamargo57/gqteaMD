# CLAUDE.md

Guidance for working in the **gqteaMD** repository. For end-user documentation
see [README.md](README.md) and [USER_MANUAL.md](USER_MANUAL.md).

## Overview

gqteaMD is a modular molecular-dynamics driver built around velocity-Verlet
integration and swappable force providers. Force backends: `harmonic` (mock,
for tests/dry runs), `classical` (a fixed-charge force field: harmonic bonds and angles by atom type, Lennard-Jones, plain or DSF Coulomb, 1-2/1-3 exclusions and 1-4 scaling, periodic and OPLS dihedrals, AMBER-style impropers, wildcard type matching, optional shifted LJ cutoff, bond detection, energy units), `uff` (a UFF
subset), `xtb` (via xtb-python/ASE or the xTB executable), and `gaussian`
(single-point forces). Temperature control is available via the Bussi (CSVR),
Nose-Hoover chain or Langevin thermostat for NVT; the default is NVE; the C-rescale barostat gives NPT for classical and UFF runs. Scope is ground-state classical and quantum
MD only: excited-state / surface-hopping dynamics live in the separate
`gqteashmd` program and must not be added here.

**Linux only** (Oracle Linux 9 workstation/cluster, or WSL2): `cli.main()` exits
on any other platform. The environment is conda (conda-forge) — `environment.yml`
(dev, loose) and `environment.lock.txt` (exact linux-64, tested in CI). Python
3.12; numpy, scipy, cclib, ase, the `xtb` executable and xtb-python all come from conda.
Gaussian 16 is external (in WSL: `/usr/local/g16`, sourced from `~/.bashrc`).
Developer details: [docs/development.md](docs/development.md). Remaining gaps, owner decisions
and next steps: [ROADMAP.md](ROADMAP.md) (keep it current when an item is done or decided).

## Commands

The source is `C:\gqteaMD\venv\src` = `/mnt/c/gqteaMD/venv/src` in WSL. **Run
Python, tests and gqteaMD inside WSL**, in the `gqteamd-dev` conda env — the old
Windows venv was deleted on 2026-11-30 (only `src` is left in `C:\gqteaMD\venv`), so
there is no Windows Python for this project, and the suite does not pass on Windows. From the Windows side, wrap commands like:
`wsl -e bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteamd-dev && cd /mnt/c/gqteaMD/venv/src && <cmd>'`

- Create env (once): `conda env create -f environment.yml`, then `pip install -e . --no-deps`
- Tests: `python -m pytest -p no:cacheprovider` (currently 503 passing; `-rs` shows
  skips — the real Gaussian test skips where `g16` is not on PATH, e.g. CI)
- Run from TOML: `gqteaMD run <config.toml>`
- Run from XYZ: `gqteaMD run <geom.xyz> --dt-fs 0.5 --time-fs 10 --force-provider uff`
- Ensemble of seeds: `gqteaMD ensemble <config.toml> --runs N --parallel P` (needs `temperature_K`)
- Reinstall after `pyproject.toml` version/entry-point changes: `pip install -e . --no-deps`
- After changing `environment.yml`: update the env, re-run tests, then re-export
  `conda list -n gqteamd-dev --explicit --md5 > environment.lock.txt` in the same branch.

## Architecture

Data flow: `cli.py`/`config.py` build a `System` + `State`, then
`simulation/engine.py` runs the loop: each step calls the `Integrator`, which
calls the `ForceProvider`; an optional `Thermostat`, then an optional `Barostat` (which replaces the
`System`: new cell), are applied after the step; then outputs/restarts are written.

- `core/`
  - `state.py` — immutable frozen dataclasses `System` (symbols, masses, cell,
    bond `constraints`; `degrees_of_freedom` = 3N−3−N_constraints) and `State`
    (positions, velocities, forces, energy, step, image flags). Kinetic energy and
    `temperature(masses, degrees_of_freedom)`.
  - `cell.py` — orthorhombic cell: periodic `wrap` and `minimum_image_displacement`.
  - `units.py` — single source of truth for all unit-conversion constants.
  - `masses.py` — built-in atomic mass table; `covalent_radii.py` — radii for bond detection.
  - `constraints.py` — `BondConstraint`, H-bond detection, `Rattle` (SHAKE positions,
    RATTLE velocities).
  - `velocities.py` — Maxwell-Boltzmann initial velocities + COM-motion removal;
    `initial_velocities(system, ...)` also respects the constraints.
  - `molecules.py` — `Molecules`: bond-graph pieces rebuilt across box faces (pressure, later the barostat).
  - `pressure.py` — `PressureCalculator`: molecular pressure from `State.virial`; `density_g_cm3`.
- `forces/` — `base.py` defines the `ForceProvider` Protocol and
  `ForceResult(energy, forces, metadata, virial)` (virial 3x3 in eV, `sum d (x) f`; classical and UFF compute it, others return None). Implementations: `mock.py`,
  `classical.py` (harmonic bonds and angles, periodic/OPLS dihedrals, impropers, LJ (`lj_cutoff_mode` plain or shift),
  fixed-charge Coulomb plain/DSF, exclusions and 1-4 scaling, parameters by atom type), `classical_params.py`
  (the TOML parser of the classical provider), `classical_types.py` (`ClassicalTypeTables`: bond, angle, dihedral and
  improper lookup; `match_torsion` with `X` wildcards, the most specific key wins, a tie is an error;
  `MISSING_DIHEDRAL_POLICIES`),
  `uff.py` (+ `uff_parameters.py`), `xtb.py`, `gaussian.py`.
  `topology.py` (bond detection; angle, torsion and inversion generation) and `nonbonded.py` (pair selection
  with exclusions and 1-4 scales, Coulomb) are shared by UFF and classical; `geometry.py` holds the vectorized
  harmonic bonds and angles, `dihedral_angles` (Blondel-Karplus gradient) and `periodic_torsions`, with the virial.
  `neighbors.py` (vectorized pair search, `VerletList`, valid under box rescaling) and
  `pair_kernels.py` (vectorized LJ, plain and damped-shifted-force Coulomb kernels; `reduce_pairs` returns energy, forces and
  the virial `sum d (x) f`) serve the classical and UFF nonbonded terms.
- `integrators/velocity_verlet.py` — the NVE integrator; becomes RATTLE when
  `system.constraints` is non-empty.
- `barostats/` — `base.py` (`Barostat` protocol: `apply(system, state, provider) -> (System, State)`,
  `conserved_energy_term(system)`, restart state), `c_rescale.py` (Bernetti-Bussi C-rescale:
  molecular COM scaling every `barostat_interval` steps, forces recomputed, heat booked).
- `thermostats/` — `base.py` (`Thermostat` Protocol: `apply`,
  `conserved_energy_term`, `restart_state`, `load_restart_state`), `bussi.py`
  (CSVR/NVT), `nose_hoover.py` (Nose-Hoover chain, MTTK 1996 integration with
  Suzuki-Yoshida weights), `langevin.py` (exact Ornstein-Uhlenbeck step after each
  VV step = OBABO; noise without COM part, RATTLE-projected; `thermostat_tau_fs` = 1/gamma).
- `io/` — `xyz.py` (XYZ + GEOMETRY frames), `restart.py` (NumPy `.npz` restart).
- `simulation/engine.py` — `Simulation` loop, logging, restart writing.
- `simulation/ensemble.py` — `gqteaMD ensemble`: one run folder per seed, each with a
  standalone `input.toml` (written by `config.dump_config`), run as `gqteaMD run`
  subprocesses, then `ensemble_summary.txt`.
- `cli.py` — argparse + `_build_force_provider` / `_build_thermostat` builders.
- `config.py` — TOML loader, and `dump_config` (TOML writer; stdlib can only read TOML).

## Conventions / invariants

- **Internal units everywhere**: length Å, time fs, mass amu, energy eV,
  force eV/Å, temperature K. Convert only at provider boundaries (e.g. Gaussian
  Hartree/Bohr, xTB).
- `System`/`State` are **frozen** — never mutate; create new snapshots with
  `state.with_updates(...)`.
- **All unit conversions come from `core/units.py`** — never hardcode a constant
  (e.g. use `EV_PER_ANGSTROM_PER_AMU_TO_ANGSTROM_PER_FS2`, not its literal value).
- A new force backend implements the `ForceProvider` protocol (`compute()`
  returning `ForceResult`) and is wired into the builders in `cli.py`.
- Tests live in `tests/`, mirror module names, and prefer physics-consistency
  checks (analytic-vs-finite-difference forces, energy conservation, temperature
  targets) over hardcoded numbers.

## Gotchas

- A barostat changes `System.cell` during the run: code must take the cell from the current
  system, never cache it; image flags are recomputed after each barostat move so unwrapped
  coordinates stay continuous.
- The logged pressure is the molecular one (molecules = bond graph + constraints); UFF's
  bonded virial is `sum x_i (x) F_i` over molecule-unwrapped coordinates, exact only because
  every bonded term lies within one molecule. `tests/virial_checks.py` checks a virial against
  the box-strain derivative, except with `tail_correction`: P_tail includes the cutoff impulse
  term, so it is not -dE_tail/dV (correct for a plain cutoff; do not 'fix' it).

- Classical harmonic terms are `1/2 k (x - x0)^2`: AMBER/OPLS `K` must be doubled. A classical TOML
  without force-field keys stays in legacy mode (`exclude_bonded`, no 1-4 scaling) and must keep its
  results: `tests/test_force_regression.py` checks them against `tests/data/force_baseline.npz`
  (made by `tools/make_force_baseline.py`); never regenerate the baseline to make that test pass.
- Minimum-image convention breaks if a nonbonded cutoff exceeds half the
  shortest periodic box length (L/2); `Cell.check_cutoff` makes the classical and
  UFF providers refuse that. The neighbor-list skin (classical and UFF) does **not** count: the
  list stores pairs and forces recompute the minimum-image distance (a test
  checks list vs all-pairs with cutoff = L/2 and a large skin).
- Gaussian reuses the previous step's orbitals (`reuse_guess`, default on:
  `Guess=Read` + `%OldChk`), but only after a step of the *same run* succeeded,
  never from a stale checkpoint. A `Guess` keyword in the user's route wins.
- `core/masses.py` covers Z = 1-118 (IUPAC 2016 via ASE, regenerated, not hand-typed),
  hydrogen included (1.008, the conventional value; it was 1.00784 until 2026-11-30).
- All UFF forces are analytic (torsions and inversions since 2026-11-30, through
  `_dihedral_gradient` and `_out_of_plane_gradient`); `_torsion_energy`,
  `_inversion_energy` and `_angle_energy` are the per-term energies the force tests
  differentiate, not dead code.
- NVE conserves the logged `total_eV`; NVT deliberately does **not** — the
  thermostat exchanges energy with a heat bath. With a thermostat the log gets an
  8th column, `conserved_eV` = total + `thermostat.conserved_energy_term()`, which
  only the integration error should change (Bussi, Langevin: heat exchanged; NHC: chain energy).
  Tools reading the log must go by header name or tolerate the extra column.
- `[dynamics] temperature_K` does not generate velocities when explicit velocities
  are supplied or when resuming from a restart file. A configured thermostat still
  applies on resume (`_build_thermostat` runs for every TOML run), and `_restore_thermostat`
  loads its state (NHC chain, Bussi heat and RNG) from the `thermostat_*` arrays of RESTART
  (`restart_state` / `load_restart_state`), so a resumed run matches the uninterrupted one
  bit for bit (`tests/test_thermostat_restart.py`). It starts fresh, with a note on stderr, for
  another kind or chain length, an old RESTART, or a GEOMETRY at a different step than RESTART.
  A new thermostat must implement both methods, or `write_restart` fails.
- xTB (both paths) and Gaussian see an **isolated molecule** with unwrapped
  coordinates; the MD box is never passed as a periodic cell (xtb-python cannot
  do periodic GFN2-xTB or GFN-FF).
- xtb 6.7.1 (pinned by conda-forge xtb-python 22.1: xtb <6.8) gives wrong GFN2/GFN1
  gradients for an atom pair exactly along a Cartesian axis (fixed in xtb 6.8.0). Test
  geometries for xTB must avoid axis-aligned pairs, or a finite-difference check fails
  on some components; the user chose to keep 6.7.1 + xtb-python for now (2026-11-30).
- Never import `xtb` (e.g. `pytest.importorskip("xtb...")`) before the provider runs:
  OpenMP reads `OMP_NUM_THREADS` when libxtb loads, and `XTBForceProvider` sets it only in
  `compute()`. Imported early, xtb uses all cores and small molecules run ~10x slower. In
  tests, check with `importlib.util.find_spec("xtb")` instead.
- Anything that computes a temperature or a kinetic-energy target must use
  `system.degrees_of_freedom`, not 3N−3: bond constraints remove one each.
- Global thermostats (Bussi, NHC) leave flexible molecules started from a lattice with translation and rotation
  hot and vibrations cold for tens of ps, which biases NPT densities; the molecular NPT examples use Langevin.
  Check with a translation/rotation/vibration temperature split, not the overall temperature.
  Frames already equilibrated (e.g. with Langevin) are fine to continue with Bussi/NHC; only the
  lattice or built-start transient is the problem.
- Random streams: initial velocities use `np.random.default_rng(seed)`, the Bussi/Langevin
  thermostats `[seed, 1]` and the barostat `[seed, 2]` (cli.py). Never give two of them the same
  stream: a Langevin run's first kick would repeat the initial velocities and heat the system.
- `.gitattributes` forces LF for all text files; keep it that way (the files are
  edited from Windows and run in Linux).

## Releases

The version lives only in `pyproject.toml` (`gqteaMD --version` reads the installed
metadata, so reinstall after changing it). Every release gets a `CHANGELOG.md` entry, a
`vX.Y.Z` tag, and a GitHub Release with exactly two assets: the wheel and
`environment.lock.txt`. Before tagging, `tools/release/clean_install_check.sh X.Y.Z` must print
PASS on the merge commit. After the release, `main` moves to the next `X.Y.Z.dev0` with an
empty `## Unreleased` CHANGELOG section (after 0.12.0: `0.13.0.dev0`). The full checklist is
in docs/development.md, "Making a release".
`gh` is installed in WSL (`tools` conda env, linked in `~/.local/bin`) and logged in as
AdemirCamargo57 (repo scope), so step 6 can run `gh release create` from WSL; still ask the
owner before publishing a release. Git pushes stay with Windows Git.

## Website

`docs/` is the GitHub Pages site (see docs/development.md, "The website"). After editing
`USER_MANUAL.md`, run `python tools/site/make_manual.py` (regenerates `docs/manual.html` and
`docs/USER_MANUAL.md`); `tests/test_site.py` fails while they are stale. The energy figure and
`trajectory.json` come from `tools/site/make_figures.py` on a real run of
`examples/xtb_ethanol_nve.toml`, and the site test checks the captions against the figure data.

## Related project

`gqteaMDinputBuilder.py` (a Toga GUI) at `C:\AJCamargo\gqteaWinToga\venv\src`
generates gqteaMD TOML input files in a **separate** repo. When the gqteaMD TOML
schema changes (e.g. new `[dynamics]` keys), keep that file's `generate_toml`,
its force-provider widgets, and `MANUAL_SUMMARY` in sync. That GUI runs on
Windows but writes TOML for Linux (Linux command names such as `g16`, `xtb`).
`toga` is not installed in the gqteaMD environment, so validate that file with
`python -m py_compile` rather than running it.
