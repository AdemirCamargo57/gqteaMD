# gqteaMD User Manual

gqteaMD is a Python molecular dynamics program that uses velocity Verlet integration and modular force providers. It can read atomic coordinates from XYZ files, propagate atoms in an orthorhombic simulation box, and obtain forces from a simple harmonic test potential, a first classical force-field provider, a first UFF provider, xTB single-point calculations, or Gaussian single-point force calculations. It runs on Linux only (Oracle Linux, other distributions, or WSL2), in a conda environment from conda-forge.

## Index

- [1. Requirements](#1-requirements)
- [2. Installation](#2-installation)
  - [Install Conda (Once)](#install-conda-once)
  - [Install A Release](#install-a-release)
  - [Install gqteaMD](#install-gqteamd)
  - [On Windows: Use WSL](#on-windows-use-wsl)
  - [Updating After Code Changes](#updating-after-code-changes)
  - [Gaussian Setup](#gaussian-setup)
  - [Batch Jobs On A Cluster](#batch-jobs-on-a-cluster)
- [3. Packaging gqteaMD For Students](#3-packaging-gqteamd-for-students)
  - [Build The Package](#build-the-package)
  - [What To Give Students](#what-to-give-students)
  - [Student Installation](#student-installation)
  - [Student Quick Run Without TOML](#student-quick-run-without-toml)
- [4. Running The Example](#4-running-the-example)
- [5. Easy Gaussian Run From A Folder With An XYZ File](#5-easy-gaussian-run-from-a-folder-with-an-xyz-file)
- [6. Input XYZ File](#6-input-xyz-file)
- [7. Configuration File](#7-configuration-file)
  - [Ensembles: The Same Input With Different Seeds](#ensembles-the-same-input-with-different-seeds)
- [8. Configuration Sections](#8-configuration-sections)
  - [`[input]`](#input)
  - [`[cell]`](#cell)
  - [`[dynamics]`](#dynamics)
  - [`[force_provider]`](#force_provider)
  - [`[output]`](#output)
  - [`[restart]`](#restart)
  - [Thermostat (NVT Temperature Control)](#thermostat-nvt-temperature-control)
  - [Barostat (NPT Pressure Control)](#barostat-npt-pressure-control)
  - [`[constraints]` (Bond Constraints)](#constraints-bond-constraints)
- [9. Harmonic Force Provider](#9-harmonic-force-provider)
- [10. Classical Force Provider](#10-classical-force-provider)
- [11. UFF Force Provider](#11-uff-force-provider)
- [12. xTB Force Provider](#12-xtb-force-provider)
- [13. Important xTB/PBC Note](#13-important-xtbpbc-note)
- [14. Gaussian Force Provider](#14-gaussian-force-provider)
- [15. Important Gaussian/PBC Note](#15-important-gaussianpbc-note)
- [16. Output Files](#16-output-files)
  - [MD Log](#md-log)
  - [XYZ Trajectory](#xyz-trajectory)
  - [GEOMETRY, Velocity, And Force Files](#geometry-velocity-and-force-files)
  - [Restart File](#restart-file)
- [17. Units](#17-units)
- [18. Testing](#18-testing)
- [19. Troubleshooting](#19-troubleshooting)
  - [`gqteaMD runs only on Linux`](#gqteamd-runs-only-on-linux)
  - [`gqteaMD: command not found`](#gqteamd-command-not-found)
  - [The error message is not enough](#the-error-message-is-not-enough)
  - [Gaussian command fails](#gaussian-command-fails)
  - [xTB fails](#xtb-fails)
  - [`No built-in atomic mass for element`](#no-built-in-atomic-mass-for-element)
  - [Energy jumps in Gaussian MD](#energy-jumps-in-gaussian-md)
- [20. Current Limitations](#20-current-limitations)
- [21. Recommended First Workflow](#21-recommended-first-workflow)

## 1. Requirements

gqteaMD runs **only on Linux**:

- Oracle Linux 9, on a workstation or a cluster (the tested system);
- other x86-64 Linux distributions;
- Linux under WSL2 on Windows, for example the Oracle Linux 9 WSL distribution.

On any other system `gqteaMD` stops at once with:

```text
gqteaMD: error: gqteaMD runs only on Linux (Oracle Linux, other Linux distributions, or Linux under WSL2); ...
```

All software except Gaussian comes from the conda-forge channel and is listed in
two files of the project:

- `environment.lock.txt`: the exact linux-64 packages the tests ran with. Use it
  to install gqteaMD.
- `environment.yml`: the same packages with loose versions, for development
  (it creates the environment `gqteamd-dev`).

The environment contains:

```text
python 3.12
numpy
cclib
scipy
ase, xtb-python   (xTB through its Python API)
xtb               (the xTB executable)
pytest
```

Conda itself is needed once; [Miniforge](https://github.com/conda-forge/miniforge)
is recommended, and micromamba works the same way.

Gaussian is licensed software and is not part of the environment. For Gaussian
calculations, a Linux Gaussian (`g16`, `g09` or `g03`) must be installed and set
up in the shell that runs gqteaMD (see [Gaussian Setup](#gaussian-setup)).

## 2. Installation

### Install Conda (Once)

If `conda --version` already works (for example from a cluster module), skip
this step. Otherwise install Miniforge in your home folder:

```bash
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
```

Accept the license, keep the default location (`~/miniforge3`), and let it
initialize your shell. Open a new terminal afterwards.

### Install A Release

Each [release on GitHub](https://github.com/AdemirCamargo57/gqteaMD/releases)
carries two files: the
wheel, `gqteamd-<version>-py3-none-any.whl`, and `environment.lock.txt`, the
exact environment the release was tested with. Download both, then:

```bash
conda create -n gqteamd-0.12.0 --file environment.lock.txt
conda activate gqteamd-0.12.0
pip install --no-deps gqteamd-0.12.0-py3-none-any.whl
gqteaMD --version
```

The wheel does not contain the examples; take them from the `examples` folder of
the repository at the release tag, for example the
[examples of v0.12.0](https://github.com/AdemirCamargo57/gqteaMD/tree/v0.12.0/examples). What changed in
each release is in `CHANGELOG.md`.

### Install gqteaMD

To change the code, or to use the newest version before it is released,
install from a clone of the repository instead:

```bash
git clone https://github.com/AdemirCamargo57/gqteaMD.git
cd gqteaMD
conda create -n gqteamd --file environment.lock.txt
conda activate gqteamd
pip install -e . --no-deps
gqteaMD --version
```

`--no-deps` is deliberate: every dependency comes from conda, and pip installs
only gqteaMD itself. `-e` (editable) means changes to the source files under
`gqteaMD/` take effect the next time you run `gqteaMD`.

Activate the environment in every new terminal (and in every batch job) before
running gqteaMD:

```bash
conda activate gqteamd
```

`gqteaMD --version` prints `gqteaMD <version>`, read from the installed package
metadata in `pyproject.toml`.

### On Windows: Use WSL

gqteaMD does not run in Windows itself. Install WSL2 with a Linux distribution
(for example Oracle Linux 9 from the Microsoft Store), open its terminal and
follow the steps above **inside WSL**. Notes:

- Install Miniforge and the environment in the Linux home folder (`~`), never on
  a Windows drive.
- Windows drives are visible under `/mnt/c`, `/mnt/d`, ...: `C:\data\water.xyz`
  is `/mnt/c/data/water.xyz`. You can read inputs from there, but keep runs on
  the Linux disk, for example `~/gqteaMD-runs/<name>`: file access under
  `/mnt/c` is much slower, and Gaussian and xTB write many files.
- TOML files written by the Windows input builder (gqteaWinToga) can be used
  as they are; copy them with their XYZ file to the run folder.

### Updating After Code Changes

With the editable install, edits to the Python files are picked up
automatically. Reinstall only after changing `pyproject.toml` (the version,
dependencies or the `gqteaMD` entry point):

```bash
conda activate gqteamd
pip install -e . --no-deps
```

When `environment.lock.txt` changes (a new tested environment), recreate the
environment:

```bash
conda env remove -n gqteamd
conda create -n gqteamd --file environment.lock.txt
conda activate gqteamd
pip install -e . --no-deps
```

Run the tests after any change (see [18. Testing](#18-testing)).

### Gaussian Setup

Gaussian must work from the same shell before gqteaMD can use it. With a local
Gaussian 16 installed under `/usr/local/g16`:

```bash
export g16root=/usr/local
source $g16root/g16/bsd/g16.profile
which g16
```

Add those two lines to `~/.bashrc` to make them permanent. On a cluster, the
site usually provides a module instead, for example `module load gaussian`.

Then use the command name in the TOML file:

```toml
command = "g16"
```

or run directly from an XYZ file:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-command g16
```

`--gaussian-home /usr/local/g16` instead looks for `g16`, `g09` or `g03` in that
folder.

### Batch Jobs On A Cluster

A batch job starts a fresh shell, so the job script must set up conda and
Gaussian itself before calling gqteaMD. The lines below go after the
scheduler's own directives (Slurm, PBS, ...):

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate gqteamd
source $g16root/g16/bsd/g16.profile     # or: module load gaussian
export OMP_NUM_THREADS=1                # match nproc / omp_num_threads to the cores you requested
cd ~/gqteaMD-runs/water
gqteaMD run water.toml
```

## 3. Packaging gqteaMD For Students

Students install the same tested environment from `environment.lock.txt` and a
wheel of gqteaMD. They need Linux: on Windows, WSL2 with Miniforge installed
inside it (see [On Windows: Use WSL](#on-windows-use-wsl)).

### Build The Package

In the project folder, with the environment active:

```bash
conda activate gqteamd
pip wheel . --no-deps --no-build-isolation -w dist
```

This creates:

```text
dist/gqteamd-<version>-py3-none-any.whl
```

The wheel contains only gqteaMD; all other packages come from the lock file.

### What To Give Students

For a class distribution, make a zip file containing:

```text
gqteamd-<version>-py3-none-any.whl
environment.lock.txt
examples/water.xyz
examples/methane.xyz
examples/uff_water.toml
examples/uff_methane.toml
examples/xtb_water.toml
README.md
USER_MANUAL.md
```

You can also include additional example XYZ and TOML files for different
molecules or methods.

Gaussian is not included. Students who run Gaussian need their own licensed
Linux Gaussian, set up as in [Gaussian Setup](#gaussian-setup). xTB is
included in the environment.

### Student Installation

In a Linux (or WSL) terminal, in the folder with the unzipped files:

```bash
conda create -n gqteamd --file environment.lock.txt
conda activate gqteamd
pip install --no-deps gqteamd-<version>-py3-none-any.whl
gqteaMD --version
```

Then run an example:

```bash
cd examples
gqteaMD run uff_water.toml
```

### Student Quick Run Without TOML

Students can also run directly from an XYZ file, for example with xTB:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider xtb
```

or with Gaussian:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-command g16
```

This runs a 10 fs simulation using a 0.5 fs timestep.

## 4. Running The Example

The project includes a small harmonic-force example:

```bash
gqteaMD run examples/harmonic.toml
```

This creates:

```text
examples/harmonic_md.log
examples/harmonic_traj.xyz
```

The log contains energies and temperature. The trajectory is an XYZ file with one frame per saved MD step.

## 5. Easy Gaussian Run From A Folder With An XYZ File

You can now run directly from an XYZ file without writing a TOML file first.

Suppose you are working in:

```text
~/gqteaMD-runs/water
```

and this folder contains:

```text
water.xyz
```

If Gaussian 16 is installed in:

```text
/usr/local/g16
```

run:

```bash
cd ~/gqteaMD-runs/water
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home /usr/local/g16
```

This means:

- `water.xyz`: starting geometry.
- `--time-fs 10`: total MD simulation time is 10 femtoseconds.
- `--dt-fs 0.5`: each MD step is 0.5 femtoseconds.
- `--gaussian-home /usr/local/g16`: the folder where gqteaMD looks for `g16`,
  `g09` or `g03`. When `g16` is already on `PATH` (see
  [Gaussian Setup](#gaussian-setup)), `--gaussian-command g16` does the same.

Because:

```text
10 fs / 0.5 fs = 20 steps
```

gqteaMD runs 20 integration steps. If you prefer to give the maximum number of
steps directly, use `--steps`:

```bash
gqteaMD run water.xyz --steps 20 --dt-fs 0.5 --gaussian-home C:\G09
```

Default output files are written in the same folder as `water.xyz`:

```text
TRAJEC.xyz
water_gqteaMD.log
GEOMETRY
gaussian_steps/
```

The default Gaussian route is:

```text
# B3LYP/6-31G(d) SCF=Tight
```

gqteaMD automatically adds `Force` and `NoSymm` if they are missing. To choose a
different Gaussian route, pass `--route`:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home /usr/local/g16 --route "# HF/3-21G SCF=Tight"
```

By default, direct XYZ runs use a cubic 20 angstrom cell. To change it:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home /usr/local/g16 --cell 30 30 30
```

For a quick test without Gaussian, use the harmonic provider:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider harmonic
```

To start a direct XYZ run with thermal velocities instead of starting from
rest, add `--temperature` in kelvin. Use `--seed` for reproducible velocities:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff --temperature 300 --seed 12345
```

gqteaMD draws Maxwell-Boltzmann velocities at the requested temperature, removes
the net center-of-mass drift, and rescales so the reported initial temperature
matches the requested value.

For a small UFF run without Gaussian or a TOML file, use:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff
```

## 6. Input XYZ File

The initial geometry is read from an XYZ file.

Example:

```xyz
3
water
O 0.00000000 0.00000000 0.00000000
H 0.95720000 0.00000000 0.00000000
H -0.23998720 0.92662721 0.00000000
```

Format:

```text
number_of_atoms
comment line
ElementSymbol x y z
ElementSymbol x y z
...
```

Coordinates are interpreted as angstrom.

The XYZ file does not define the simulation cell. For direct XYZ runs, use
`--box-size` or `--cell`. For TOML runs, the cell is defined in the TOML
configuration file.

## 7. Configuration File

gqteaMD simulations are controlled by a TOML file.

Minimal example:

```toml
[input]
xyz = "water.xyz"

[cell]
a = 20.0
b = 20.0
c = 20.0

[dynamics]
timestep_fs = 0.25
steps = 10

[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 0.1

[output]
trajectory = "harmonic_traj.xyz"
log = "harmonic_md.log"
log_interval = 1

[restart]
path = "RESTART"
interval = 5
resume_from_RESTART = false
resume_from_GEOMETRY = false
```

Run it with:

```bash
gqteaMD run path/to/config.toml
```

Paths inside the configuration file are interpreted relative to the location of the configuration file.

### Ensembles: The Same Input With Different Seeds

One trajectory is one sample. To see how much a result depends on the starting
velocities, run the same input several times with different seeds:

```bash
gqteaMD ensemble input.toml --runs 8 --parallel 4
```

- gqteaMD makes the folder `input_ensemble` next to the input, with one folder
  per run (`run_001`, `run_002`, ...). Each holds a complete `input.toml`: your
  input with its own `[dynamics] seed` and the input geometry named relative to
  the run folder, so `gqteaMD run run_003/input.toml` repeats that run on its own.
- Run *i* uses seed `seed + i - 1`, starting from the input's `seed` (or 1);
  `--seed-start S` starts from `S` instead.
- `--parallel P` runs `P` runs at a time (default 1), each as its own
  `gqteaMD run` process writing its screen output to `run.out` in its folder.
  Keep `P` times the threads of one run (`omp_num_threads` for xTB, `nproc` for
  Gaussian) within the cores you have.
- At the end, `ensemble_summary.txt` lists every run (seed, status, steps, mean
  temperature, total-energy range and drift) and the mean temperature over the
  runs with its standard deviation. The energy range and drift check each run:
  of the total energy without a thermostat, of `conserved_eV` (K + V + the
  thermostat's energy) with one.
- A failed run is named in the summary, with the last line of its `run.out`, and
  the command then exits with an error; the other runs still finish.
- The input must set `[dynamics] temperature_K`: the seed draws the initial
  velocities, so without a temperature (or with explicit velocities) every run
  would be the same trajectory, and gqteaMD refuses. An input that resumes from a
  restart is refused too; an ensemble starts every run fresh.
- An existing ensemble folder is never reused: remove it, or choose another with
  `--directory`.

## 8. Configuration Sections

### `[input]`

```toml
[input]
xyz = "initial.xyz"
```

Required fields:

- `xyz`: path to the starting XYZ geometry.

### `[cell]`

```toml
[cell]
a = 20.0
b = 20.0
c = 20.0
```

Required fields:

- `a`: box length along x in angstrom.
- `b`: box length along y in angstrom.
- `c`: box length along z in angstrom.

The current version assumes:

```text
alpha = beta = gamma = 90 degrees
```

That means the simulation cell is orthorhombic.

### `[dynamics]`

```toml
[dynamics]
timestep_fs = 0.5
steps = 100
temperature_K = 300.0
seed = 12345
remove_com_motion = true
thermostat = "bussi"
thermostat_tau_fs = 100.0
```

Required fields:

- `timestep_fs`: MD timestep in femtoseconds.
- `steps`: number of MD integration steps.

Optional fields:

- `temperature_K`: when set, gqteaMD draws initial atomic velocities from a
  Maxwell-Boltzmann distribution at this temperature. The velocities are
  rescaled so the reported initial temperature matches `temperature_K` exactly.
  This field is ignored when an explicit `velocities` block is present or when
  the run resumes from a restart file, because those already provide velocities.
  `temperature_K` is also the target temperature when a thermostat is enabled.
- `seed`: optional integer random seed for reproducible velocity generation and
  thermostat noise. Using the same seed and geometry reproduces the same run.
- `remove_com_motion`: when `true` (the default), the net center-of-mass drift
  is removed from the generated velocities so the system has zero total
  momentum.
- `thermostat`: optional temperature-control method. `"none"` (the default)
  runs constant-energy NVE dynamics. `"bussi"` enables the
  Bussi-Donadio-Parrinello stochastic velocity-rescaling (CSVR) thermostat,
  `"nose-hoover"` a Nose-Hoover chain, and `"langevin"` Langevin dynamics, all
  for canonical NVT sampling. A thermostat requires `temperature_K`.
- `thermostat_tau_fs`: thermostat coupling time in femtoseconds. Larger values
  couple to the heat bath more weakly. The default is `100.0`.
- `thermostat_chain_length`: number of thermostats in the Nose-Hoover chain.
  The default is `3`.
- `barostat`, `pressure_bar`, `barostat_tau_fs`,
  `barostat_compressibility_per_bar`, `barostat_interval`: pressure control
  (NPT), described in
  [Barostat (NPT Pressure Control)](#barostat-npt-pressure-control).

gqteaMD integrates with velocity Verlet. Without a thermostat the dynamics are
NVE (constant energy), and the center-of-mass motion removed at initialization
stays removed throughout the run. With a thermostat the dynamics sample the
canonical (NVT) ensemble at `temperature_K`. With a barostat the dynamics
sample the isothermal-isobaric (NPT) ensemble; see
[Barostat (NPT Pressure Control)](#barostat-npt-pressure-control).

See [Thermostat (NVT Temperature Control)](#thermostat-nvt-temperature-control)
for details.

### `[force_provider]`

This section selects how forces are computed.

Five force providers are currently available:

```text
classical
harmonic
uff
xtb
gaussian
```

### `[output]`

```toml
[output]
trajectory = "TRAJEC.xyz"
log = "initial_gqteaMD.log"
log_interval = 1
```

Fields:

- `trajectory`: output XYZ trajectory path. Default: `"TRAJEC.xyz"`.
- `log`: whitespace-separated MD log path. By default, gqteaMD uses
  `<xyzname>_gqteaMD.log`, where `<xyzname>` is the stem of the input XYZ file.
- `log_interval`: write output every N steps.
- `wrap_trajectory`: when `true`, trajectory frames store positions wrapped into
  the simulation cell so every atom stays inside the box. When `false` (the
  default), positions are written as continuous unwrapped coordinates, which is
  better for diffusion analysis but lets molecules drift outside the drawn cell.
  Wrapping is per-atom, so a molecule straddling a cell face is split across
  opposite sides.
- `velocity_trajectory`: optional path of a velocity trajectory, one frame
  every `log_interval` steps (symbol, vx, vy, vz in angstrom/fs). Omit it (or
  leave it blank) to write no such file.
- `force_trajectory`: optional path of a force trajectory, one frame every
  `log_interval` steps (symbol, Fx, Fy, Fz in eV/angstrom). Omit it (or leave
  it blank) to write no such file.
- `log_pressure`: when `true`, the log gains three columns before
  `conserved_eV`: `volume_A3` (the box volume), `pressure_bar` (the
  instantaneous molecular pressure) and `density_g_cm3`. It needs a force
  provider that computes the virial, `classical` or `uff`; xTB and Gaussian
  see isolated molecules and have no pressure. Default `false`.

Trajectory, log, velocity and force files are appended if they already exist.

The MD log automatically includes `CPU_s` in the seventh column. This is
the elapsed time, in seconds, spent calculating the force and integration work
for the logged step. There is no separate configuration option for this field;
enable logging with `log`, and control how often timing rows are written with
`log_interval`.

Each trajectory atom line contains seven columns: symbol, x, y, z, vx, vy, vz.
gqteaMD also rewrites `GEOMETRY` at every calculation step. Each `GEOMETRY`
atom line contains ten columns: symbol, x, y, z, vx, vy, vz, Fx, Fy, Fz.

### `[restart]`

This optional section controls restart file writing and resume behavior.

```toml
[restart]
path = "RESTART"
interval = 10
resume_from_RESTART = false
resume_from_GEOMETRY = false
```

Fields:

- `path`: restart file path. The recommended name is `"RESTART"`.
- `interval`: save a copy of the restart file every N MD steps.
- `resume_from_RESTART`: when `true`, start from the restart file instead of
  from the `[input]` XYZ file.
- `resume_from_GEOMETRY`: when `true`, read positions, velocities, and forces
  from `GEOMETRY`, and read potential and total energy from `RESTART`.

The restart file stores:

- atom symbols and masses
- cell lengths and periodic flags
- positions
- velocities
- forces
- image flags
- potential energy
- total energy
- step number
- simulation time
- with a thermostat, its state: the Nose-Hoover chain's positions and momenta,
  or the heat the Bussi or Langevin thermostat exchanged and its random-number
  stream

When a run is resumed, `steps` in `[dynamics]` means the number of additional
steps to run after loading the restart state.

### Thermostat (NVT Temperature Control)

By default gqteaMD runs constant-energy NVE dynamics: the total energy is
conserved and the temperature is free to drift. To hold the temperature near a
target value and sample the canonical (NVT) ensemble, enable a thermostat in the
`[dynamics]` section.

Three thermostats are available; all three sample the canonical ensemble:

- **Bussi** (`thermostat = "bussi"`): the stochastic velocity-rescaling
  thermostat (CSVR) of Bussi, Donadio, and Parrinello, J. Chem. Phys. 126,
  014101 (2007). Each step it rescales all velocities by one random factor, so
  the kinetic energy relaxes toward the target with the correct canonical
  fluctuations. It equilibrates robustly, also small or stiff systems.
- **Nose-Hoover chain** (`thermostat = "nose-hoover"`): Martyna, Klein, and
  Tuckerman, J. Chem. Phys. 97, 2635 (1992). The velocities are coupled to a
  chain of thermostat variables, integrated with the time-reversible scheme of
  Martyna, Tuckerman, Tobias, and Klein (1996). It is deterministic (no random
  numbers): the same input always gives the same trajectory, and its smooth
  coupling is often preferred for time-correlation functions such as
  vibrational spectra.
- **Langevin** (`thermostat = "langevin"`): friction and a random force on
  every atom. After each step every velocity is damped by `exp(-dt/tau)` and
  given new Gaussian noise of the right size (the exact solution over one step,
  the scheme of Bussi and Parrinello, Phys. Rev. E 75, 056707, 2007). Unlike the
  other two, which scale all velocities by one factor, it thermalizes each atom
  on its own, so it is the most robust choice for equilibrating, also when the
  energy does not flow well between the modes of a molecule. The friction
  disturbs the dynamics, though: it damps velocity correlations, so diffusion
  coefficients and vibrational spectra need a weak coupling (large tau) or the
  Nose-Hoover chain.

```toml
[dynamics]
timestep_fs = 0.5
steps = 1000
temperature_K = 300.0
thermostat = "nose-hoover"     # or "bussi" or "langevin"
thermostat_tau_fs = 100.0
thermostat_chain_length = 3    # Nose-Hoover only
seed = 12345
```

Fields:

- `thermostat`: `"none"` (default, NVE), `"bussi"`, `"nose-hoover"` or
  `"langevin"` (NVT). A thermostat requires `temperature_K`, which is used as
  the target temperature.
- `thermostat_tau_fs`: the coupling time in femtoseconds. Smaller values couple
  more strongly to the heat bath and equilibrate faster but perturb the
  dynamics more; larger values are gentler. A common choice is many times the
  timestep, for example `50`-`200` fs. The default is `100.0`. For the
  Nose-Hoover chain it sets the thermostat masses, Q1 = N_f kT tau^2 and
  Q_i = kT tau^2 for the others. For Langevin it is the friction time, 1/gamma:
  the default 100 fs is a friction of 10 ps^-1.
- `thermostat_chain_length`: number of thermostats in the Nose-Hoover chain
  (default 3). A chain of one is the original Nose-Hoover thermostat, which can
  fail to sample small or stiff systems; chains fix that.
- `seed`: shared with velocity initialization. Setting it makes both the initial
  velocities and the Bussi or Langevin thermostat noise reproducible.

Notes:

- Because the thermostat exchanges energy with a heat bath, the `total_eV`
  column in the log is not conserved under NVT. Instead, the log gains a last
  column, `conserved_eV`: K + V plus the thermostat's own energy (the heat the
  Bussi or Langevin thermostat exchanged so far, or the energy of the
  Nose-Hoover chain).
  It should stay constant up to the integration error, so it checks an NVT run
  the way `total_eV` checks an NVE run.
- Measured (UFF ethanol, 300 K, 10 ps at 0.5 fs, tau 100 fs): the Nose-Hoover
  chain gave a mean temperature of 297 K with kinetic-energy fluctuations equal
  to the canonical ones, and `conserved_eV` stayed within 7 meV; four Bussi runs
  averaged 300 K (291 to 309 K) with the same conserved-energy behavior. The
  Langevin thermostat gave 295 K, kinetic-energy fluctuations within 5% of the
  canonical ones, and `conserved_eV` within 8 meV while `total_eV` moved by
  680 meV.
- A global thermostat (Bussi, Nose-Hoover chain) controls only the total
  kinetic energy. For flexible molecules started from a lattice or a built
  configuration, energy flows slowly between whole-molecule motion and internal
  vibrations, so the parts can sit at different temperatures for tens of
  picoseconds while the total reads on target, which biases equilibrium
  properties such as the NPT density. Measured with a Bussi thermostat:
  ethane (OPLS-AA, 184 K target, overall T 183 K) had translation, rotation and vibration at
  241, 237 and 155 K, and TIP3P water (300 K target) at 342, 332 and 93 K. Use
  the Langevin thermostat to equilibrate such systems and for equilibrium
  properties: it acts on every atom separately and restores equal sharing. It
  also damps the dynamics (friction 1/tau), so for transport properties
  (diffusion, viscosity) equilibrate with Langevin, then switch to Bussi,
  Nose-Hoover or NVE for the production run. Atoms without internal motion
  (liquid argon) do not have this problem.
- The Bussi and Nose-Hoover thermostats rescale every velocity by the same
  factor, so a system that started with zero center-of-mass momentum keeps it,
  and bond constraints stay satisfied. The Langevin noise is drawn without a
  center-of-mass part and projected onto the bond constraints, so the same
  holds for it.
- The reported temperature uses `3N - 3` degrees of freedom (minus one per bond
  constraint, see below), the same convention used to define the thermostat target.
- `RESTART` stores the thermostat's state, so a run resumed from it with the
  same thermostat continues the interrupted run exactly: the same trajectory and
  the same `conserved_eV` as a run that was never stopped (the saved Bussi or
  Langevin random-number stream replaces `seed`). The thermostat starts fresh instead,
  with a note on the terminal, when the resumed run uses another thermostat or
  another chain length, when `RESTART` was written without a thermostat or by
  gqteaMD before 0.12, or when `resume_from_GEOMETRY` resumes from a later step
  than the one `RESTART` was written at (write `RESTART` every step, `interval
  = 1`, to avoid that). Then `conserved_eV` starts again from the resumed state.

Direct XYZ runs enable the same thermostats with command-line flags:

```bash
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat bussi --thermostat-tau-fs 100
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat nose-hoover --thermostat-chain-length 3
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat langevin --thermostat-tau-fs 100
```

### Barostat (NPT Pressure Control)

With `barostat = "c-rescale"` the box follows a target pressure and the run
samples the isothermal-isobaric (NPT) ensemble together with the thermostat.
It is isotropic stochastic cell rescaling (Bernetti and Bussi, J. Chem. Phys.
153, 114107, 2020): every `barostat_interval` steps the box and the center of
mass of every molecule are scaled so the pressure approaches `pressure_bar`.
Molecules keep their shape, so bond constraints stay satisfied.

```toml
[dynamics]
timestep_fs = 5.0
steps = 20000
temperature_K = 87.0
seed = 1
thermostat = "bussi"
thermostat_tau_fs = 500.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 2.0e-4
barostat_interval = 10
```

Keys:

- `barostat`: `"none"` (the default) or `"c-rescale"`.
- `pressure_bar`: target pressure in bar. The default is `1.0`.
- `barostat_tau_fs`: coupling time in femtoseconds. The default is `2000.0`.
- `barostat_compressibility_per_bar`: isothermal compressibility in 1/bar. The
  default is `4.5e-5` (water). Only its ratio to the coupling time matters, so
  for another liquid it only changes how fast the box responds.
- `barostat_interval`: apply the barostat every this many steps. The default is
  `10`.
- `seed`: also seeds the barostat's random numbers.

Requirements:

- A thermostat and `temperature_K`.
- The `classical` or `uff` force provider with `cutoff_angstrom`. The box must
  stay at least twice the cutoff; the run stops with a message naming the
  barostat if it shrinks below that.
- `tail_correction = true` is recommended, since the pressure of a liquid
  depends on the cut-off tail.
- Start from a box near the expected density, or run a short NVT first.
- NPT is TOML-only: direct XYZ runs have no command-line flags for it.

Outputs:

- The log always has `volume_A3`, `pressure_bar` and `density_g_cm3`.
  `conserved_eV` is `total_eV` plus the thermostat's term, plus `P_0 V` and the
  barostat's heat, so it stays constant up to the integration error.
- Trajectory frames carry `Lattice="a 0 0 0 b 0 0 0 c"` with the current box.
- `GEOMETRY` carries `cell=a,b,c`.
- `RESTART` carries the box and the barostat state, so a resumed run continues
  exactly.

Notes:

- The barostat assumes the total momentum stays at zero (the default:
  velocities start without center-of-mass motion and the thermostats keep it
  so). With `remove_com_motion = false` the pressure contains the center-of-mass
  motion and the volume is biased by about 1/N.
- The ideal-gas test reproduces the exact NPT volume distribution,
  `<V> = (N + 1) kT / P_0`.
- Unwrapped coordinates stay continuous when the box changes, but an atom's
  unwrapped position includes its image count times the current box length, so
  for diffusion from NPT runs use the displacements step by step (von Bulow,
  Bullerjahn and Hummer, J. Chem. Phys. 153, 021101, 2020); the effect is tiny
  for the box fluctuations of a liquid.

Examples (in `examples/`):

- `classical_argon_npt.toml`: liquid argon, 256 atoms, 87 K, 1 bar, 100 ps.
  `tools/make_argon_box.py` makes the start: it melts an fcc lattice at 300 K
  (a perfect fcc start stays solid at 87 K). Measured over the second half of
  the run (mean +/- standard deviation of the logged values), the density is
  1.405 +/- 0.017 g/cm^3, against 1.395 g/cm^3 for liquid argon and close to the
  Lennard-Jones model's own liquid density at this state (about 1.41 g/cm^3);
  the mean pressure is -12 +/- 115 bar and the mean temperature 86.9 +/- 4.0 K.
- `uff_water_box_npt.toml`: 216 water molecules with H-bond constraints.
  `tools/make_water_box.py` places clash-free random orientations. The box
  starts at 0.70 g/cm^3 and a Langevin thermostat holds 300 K. UFF is not
  parameterized for liquid water. Over the second half of a 5000-step run
  (mean +/- standard deviation of the logged values) the density is
  0.673 +/- 0.005 g/cm^3 and still falling from the start, so it is not yet at
  equilibrium; the pressure is -12 +/- 358 bar and the temperature 298.3 K.
  The density is UFF's, not water's.

### `[constraints]` (Bond Constraints)

The fastest motions in a molecule are the stretches of bonds to hydrogen (about
9-11 fs per period), and they set the time step: 0.5 fs without constraints.
Keeping those bonds at a fixed length removes them, so a time step of about 1 fs
conserves the energy as well as 0.5 fs did without constraints. For xTB and
Gaussian, where every step is a quantum calculation, that halves the cost of a
run.

```toml
[dynamics]
timestep_fs = 1.0
steps = 1000

[constraints]
h_bonds = true
```

Fields:

- `h_bonds`: when `true`, every bond to hydrogen is constrained. Bonds are found
  in the starting geometry: two atoms are bonded when their distance is at most
  `bond_detection_scale` times the sum of their covalent radii (Cordero et al.,
  for every element). Default: `false`.
- `bond_detection_scale`: the factor above. Default: `1.2`.
- `bonds`: optional list of further constrained pairs, by atom index (starting
  at 0), each with an optional length; it also overrides the length of an
  `h_bonds` pair:

  ```toml
  [constraints]
  h_bonds = true
  bonds = [ { atoms = [0, 1] }, { atoms = [1, 2], length_angstrom = 1.43 } ]
  ```

How it works and what to know:

- **The lengths** are the bond lengths of the input XYZ geometry, so start from an
  optimized structure, optimized with the same method you run the dynamics with.
  An explicit `length_angstrom` overrides that; the starting positions are then
  moved onto the constraint before the first step. A resumed run takes the lengths
  from the same input file again.
- **The algorithm** is RATTLE, the constrained form of velocity Verlet: after each
  position update SHAKE iterations restore every bond length (to a relative
  1e-8), and after each velocity update the velocity along every constrained bond
  is removed. The constraint forces conserve momentum and do no work, so in NVE
  `total_eV` is conserved as without constraints.
- **The temperature** counts `3N - 3 - N_constraints` degrees of freedom: each
  constraint removes one. The initial velocities (`temperature_K`), the reported
  temperature and both thermostats use this count.
- **Measured** (ethanol, GFN2-xTB, 500 fs of NVE started at 600 K): the total
  energy stayed within 3.0 meV at 0.5 fs without constraints, 11.4 meV at 1 fs
  without constraints, and 4.1 meV at 1 fs with its six X-H bonds constrained.
- The constrained bonds no longer vibrate, so their stretching frequencies are
  missing from vibrational spectra computed from the trajectory. Constrain only
  what you do not need to see.

For direct XYZ runs, `--constrain-h-bonds` does the same as `h_bonds = true`:

```bash
gqteaMD run ethanol.xyz --dt-fs 1.0 --time-fs 1000 --force-provider xtb --temperature 300 --constrain-h-bonds
```

## 9. Harmonic Force Provider

The harmonic force provider is mainly for testing the program without Gaussian.

Example:

```toml
[force_provider]
type = "harmonic"
k_ev_per_angstrom2 = 0.1
```

It applies an independent harmonic potential to each atom:

```text
E = 1/2 k r^2
F = -k r
```

The force constant `k_ev_per_angstrom2` is in eV/angstrom^2.

## 10. Classical Force Provider

The classical force provider is a fixed-charge molecular-mechanics force field
in gqteaMD. It supports:

- harmonic bond stretching and harmonic angle bending
- Lennard-Jones nonbonded interactions, with Lorentz-Berthelot or geometric mixing
- fixed-charge Coulomb electrostatics, plain or damped shifted-force (DSF)
- 1-2 and 1-3 exclusions, and scaled 1-4 interactions
- periodic and OPLS-style dihedral torsions, and AMBER-style improper dihedrals
- parameters given by atom type, with bonds read from the table or detected
  from the geometry
- minimum-image distances in the orthorhombic simulation cell

Dihedrals and impropers are only used when the table has `dihedral_types` or
`improper_types` (see below). Standard
force-field files (AMBER, GROMACS, CHARMM) are not read: you copy the
parameters into the TOML file, as shown below. Rigid water (SETTLE) is not
available; for water use `[constraints] h_bonds = true` and a flexible H-O-H
angle.

### Simple form (bonds and Lennard-Jones)

A table that uses none of the keys `angle_types`, `charges`, `type_charges`,
`nonbonded_exclusions`, `lj_14_scale` and `electrostatic_14_scale` is in legacy
mode and works exactly as in earlier versions (see "Which mode am I in?"
below):

```toml
[force_provider]
type = "classical"
cutoff_angstrom = 10.0
exclude_bonded = true
use_neighbor_list = true       # default
neighbor_skin_angstrom = 2.0   # default
bonds = [
  { atoms = [0, 1], k_ev_per_angstrom2 = 45.0, r0_angstrom = 0.9572 },
  { atoms = [0, 2], k_ev_per_angstrom2 = 45.0, r0_angstrom = 0.9572 },
]

[force_provider.lennard_jones.O]
epsilon_ev = 0.0067
sigma_angstrom = 3.1507

[force_provider.lennard_jones.H]
epsilon_ev = 0.0
sigma_angstrom = 1.0
```

Fields:

- `type`: must be `"classical"`.
- `atom_types`: optional list of atom types. If omitted, gqteaMD uses the XYZ
  element symbols as atom types.
- `bonds`: harmonic bonds. Atom indices are zero-based, so the first atom is
  atom `0`.
- `k_ev_per_angstrom2`: bond force constant in eV/angstrom^2.
- `r0_angstrom`: equilibrium bond distance in angstrom.
- `lennard_jones`: Lennard-Jones parameters by atom type.
- `epsilon_ev`: Lennard-Jones well depth in eV.
- `sigma_angstrom`: Lennard-Jones sigma in angstrom.
- `cutoff_angstrom`: optional nonbonded cutoff in angstrom. It may be at most
  half the shortest periodic cell length (the minimum-image limit); a longer
  cutoff stops the run with an error, because interactions with further
  periodic images would be missed silently.
- `exclude_bonded`: when `true` (the default), directly bonded atom pairs are
  skipped in the Lennard-Jones calculation. Legacy mode only.
- `use_neighbor_list`: when `true` (the default) and a cutoff is set, gqteaMD keeps a
  Verlet list of the pairs within `cutoff_angstrom + neighbor_skin_angstrom` and rebuilds
  it only when an atom has moved more than half the skin. Without a cutoff every pair is
  computed. The nonbonded forces are vectorized either way: a 256-atom liquid-argon box
  takes about 1.3 ms per force call (was 440 ms).
- `neighbor_skin_angstrom`: the extra distance of the list (default `2.0`). A larger skin
  means fewer rebuilds but more pairs per step.
- `tail_correction`: when `true` (needs `cutoff_angstrom`), adds the standard
  Lennard-Jones tail corrections for the energy and the pressure beyond the
  cutoff, assuming a homogeneous fluid there. Recommended for liquids and for
  NPT; default `false`.

Run the included classical example with:

```bash
gqteaMD run examples/classical_water.toml
```

### Force-field tables (by atom type)

For a real force field, give the parameters once per atom type (or type
pair) instead of once per atom. Example, flexible TIP3P water with the AMBER
parameters:

```toml
[force_provider]
type = "classical"
energy_unit = "kcal/mol"
atom_types = { repeat = ["OW", "HW", "HW"] }   # O, H, H, O, H, H, ...
detect_bonds = true
cutoff_angstrom = 8.5
coulomb = "dsf"
type_charges = { OW = -0.834, HW = 0.417 }

[force_provider.lennard_jones.OW]
epsilon = 0.1521
sigma_angstrom = 3.1507

[force_provider.bond_types."OW-HW"]
k = 1106.0      # 2 x 553.0
r0 = 0.9572

[force_provider.angle_types."HW-OW-HW"]
k = 200.0       # 2 x 100.0
theta0 = 104.52
```

**Energy terms.** All harmonic terms use the convention `1/2 k`:

```text
E_bond  = 1/2 k (r - r0)^2             k in energy/angstrom^2, r0 in angstrom
E_angle = 1/2 k (theta - theta0)^2     k in energy/rad^2, theta0 in degrees in the file
E_dih   = sum_n k_n [1 + cos(n phi - delta_n)]     periodic, n = 1..6, delta in degrees in the file
E_opls  = 1/2 [V1 (1 + cos phi) + V2 (1 - cos 2 phi) + V3 (1 + cos 3 phi) + V4 (1 - cos 4 phi)]
E_imp   = sum_n k_n [1 + cos(n phi - delta_n)]     the same form, on the improper dihedral
E_LJ    = 4 eps [(sigma/r)^12 - (sigma/r)^6]
E_coul  = q_i q_j / (4 pi eps0 r)      plain, or the damped shifted-force form
```

Many force fields write `K (x - x0)^2` without the 1/2 (AMBER, OPLS). For
those, **enter `k = 2 K`**, as the TIP3P example does. With `coulomb = "dsf"`
the Coulomb energy and force go smoothly to zero at the cutoff (damped shifted
force, damping `dsf_alpha_per_angstrom`), so no Coulomb jump appears when a
pair crosses the cutoff. By default the Lennard-Jones term is a
plain cutoff, not shifted: its energy jumps by a small amount each time a pair
crosses the cutoff, so a periodic NVE run shows a small random drift of the
total energy from those jumps (about 0.03 eV/ps in the 64-water periodic
NVE test of the suite, 6 angstrom cutoff). For NVE energy conservation set
`lj_cutoff_mode = "shift"` (below); for production runs use a thermostat, as
in the examples below.

**Converting parameters from other force fields:**

| Source | Quantity | In gqteaMD |
|---|---|---|
| AMBER, OPLS (`K (x - x0)^2`) | bond or angle `K` | `k = 2 K` |
| AMBER | LJ `Rmin/2` (angstrom) | `sigma_angstrom = 2 (Rmin/2) / 2^(1/6)` |
| AMBER | LJ `epsilon` (kcal/mol) | `epsilon`, with `energy_unit = "kcal/mol"` |
| GROMACS | bond `k` (kJ/mol/nm^2, already `1/2 k`) | divide by 100 for kJ/mol/angstrom^2, with `energy_unit = "kJ/mol"` |
| GROMACS | angle `k` (kJ/mol/rad^2, already `1/2 k`) | as is, with `energy_unit = "kJ/mol"` |
| GROMACS | `sigma` and `r0` (nm) | multiply by 10 to get angstrom |
| GROMACS | `epsilon` (kJ/mol) | `epsilon`, with `energy_unit = "kJ/mol"` |

**Keys.** All keys are in `[force_provider]`. Lengths are in angstrom and
angles in degrees.

| Key | Default | Meaning |
|---|---|---|
| `energy_unit` | `"eV"` | Unit of the energies in the table: `"eV"`, `"kcal/mol"` or `"kJ/mol"`. It applies to `k` and `epsilon`; the old keys `k_ev_per_angstrom2` and `epsilon_ev` are always eV, and giving both the old and the new key for one parameter is an error. |
| `atom_types` | element symbols | A list with one type per atom, or `{ repeat = [...] }`, a pattern repeated over the atoms (its length must divide the atom count). |
| `detect_bonds` | `false` | Find the bonds from the starting geometry: a pair is bonded when 0.1 < d <= `bond_detection_scale` x (the sum of the two covalent radii), where d is the minimum-image distance in the starting geometry and the radii are the built-in table that UFF uses. That table has only H, C, N, O, F, P, S, Cl, Br and I: any other element stops the run with an error, and ions and other elements need an explicit `bonds` list. An ion within 1.2 x the sum of the radii of an atom would be bonded, so do not use `detect_bonds` for ionic solutions. Cannot be combined with a `bonds` list. |
| `bond_detection_scale` | `1.2` | The factor for `detect_bonds`. |
| `bond_types."A-B"` | none | Bond parameters `k` and `r0` for a type pair, in either order (giving both `A-B` and `B-A` is an error). Used for every bond that has no parameters of its own, detected bonds included. A bond whose pair has no entry is an error. |
| `bonds` | none | List of `{ atoms = [i, j] }`. With `k` and `r0` the entry carries its own parameters; without them they come from `bond_types`. |
| `angle_types."A-B-C"` | none | Angle parameters `k` and `theta0` for a type triple, B the center, in either end order. One angle term is created for every two bonds that share an atom; an angle without an entry is an error. |
| `lennard_jones.<type>` | none | `epsilon` (in `energy_unit`) or `epsilon_ev` (eV), and `sigma_angstrom`. |
| `combining_rule` | `"lorentz-berthelot"` | How unlike types mix: `"lorentz-berthelot"` (arithmetic sigma, geometric epsilon) or `"geometric"` (both geometric). |
| `charges` | none | One charge per atom, in units of the elementary charge. |
| `type_charges` | none | One charge per atom type, for example `{ OW = -0.834, HW = 0.417 }`. Give `charges` or `type_charges`, not both. If the total is not zero, gqteaMD prints a note on stderr. |
| `coulomb` | `"plain"` | `"plain"` (bare `q q / r`, cut at `cutoff_angstrom` if one is set) or `"dsf"` (damped shifted force; needs `cutoff_angstrom`). Giving `coulomb` without `charges` or `type_charges` is an error: "Classical coulomb and dsf_alpha_per_angstrom need charges or type_charges". |
| `dsf_alpha_per_angstrom` | `0.2` | Damping of the DSF form, in 1/angstrom. Like `coulomb`, it needs `charges` or `type_charges`. |
| `nonbonded_exclusions` | `"exclude_12_13"` | Pairs left out of the nonbonded terms: `"none"`, `"exclude_12"` (bonded pairs) or `"exclude_12_13"` (also the two ends of every angle). |
| `dihedral_types."A-B-C-D"` | none | Torsion parameters for a type quadruple, in either direction (`A-B-C-D` = `D-C-B-A`; giving both is an error). Give `terms = [{ k, n, phase }, ...]` (periodic, `k` in `energy_unit`, integer `n` from 1 to 6, `phase` in degrees) or `opls = [V1, V2, V3, V4]`, not both. A type may be `X`, which matches any type. Without the table there is no dihedral term. |
| `improper_types."A-B-C-D"` | none | Improper parameters, `terms` only, with the same periodic form. See the improper ordering below. |
| `missing_dihedrals` | `"error"` | What to do with a dihedral of the molecule that no `dihedral_types` key matches: `"error"` stops the run with a message naming the key and the atoms, `"zero"` gives it no energy (its 1-4 pair is still scaled by `lj_14_scale` and `electrostatic_14_scale`, because 1-4 pairs come from the bond graph, as in AMBER and OPLS). Needs `dihedral_types`. |
| `lj_cutoff_mode` | `"plain"` | `"plain"` or `"shift"`; see below. |
| `lj_14_scale` | `0.5` | Factor on the Lennard-Jones energy of 1-4 pairs. The default is the OPLS value; AMBER uses `0.5` too. |
| `electrostatic_14_scale` | `0.5` | Factor on the Coulomb energy of 1-4 pairs. The default is the OPLS value; AMBER uses `0.8333` (1/1.2). |

The cutoff, neighbor-list and tail-correction keys of the simple form work in
the same way here.

**Dihedrals.** gqteaMD generates the torsions from the bond graph: every chain
of three bonds i-j-k-l gets one term, found by the type key
`type_i-type_j-type_k-type_l` in either direction. `terms` are used as given.
`opls = [V1, V2, V3, V4]` (in `energy_unit`) is the OPLS form `E_opls` above;
gqteaMD converts it to periodic terms with `k = V/2` and phase 0 degrees for
n = 1 and 3, 180 degrees for n = 2 and 4. An OPLS entry with all four values
zero still matches, and adds nothing (no missing-dihedral error). An `X` in a
key matches any type. When several keys match, the most specific one (the
fewest `X`) wins; two different keys that tie at the best specificity are an
error naming both. A dihedral that no key matches is an error naming the key
it needed and its atoms, unless `missing_dihedrals = "zero"`. Example, the
OPLS H-C-C-H torsion of ethane:

```toml
[force_provider.dihedral_types."HC-CT-CT-HC"]
opls = [0.0, 0.0, 0.300, 0.0]
```

**Impropers.** An improper keeps a center atom planar with its three
neighbors. gqteaMD tries it on every atom with exactly three bonded neighbors,
in the AMBER order (i, j, k, l): the center is third, the three neighbors are
ordered by type name (ties by atom index), the first two are i and j and the
third is l. Write the key in that order, for example `"X-X-C-O"` for a
carbonyl carbon C with an O and two other neighbors whose types sort before
`O`:

```toml
[force_provider.improper_types."X-X-C-O"]
terms = [{ k = 10.5, n = 2, phase = 180.0 }]
```

An improper is applied only where a key matches (wildcards allowed, the most
specific wins, no reversal); an atom with no matching key simply has none, and
there is no check for missing impropers.

**Lennard-Jones cutoff mode.** With `lj_cutoff_mode = "shift"` the LJ pair
energy is lowered by its value at the cutoff, so it is zero there; the forces
do not change. It needs `cutoff_angstrom` and cannot be combined with
`tail_correction`. It does not switch the force-field mode. Use it when you
want a periodic NVE run to conserve the total energy: the energy jumps of the
plain cutoff are then absent. The shifted energy differs from the plain-cutoff
one by a constant per pair inside the cutoff, so do not compare absolute
energies between the two modes; the default `"plain"` keeps earlier results
unchanged. UFF has the same key.

**Checks on the input.** Non-finite numbers (`nan`, `inf`) in the parameters
are refused. In force-field mode a bond listed twice is an error; legacy files
still accept it.

**1-3 exclusions and 1-4 pairs come from the bond graph.** In force-field mode,
gqteaMD finds them from the bonds (explicit, from the table, or detected)
whether or not you give an `angle_types` table. A force-field run without angle
terms therefore still excludes the 1-3 pairs and scales the 1-4 pairs.

**Which mode am I in?** If the table uses any of `angle_types`, `dihedral_types`, `improper_types`, `charges`,
`type_charges`, `nonbonded_exclusions`, `lj_14_scale` or
`electrostatic_14_scale`, it is in force-field mode: exclusions come from
`nonbonded_exclusions`, and the 1-4 scales default to 0.5. Otherwise it is in
legacy mode, and the energies, forces and pressure are exactly those of earlier
versions: `exclude_bonded` chooses whether bonded pairs are skipped, and there
is no 1-4 scaling. In force-field mode `exclude_bonded` is an error naming
`nonbonded_exclusions`, because it would say the same thing twice. Most error
messages name the classical provider.

The other keys (`detect_bonds`, `bond_types`, `energy_unit`, `combining_rule`,
`coulomb`, `lennard_jones`) do not switch the mode on their own. With only
those, `exclude_bonded` (default `true`) excludes the 1-2 pairs only, and there
is no 1-4 scaling. For a molecular model, give `angle_types` or charges, or set
`nonbonded_exclusions` explicitly, to get the 1-3 exclusions and the 1-4
scaling. If a table in this old mode uses `bond_types`, `detect_bonds`,
`energy_unit` or `combining_rule`, gqteaMD prints a note on stderr ("this
classical table has no force-field keys ... so it runs in the old mode") so
the missing 1-3 exclusions and 1-4 scaling do not go unnoticed. Tables with
only the old keys print nothing.

**Example: flexible TIP3P water box in NPT.**
`examples/classical_tip3p_water_box_npt.toml` has 216 waters in an 18.6
angstrom box, 1 fs steps with `[constraints] h_bonds = true`, a Langevin
thermostat at 300 K (`thermostat_tau_fs = 100.0`), the C-rescale barostat at 1 bar, DSF Coulomb, a cutoff of
8.5 angstrom and the tail correction. The input files come from
`tools/make_water_box.py`. A 20 ps run took about 24 minutes. Over its second
half, the logged values (mean +/- standard deviation) were: density
1.011 +/- 0.007 g/cm^3, pressure 12 +/- 714 bar and temperature 299.2 K;
translation, rotation and vibration temperatures were 299.9, 298.1 and
300.3 K. The literature density of flexible TIP3P is about 1.0 g/cm^3 (real
water: 0.997). With a Bussi thermostat the parts of the kinetic energy stayed
out of balance for tens of ps (see the thermostat section). The DSF Coulomb was checked against an Ewald sum on equilibrated frames: the
Coulomb pressures agree within about 50 bar out of about -29,500 bar. The force
field also conserves energy where the cutoff does not interfere: in the test
suite, 8 flexible TIP3P waters with no cutoff and plain Coulomb, 0.25 fs steps
and 2000 steps in NVE keep the total energy within 1.1e-3 eV.

**Example: OPLS-AA ethane box in NPT.**
`examples/classical_ethane_opls_npt.toml` has 125 ethane molecules (types CT
and HC, OPLS-AA, Jorgensen et al., J. Am. Chem. Soc. 118, 11225, 1996) in a
23.2 angstrom box at 184 K (ethane's normal boiling point) and 1 bar. It uses
the H-C-C-H torsion `opls = [0.0, 0.0, 0.300, 0.0]` (kcal/mol), flexible
angles, constrained C-H bonds with 1 fs steps, DSF Coulomb with a 10 angstrom
cutoff, the tail correction, 1-4 scales of 0.5, the C-rescale barostat and the
Langevin thermostat (`thermostat_tau_fs = 100.0`). `tools/make_ethane_box.py`
makes the start (0.50 g/cm^3). A 30000-step run took about 70 minutes on one
core. Over its last 15 ps (mean +/- standard deviation of the logged values)
the density is 0.540 +/- 0.008 g/cm^3 (experiment: about 0.54 g/cm^3 at 184 K),
the pressure -54 +/- 246 bar and the temperature 185.1 K; translation,
rotation and vibration temperatures are 186.2, 184.9 and 184.9 K. With a
Bussi thermostat the same system had them at 241, 237 and 155 K (184 K
target; the overall temperature read 183 K) and the density came out low; see the thermostat section. An
independent OPLS-AA calculation confirmed the force field itself.

## 11. UFF Force Provider

The UFF provider is a first implementation of the Universal Force Field for
small teaching systems. It does not need external force-field files. It reads
the XYZ coordinates, detects bonds from covalent radii, assigns simple UFF atom
types, builds a reusable topology, and computes:

- harmonic bond stretching
- harmonic angle bending
- Lennard-Jones nonbonded interactions
- exclusion of directly bonded pairs and angle-neighbor pairs from
  Lennard-Jones interactions

The UFF topology now stores additional derived information for future force
terms:

- bond orders, either inferred from the starting geometry or supplied in TOML
- torsion lists generated from four-atom bonded paths
- inversion lists generated for three-coordinate central atoms
- optional per-atom charges from the TOML file
- precomputed nonbonded exclusion pairs and 1-4 pairs

In the current force evaluation, UFF uses bond-order and electronegativity
corrections for bond equilibrium distances, analytic harmonic angle forces,
cosine torsion terms for supported sp2/sp3 central bonds, harmonic
out-of-plane inversion terms for supported three-coordinate centers,
Lennard-Jones nonbonded interactions, and optional fixed-charge Coulomb
electrostatics. Charges are explicit per-atom values in units of elementary
charge.

The first UFF milestone supports these elements:

```text
H C N O F P S Cl Br I
```

Example:

```toml
[force_provider]
type = "uff"
bond_detection_scale = 1.2
cutoff_angstrom = 10.0
# Optional explicit atom types, one for each atom in the XYZ file.
atom_types = ["O_3", "H_", "H_"]
# Optional per-atom charges (elementary charges); they enable electrostatics.
charges = [-0.834, 0.417, 0.417]
# Fixed-charge Coulomb electrostatics. If omitted, electrostatics turns on
# automatically when charges are provided.
electrostatics = true
# Coulomb method: "plain" (default; the bare 1/r cut at cutoff_angstrom) or
# "dsf" (damped shifted force; needs cutoff_angstrom; for periodic liquids).
coulomb = "plain"
dsf_alpha_per_angstrom = 0.2
# Nonbonded exclusions: "exclude_12_13" (default), "exclude_12", or "none".
nonbonded_exclusions = "exclude_12_13"
# Scale 1-4 nonbonded pairs generated from torsions.
lj_14_scale = 1.0
electrostatic_14_scale = 1.0
# Lennard-Jones cutoff mode: "plain" or energy-shifted "shift".
lj_cutoff_mode = "plain"
# Use a Verlet neighbor list for cutoff nonbonded interactions.
use_neighbor_list = true
neighbor_skin_angstrom = 2.0
# Optional explicit bond orders. If omitted, gqteaMD infers simple orders
# from the starting geometry and UFF atom types.
bond_orders = [
  { atoms = [0, 1], order = 1.0 },
  { atoms = [0, 2], order = 1.0 },
]

# Optional explicit topology. When bonds are provided, they replace automatic
# bond detection. If angles, torsions, or inversions are omitted, they are
# generated from the selected bond graph. If any of those lists are present,
# the provided list is used exactly, including an empty list.
bonds = [
  { atoms = [0, 1], order = 1.0 },
  { atoms = [0, 2], order = 1.0 },
]
angles = [
  { atoms = [1, 0, 2] },
]
torsions = []
inversions = []
```

Fields:

- `type`: must be `"uff"`.
- `bond_detection_scale`: multiplier applied to covalent radii when detecting
  bonds from the initial XYZ geometry. The default is `1.2`.
- `cutoff_angstrom`: optional nonbonded cutoff in angstrom, at most half the
  shortest periodic cell length (a longer one stops the run with an error).
  The neighbor-list skin does not count toward this limit.
- `atom_types`: optional explicit UFF atom type list. If omitted, gqteaMD
  assigns simple atom types automatically.
- `charges`: optional per-atom charge list in elementary charge units. The
  list length must match the number of atoms.
- `electrostatics`: optional boolean. If omitted, electrostatics is enabled
  when `charges` are provided and disabled when they are not. When enabled,
  gqteaMD computes pairwise fixed-charge Coulomb energy and forces using the
  same cutoff and exclusion policy as the Lennard-Jones term.
- `coulomb`: `"plain"` (the default) cuts the bare Coulomb interaction at
  `cutoff_angstrom`, so the energy jumps whenever a pair crosses the cutoff.
  `"dsf"` uses the damped shifted-force potential of Fennell and Gezelter
  (J. Chem. Phys. 124, 234104, 2006): a screened `erfc(alpha r)/r` with energy
  and force both going smoothly to zero at the cutoff. Use it for periodic
  polar liquids such as water boxes; it needs `cutoff_angstrom`. Measured on a
  27-water box (5.0 angstrom cutoff, shifted Lennard-Jones, 0.5 fs, 150 fs NVE):
  the total energy varied by about 176 eV with `"plain"` and about 52 meV with
  `"dsf"`. It has no effect unless electrostatics is on (per-atom `charges`
  given).
- `dsf_alpha_per_angstrom`: the damping parameter alpha of `"dsf"` in 1/angstrom
  (default `0.2`, a common choice with 9-12 angstrom cutoffs). `0` gives the
  undamped shifted-force Coulomb potential.
- `tail_correction`: when `true` (needs `cutoff_angstrom`; not with
  `lj_cutoff_mode = "shift"`), adds the standard Lennard-Jones tail corrections
  for the energy and the pressure beyond the cutoff, assuming a homogeneous
  fluid there. Recommended for liquids and for NPT; default `false`.
- `nonbonded_exclusions`: controls excluded nonbonded pairs. `"exclude_12_13"`
  excludes directly bonded pairs and angle-neighbor pairs, matching the
  original UFF behavior. `"exclude_12"` excludes only directly bonded pairs.
  `"none"` applies nonbonded interactions to every pair.
- `lj_14_scale`: scale factor for Lennard-Jones interactions between 1-4
  pairs generated from torsions. The default is `1.0`.
- `electrostatic_14_scale`: scale factor for Coulomb interactions between 1-4
  pairs generated from torsions. The default is `1.0`.
- `lj_cutoff_mode`: `"plain"` uses a direct LJ cutoff. `"shift"` subtracts the
  LJ energy at the cutoff so the pair energy is zero at `cutoff_angstrom`.
- `use_neighbor_list`: when `true`, gqteaMD uses a cached Verlet neighbor list
  for UFF Lennard-Jones and Coulomb pairs whenever `cutoff_angstrom` is set.
  If no cutoff is set, gqteaMD uses the all-pairs loop.
- `neighbor_skin_angstrom`: extra distance added to the cutoff when building
  the neighbor list. The list is rebuilt after any atom moves more than half
  this skin distance from the last neighbor-list build position.
- `bond_orders`: optional list of bond-order overrides. Each entry uses
  zero-based `atoms = [i, j]` and a positive `order`, for example `1.0`,
  `1.5`, `2.0`, or `3.0`. If omitted, gqteaMD infers simple bond orders from
  the starting geometry.
- `bonds`: optional explicit bond list. Each entry uses zero-based
  `atoms = [i, j]`; it may also include `order`, which is equivalent to adding
  the same pair to `bond_orders`. When `bonds` is present, gqteaMD does not use
  radius-based bond detection.
- `angles`: optional explicit angle list with `atoms = [i, j, k]`, where `j`
  is the central atom. If present, this list replaces generated angles.
- `torsions`: optional explicit torsion list with `atoms = [i, j, k, l]`. If
  present, this list replaces generated torsions.
- `inversions`: optional explicit inversion list with
  `atoms = [center, i, j, k]`. If present, this list replaces generated
  inversions.

The current automatic UFF typing uses the detected bond graph. It is more
structured than the original degree-only version, but it remains a simple
typing scaffold. For chemically sensitive cases, provide explicit
`atom_types`.

Topology control can be partial. For example, you may provide only `bonds` and
let gqteaMD generate angles, torsions, and inversions from those bonds. If you
provide `angles = []`, the angle list is intentionally empty and no angle
terms are generated. Explicit angles, torsions, and inversions must be
consistent with the selected bond graph, or gqteaMD raises an input error.

Current torsion and inversion support is intentionally conservative. Torsions
are generated from four-atom bonded paths and are active for supported sp3-sp3,
sp2-sp2, and selected sp2-sp3 central bonds. Inversions are generated for
three-coordinate centers and are active for supported C, N, and P centers.
All UFF forces are analytic, torsions and inversions included; the tests check
every term against finite differences of its own energy.

Run the included UFF examples with:

```bash
gqteaMD run examples/uff_water.toml
gqteaMD run examples/uff_methane.toml
gqteaMD run examples/uff_water_charged.toml
gqteaMD run examples/uff_ethene_explicit_topology.toml
```

The additional UFF examples demonstrate:

- `examples/uff_water_charged.toml`: explicit atom types, fixed charges,
  Coulomb electrostatics, shifted Lennard-Jones cutoff, and neighbor lists.
- `examples/uff_ethene_explicit_topology.toml`: explicit bonds, bond orders,
  angles, torsions, and inversions.

You can also run UFF directly from an XYZ file:

```bash
gqteaMD run examples/water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff
```

The current electrostatics implementation is a pairwise Coulomb term: the bare
1/r cut at `cutoff_angstrom` (`coulomb = "plain"`) or the damped shifted-force
potential (`coulomb = "dsf"`). It does not include Ewald/PME summation, dielectric screening,
charge-equilibration, or long-range tail corrections.

For cutoff nonbonded calculations, the UFF provider caches candidate pairs in a
Verlet neighbor list. This improves scaling for larger systems because
Lennard-Jones and Coulomb loops no longer need to inspect every atom pair at
every force call. The reported metadata includes `neighbor_pair_count` and
`neighbor_list_rebuilds`, which can help diagnose whether the skin distance is
too small for the chosen timestep.

This UFF implementation still does not include full aromatic or ring typing,
full periodic-table atom typing, or charge equilibration. Those features are
planned later.

Reference implementations and parameter sources used while extending UFF:

- CP2K/deMon UFF table:
  `https://sources.debian.org/src/cp2k/8.1-9/data/DFTB/uff_table/`
- OpenMD UFF source:
  `https://openmd.org/wp-content/docs/code/_u_f_f_8hpp_source.html`
- RDKit UFF utilities:
  `https://www.rdkit.org/docs/cppapi/namespaceForceFields_1_1UFF_1_1Utils.html`

## 12. xTB Force Provider

The xTB force provider computes a GFN-xTB (or GFN-FF) single point at every
force evaluation. Everything it needs is in the conda environment (`xtb`,
`xtb-python` and `ase` from conda-forge), and it can call xTB in two ways:

- **xtb-python (default, no `command`)**: gqteaMD builds an ASE `Atoms` object,
  attaches the xtb-python ASE calculator, and reads the potential energy and
  Cartesian forces. ASE/xTB energies are in eV and forces in eV/angstrom, so no
  unit conversion is needed.
- **xtb executable (`command` set)**: gqteaMD writes an XYZ file per step, runs
  `xtb <file> --grad`, and reads the gradient file it writes. Every step runs
  in its own folder under `workdir` (default `xtb_steps`), with `xtb.stdout`
  and `xtb.stderr` kept for inspection.

Both modes give the same energies and forces (the test suite checks this).

**Known xTB issue (xtb 6.7.1).** The environment has xtb 6.7.1, because the
conda-forge xtb-python package requires a version below 6.8. That xtb returns
wrong GFN2-xTB (and, less so, GFN1-xTB) forces when two atoms lie *exactly*
along a Cartesian axis, for example a bond along x with both atoms at y = z = 0;
GFN-FF is not affected, and xtb 6.8.0 fixes it. In dynamics the atoms leave such
an alignment after the first step, so at most the first step's forces are off,
but a hand-built or symmetry-oriented starting geometry can hit it. To be safe,
start from a geometry without exactly axis-aligned atom pairs (an xTB-optimized
geometry, or one with its coordinates perturbed by about 0.001 angstrom).

Example:

```toml
[force_provider]
type = "xtb"
# Omit `command` to use xtb-python; "xtb" runs the executable of the conda environment.
command = "xtb"
method = "GFN2-xTB"
charge = 0
multiplicity = 1
accuracy = 1.0
electronic_temperature = 300.0
max_iterations = 250
omp_num_threads = 1
solvent = "none"
cache_api = true
```

Fields:

- `type`: must be `"xtb"`.
- `command`: optional xTB executable. `"xtb"` uses the one on `PATH` (the
  conda environment's); a full path selects another build. When present,
  gqteaMD runs the executable instead of xtb-python.
- `workdir`: folder for the per-step executable runs. The default is
  `"xtb_steps"`. Used only with `command`.
- `method`: xTB method name: `"GFN2-xTB"` (default), `"GFN1-xTB"`,
  `"GFN0-xTB"` or `"GFN-FF"`. GFN0-xTB needs the executable (`command`):
  xtb-python 22.1 cannot set it up. gqteaMD points `XTBPATH` at the conda
  environment's xtb parameter files when it is not set, which GFN0-xTB needs.
- `charge`: total molecular charge (`--chrg` for the executable; initial
  charges on the ASE `Atoms` object for xtb-python).
- `multiplicity`: spin multiplicity. gqteaMD maps this to an unpaired-electron
  count of `multiplicity - 1` (`--uhf` for the executable).
- `accuracy`: numerical xTB accuracy setting. The default is `1.0`.
- `electronic_temperature`: electronic temperature in K. The default is
  `300.0`.
- `max_iterations`: maximum self-consistent iterations. The default is `250`.
  Used by xtb-python only.
- `omp_num_threads`: when set, gqteaMD sets `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS` to this positive integer before calling xtb-python or
  launching the xTB executable. This makes the setting effective for xTB builds
  linked against Intel MKL as well as OpenMP-controlled regions.
- `solvent`: GBSA implicit solvent name, for example `"water"` (`--gbsa` for the
  executable). The default is `"none"`.
- `cache_api`: when `true`, ask xtb-python to reuse API objects where possible.
  Used by xtb-python only.
- `use_unwrapped_positions`: when `true`, pass continuous unwrapped
  coordinates reconstructed from gqteaMD image flags. The default is `true`.

Run the included xTB example with:

```bash
gqteaMD run examples/xtb_water.toml
```

You can also run xTB directly from an XYZ file:

```bash
gqteaMD run examples/water.xyz --time-fs 10 --dt-fs 0.5 --force-provider xtb --xtb-method GFN2-xTB
```

The direct XYZ xTB mode also uses `--charge` and `--multiplicity`.

## 13. Important xTB/PBC Note

gqteaMD has periodic boundary handling for the MD coordinates, but xTB always
treats the system as an **isolated molecule (or cluster)**, in both modes. The
MD box is not passed to xTB as a periodic cell.

This means:

- gqteaMD wraps atoms inside the orthorhombic box.
- xTB receives the atomic coordinates for the current molecular structure, with
  no periodic boundary conditions.
- By default, gqteaMD sends unwrapped coordinates to avoid breaking molecules
  across a periodic boundary.
- A condensed-phase (periodic) xTB simulation is not supported: xtb-python
  cannot run periodic GFN2-xTB or GFN-FF.
- You should validate the chosen xTB method for the chemistry and system size
  you want to simulate.

## 14. Gaussian Force Provider

The Gaussian force provider writes a Gaussian input file, runs Gaussian, reads the output, and extracts energy and forces.

Example:

```toml
[force_provider]
type = "gaussian"
command = "g16"
route = "# B3LYP/6-31G(d) Force NoSymm SCF=Tight"
charge = 0
multiplicity = 1
nproc = 4
workdir = "gaussian_steps"
```

Fields:

- `type`: must be `"gaussian"`.
- `command`: Gaussian executable command.
- `route`: Gaussian route section.
- `charge`: molecular charge.
- `multiplicity`: spin multiplicity.
- `nproc`: optional number of shared-memory processes for Gaussian. When set,
  gqteaMD writes `%nprocshared=<nproc>` into each Gaussian input file.
- `workdir`: folder where Gaussian input/output files are written.
- `chk`: optional checkpoint file name. When omitted, each step writes its own
  checkpoint, `step_NNNNNN.chk`, in `workdir`.
- `reuse_guess`: when `true` (the default), every step after the first starts
  its SCF from the previous step's converged orbitals instead of from scratch
  (see below). Set `false` to start every SCF fresh.

The command is usually:

```toml
command = "g16"
```

It must work in the shell that runs gqteaMD (see
[Gaussian Setup](#gaussian-setup)); a full path such as
`"/usr/local/g16/g16"` also works. gqteaMD runs `g16 step_NNNNNN.gjf` in
`workdir`, with a private scratch folder (`GAUSS_SCRDIR`) per step that is
removed afterwards.

**SCF guess reuse.** In MD the geometry changes little between steps, so the
previous step's orbitals are an excellent starting guess. With
`reuse_guess = true`, gqteaMD adds `Guess=Read` to the route from the second
step on, and `%OldChk=<previous step's checkpoint>` when each step has its own
checkpoint. The first step of every run, including a run resumed from a
restart, starts fresh, so a checkpoint left over from an earlier run is never
read. A `Guess` keyword already in your route (for example `Guess=Mix` for a
broken-symmetry state) is left alone and nothing is added. The converged
energies and forces are the same either way (within the SCF convergence
threshold); only the number of SCF cycles changes. For water and benzene with
B3LYP and `SCF=Tight`, it saved 20-30 % of the SCF cycles; the saving in
wall time grows with the share of the step spent in the SCF, so it is largest
for big molecules and basis sets. `%OldChk` needs Gaussian 09 or newer; with
Gaussian 03, set `reuse_guess = false`. For direct XYZ runs, the matching flag
is `--no-reuse-guess`.

gqteaMD automatically ensures that the Gaussian route includes:

```text
Force
NoSymm
```

if those keywords are not already present.

Gaussian forces are read from the:

```text
Forces (Hartrees/Bohr)
```

table and converted internally to:

```text
eV/angstrom
```

Gaussian energies are converted from Hartree to eV.

## 15. Important Gaussian/PBC Note

gqteaMD has periodic boundary handling for the MD coordinates, but ordinary molecular Gaussian calculations are not automatically periodic.

This means:

- gqteaMD wraps atoms inside the orthorhombic box.
- Gaussian receives the atomic coordinates.
- Gaussian does not necessarily know about the periodic simulation cell.

For isolated molecules or cluster calculations, this is acceptable.

For true periodic materials, you need a quantum chemistry backend or method that supports periodic boundary conditions, or a future force-provider adapter designed for periodic quantum calculations.

## 16. Output Files

### MD Log

The log file is whitespace-separated text with fixed-width numeric columns,
matching the alignment style used by XYZ trajectory atom lines:

```text
    step          time_fs     potential_eV       kinetic_eV         total_eV    temperature_K            CPU_s
       0       0.00000000       0.09162318       0.00000000       0.09162318       0.00000000       0.00341852
       1       0.25000000       0.09161770       0.00000548       0.09162318       0.01413698       0.00287641
```

Columns:

- `step`: MD step number.
- `time_fs`: simulation time in femtoseconds.
- `potential_eV`: potential energy in eV.
- `kinetic_eV`: kinetic energy in eV.
- `total_eV`: potential plus kinetic energy in eV.
- `temperature_K`: instantaneous temperature in kelvin.
- `CPU_s`: elapsed seconds spent calculating the logged step.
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
  Lennard-Jones gas (T* = 1.5, rho* = 0.03): compressibility factor 0.921,
  against 0.920 from the second virial coefficient. This checks the virial and the kinetic
  part; the tail-correction formulas are checked separately against their closed forms.
- `conserved_eV` (only with a thermostat): `total_eV` plus the thermostat's own
  energy, the quantity a thermostatted run conserves (see
  [Thermostat (NVT Temperature Control)](#thermostat-nvt-temperature-control)).
  With a barostat the log also has `volume_A3`, `pressure_bar` and
  `density_g_cm3`, and `conserved_eV` also includes the barostat's terms (see
  [Barostat (NPT Pressure Control)](#barostat-npt-pressure-control)).

If the log file already exists, new rows are appended to the end of the file.
The header is not duplicated.

No new input option is required for timing output. To use it, write a normal MD
log and choose the logging cadence:

```toml
[output]
log = "water_gqteaMD.log"
log_interval = 5
```

With this configuration, gqteaMD appends one log row every five MD steps, and
each row includes `CPU_s` as the seventh column. Use this field to
compare step cost across force providers, system sizes, or external quantum
chemistry calls.

### XYZ Trajectory

The trajectory file contains multiple XYZ frames:

```xyz
3
step=0 time_fs=0.00000000 energy_eV=0.09162318412378322
O       0.00000000       0.00000000       0.00000000
H       0.95720000       0.00000000       0.00000000
H      -0.23998720       0.92662721       0.00000000
```

Coordinates are written in angstrom. By default they are continuous unwrapped
coordinates, so a molecule that crosses a periodic boundary keeps moving outward
in the trajectory rather than reappearing on the opposite face. This is correct
for diffusion analysis but means molecules can be drawn outside the cell. Set
`wrap_trajectory = true` in `[output]` (or pass `--wrap-trajectory` for direct
XYZ runs) to write positions wrapped into the box instead.

If the trajectory file already exists, new frames are appended to the end of
the file.

### GEOMETRY, Velocity, And Force Files

gqteaMD rewrites `GEOMETRY` at every calculation step. It contains one latest
snapshot with ten atom-line columns: symbol, x, y, z, vx, vy, vz, Fx, Fy, Fz.
Positions are in angstrom, velocities are in angstrom/fs, and forces are in
eV/angstrom. When the run has a cell, `GEOMETRY` also carries `cell=a,b,c`
(the current box in angstrom, which changes during an NPT run).

The legacy `pos.xyz`, `vel.xyz`, and `forces.xyz` files are no longer written.

To follow the velocities or forces through the whole run, ask for a velocity
or a force trajectory in `[output]`. Each frame has the XYZ layout (atom count,
a comment with the step and time, then one line per atom) with three numbers
per atom, and one frame is written every `log_interval` steps:

```toml
[output]
trajectory = "TRAJEC.xyz"
log_interval = 10
velocity_trajectory = "TRAJEC.vel"
force_trajectory = "TRAJEC.for"
```

For direct XYZ runs, use the matching command-line options:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --velocities traj.vel --forces traj.for
```

### Restart File

If a `[restart]` section is present, gqteaMD writes a restart file at the
requested interval. The default recommended filename is:

```text
RESTART
```

This file is a compact NumPy archive written without an extension. It is meant
for gqteaMD to read, not for manual editing.

To resume a failed run, edit the TOML file:

```toml
[restart]
path = "RESTART"
interval = 10
resume_from_RESTART = true
```

Then run the same command again:

```bash
gqteaMD run your_input.toml
```

The simulation continues from the saved step, time, positions, velocities, and
forces in `RESTART`, and a thermostat continues from its saved state.

To restart from the latest output snapshot instead, make sure `GEOMETRY` and
`RESTART` are present from a previous TOML run and set:

```toml
[restart]
resume_from_GEOMETRY = true
```

gqteaMD reads positions, velocities, and forces from `GEOMETRY`, then reads
potential energy and total energy from `RESTART`.

## 17. Units

Internal units:

```text
length: angstrom
time: femtosecond
mass: atomic mass unit
energy: eV
force: eV/angstrom
temperature: kelvin
```

Gaussian conversion constants:

```text
1 Hartree = 27.211386245988 eV
1 Bohr = 0.529177210903 angstrom
1 Hartree/Bohr = 51.422067 eV/angstrom
```

Molar energy constants (the classical provider's `energy_unit`, and UFF):

```text
1 kcal/mol = 0.0433641153087705 eV
1 kJ/mol   = 1 kcal/mol / 4.184 = 0.0103642723 eV
```

Both match CODATA 2018 only to about 3e-7 (relative). The kcal/mol value is the one UFF
has always used, kept so that UFF results do not move.

The reported instantaneous temperature uses `3N - 3` kinetic degrees of freedom,
where `N` is the number of atoms. The three subtracted degrees of freedom
account for overall center-of-mass translation, matching the convention used by
common MD codes and by gqteaMD's Maxwell-Boltzmann velocity initialization. A
single atom therefore reports a temperature of zero. Each bond constraint
(`[constraints]`) removes one more degree of freedom: `3N - 3 - N_constraints`.

## 18. Testing

Run the test suite from the project folder, with the environment active:

```bash
conda activate gqteamd
python -m pytest
```

Expected result: every test passes.

Besides unit tests, the suite runs the real programs: the `xtb` executable and
xtb-python (both in the conda environment; their forces are checked against
finite differences of their energies, and against each other), and Gaussian 16
when `g16` is on `PATH`. A real-program test whose program is missing is
reported as skipped; `python -m pytest -rs` lists the reasons. The GitHub
continuous-integration run (Oracle Linux 9, the exact `environment.lock.txt`
environment) has no Gaussian, so the Gaussian test is skipped there.

The UFF tests are organized as a validation ladder:

- topology detection and explicit topology override tests
- atom-type and parameter-table validation tests
- force-gradient checks for bond, angle, Lennard-Jones, and Coulomb terms
- force-gradient checks for torsion and inversion terms
- nonbonded exclusion, 1-4 scaling, shifted-cutoff, and neighbor-list tests
- example TOML parsing tests for the bundled UFF examples

For force-field development, run at least:

```bash
python -m pytest tests/test_uff.py tests/test_cli.py
```

Then run representative examples:

```bash
gqteaMD run examples/uff_water.toml
gqteaMD run examples/uff_water_charged.toml
gqteaMD run examples/uff_ethene_explicit_topology.toml
```

Inspect the MD log for finite energies and the trajectory in a molecular
viewer. The tests check mathematical consistency and input parsing, but they
do not prove chemical transferability for every UFF atom type or molecule.

## 19. Troubleshooting

### `gqteaMD runs only on Linux`

gqteaMD was started outside Linux, for example from Windows PowerShell or
Command Prompt. Open the WSL terminal and run it there (see
[On Windows: Use WSL](#on-windows-use-wsl)).

### `gqteaMD: command not found`

The conda environment is not active in this shell, or gqteaMD is not installed
in it. Run:

```bash
conda activate gqteamd
gqteaMD --version
```

If the command is still missing, install gqteaMD into the environment from the
project folder:

```bash
pip install -e . --no-deps
```

### The error message is not enough

gqteaMD reports an error as one line, `gqteaMD: error: <message>`. To see where
it happened, for example when reporting a bug, run the same command again with
`--traceback`, which prints the full Python traceback instead:

```bash
gqteaMD run input.toml --traceback
```

### Gaussian command fails

Check that Gaussian works directly from the same terminal:

```bash
which g16
```

If nothing is printed, set Gaussian up first (see
[Gaussian Setup](#gaussian-setup)): `source $g16root/g16/bsd/g16.profile`, or
`module load gaussian` on a cluster. In a batch job, the job script must do
this itself.

If your Gaussian command has a different name or location, update the TOML
file:

```toml
command = "/path/to/g16"
```

When Gaussian runs but fails, read the step's log file in `workdir`, for
example `gaussian_steps/step_000000.log`.

### xTB fails

With `command` set, each step keeps `xtb.stdout` and `xtb.stderr` in its own
folder under `xtb_steps/`. Without `command` (xtb-python), the error is printed
directly. Check that the environment is active (`which xtb`,
`python -c "import xtb"`).

### `No built-in atomic mass for element`

The built-in table covers elements 1-118 (IUPAC 2016 standard atomic weights;
for elements without one, the mass of the longest-lived isotope), so this error
means the XYZ file has a symbol that is not an element symbol as written, for
example `CL` or `cl` instead of `Cl`, or a label such as `C1`. Element symbols
are case-sensitive: first letter upper case, second letter lower case.

### Energy jumps in Gaussian MD

Possible causes:

- Timestep is too large.
- SCF convergence is inconsistent between steps.
- Gaussian route section changed between runs.
- The system is not suitable for molecular Gaussian calculations with wrapped coordinates.

Try a smaller timestep and tighter SCF settings.

## 20. Current Limitations

The first version does not yet include:

- Rigid water (SETTLE) is not available for the classical provider; use `[constraints] h_bonds` with a flexible angle.
- Constraints other than fixed bond lengths (angles, rigid groups); bond
  constraints are available (`[constraints]`).
- Standard force-field topology readers.
- Native periodic quantum backend.
- Parallel force calculations.
- Advanced trajectory formats.

The code is structured so these features can be added as separate modules.

## 21. Recommended First Workflow

1. Prepare an XYZ file.
2. Create a TOML configuration file.
3. Start with the harmonic force provider to confirm paths and output.
4. Switch to the UFF, classical, or Gaussian force provider.
5. Use a small timestep.
6. Inspect the log file for energy behavior.
7. Inspect the XYZ trajectory in a molecular viewer.
