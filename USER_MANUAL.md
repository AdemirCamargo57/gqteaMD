# gqteaMD User Manual

gqteaMD is a Python molecular dynamics program that uses velocity Verlet integration and modular force providers. It can read atomic coordinates from XYZ files, propagate atoms in an orthorhombic simulation box, and obtain forces from a simple harmonic test potential, a first classical force-field provider, a first UFF provider, optional xTB single-point calculations, or Gaussian single-point force calculations.

## Index

- [1. Requirements](#1-requirements)
- [2. Installation](#2-installation)
  - [Updating `gqteaMD.exe` After Code Changes](#updating-gqteamdexe-after-code-changes)
  - [Oracle Linux 9.5 Installation](#oracle-linux-95-installation)
- [3. Packaging gqteaMD For Students](#3-packaging-gqteamd-for-students)
  - [Build The Package](#build-the-package)
  - [What To Give Students](#what-to-give-students)
  - [Student Installation](#student-installation)
  - [Student Quick Run Without TOML](#student-quick-run-without-toml)
- [4. Running The Example](#4-running-the-example)
- [5. Easy Gaussian Run From A Folder With An XYZ File](#5-easy-gaussian-run-from-a-folder-with-an-xyz-file)
- [6. Input XYZ File](#6-input-xyz-file)
- [7. Configuration File](#7-configuration-file)
- [8. Configuration Sections](#8-configuration-sections)
  - [`[input]`](#input)
  - [`[cell]`](#cell)
  - [`[dynamics]`](#dynamics)
  - [`[force_provider]`](#force_provider)
  - [`[output]`](#output)
  - [`[restart]`](#restart)
  - [Thermostat (NVT Temperature Control)](#thermostat-nvt-temperature-control)
  - [Surface Hopping (Nonadiabatic Dynamics)](#surface-hopping-nonadiabatic-dynamics)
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
  - [`gqteaMD` command is not recognized](#gqteamd-command-is-not-recognized)
  - [Gaussian command fails](#gaussian-command-fails)
  - [`No built-in atomic mass for element`](#no-built-in-atomic-mass-for-element)
  - [Energy jumps in Gaussian MD](#energy-jumps-in-gaussian-md)
  - [Access denied when using `Get-Content`](#access-denied-when-using-get-content)
- [20. Current Limitations](#20-current-limitations)
- [21. Recommended First Workflow](#21-recommended-first-workflow)

## 1. Requirements

gqteaMD works on Windows and Linux.

Required Python version:

```text
Python 3.11 or newer
```

Python dependencies:

```text
numpy
cclib
```

Development/test dependency:

```text
pytest
```

For Gaussian calculations, Gaussian must be installed separately and available as a command such as `g16`, `g16.exe`, or another local executable name.

For xTB calculations, install the optional Python dependencies in the active
environment:

```powershell
python -m pip install -e .[xtb]
```

The xTB provider uses the xtb-python ASE calculator. xTB itself may require
platform-specific installation steps depending on the operating system and
Python environment. If pip cannot provide the compiled `xtb` package for your
platform, install `xtb-python` separately, for example with conda-forge.

## 2. Installation

Open a terminal in the project folder:

```powershell
cd C:\gqteaMD\venv\src
```

Install gqteaMD in editable mode:

```powershell
python -m pip install -e .[dev]
```

On Linux or macOS shells, quote the optional dependency expression:

```bash
python -m pip install -e ".[dev]"
```

Confirm the installation and check the version:

```powershell
gqteaMD --version
```

This prints `gqteaMD <version>`, where the version comes from the installed
package metadata defined in `pyproject.toml`. After bumping the version, reinstall
the package so `gqteaMD --version` reports the new number.

### Updating `gqteaMD.exe` After Code Changes

On Windows, `gqteaMD.exe` is a small console-script launcher that calls the
installed Python package entry point:

```text
gqteaMD.cli:main
```

After changing files in the `gqteaMD` source code, reinstall the package from
the project folder:

```powershell
cd C:\gqteaMD\venv\src
C:\gqteaMD\venv\Scripts\python.exe -m pip install -e .
```

Editable mode means normal source-code changes under:

```text
C:\gqteaMD\venv\src\gqteaMD
```

are picked up by `gqteaMD.exe` the next time you run it.

Run the test suite before using the changed program:

```powershell
cd C:\gqteaMD\venv\src
C:\gqteaMD\venv\Scripts\python.exe -m pytest
```

If you changed `pyproject.toml`, package metadata, dependencies, or the console
script entry point, run the editable install command again:

```powershell
C:\gqteaMD\venv\Scripts\python.exe -m pip install -e .
```

### Oracle Linux 9.5 Installation

On Oracle Linux 9.5, install gqteaMD into a fresh Linux Python environment.
Do not copy a Windows `venv` folder to Linux, because virtual environments are
specific to one operating system and Python installation.

Install Python 3.11 and basic tools:

```bash
sudo dnf install -y python3.11 python3.11-pip git
```

If you plan to build from source, run tests, or install packages that need
local compilation, also install the compiler and Python headers:

```bash
sudo dnf install -y gcc gcc-c++ python3.11-devel
```

Create and activate a virtual environment:

```bash
python3.11 -m venv ~/gqteaMD-env
source ~/gqteaMD-env/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

If you have the gqteaMD source folder, install it in editable mode from the
project folder:

```bash
cd /path/to/gqteaMD
python -m pip install -e ".[dev]"
```

For a normal runtime installation without development and test tools, use:

```bash
python -m pip install -e .
```

If you have a built wheel file from the `dist` folder, install that wheel
instead:

```bash
python -m pip install dist/gqteaMD-0.2.0-py3-none-any.whl
```

If you installed gqteaMD from a Linux wheel file, such as
`gqteamd-0.3.0-py3-none-any.whl`, and want to replace it with a newer modified
version, uninstall the old package from the same Python environment first.
Activate the environment if you used one:

```bash
source /path/to/gqteaMD-env/bin/activate
```

Then uninstall the installed package:

```bash
python -m pip uninstall gqteamd
```

If you are not sure of the exact installed package name, check the active
environment:

```bash
python -m pip list | grep -i gq
python -m pip show gqteamd
```

Then install the new modified wheel:

```bash
python -m pip install /path/to/new-modified.whl
```

As an alternative, replace the installed wheel directly:

```bash
python -m pip install --force-reinstall /path/to/new-modified.whl
```

Check that the command is available:

```bash
gqteaMD --help
gqteaMD run examples/harmonic.toml
```

For Gaussian calculations on Linux, first make sure Gaussian works from the
same terminal:

```bash
g16
```

Then use the Linux Gaussian command in the TOML file:

```toml
command = "g16"
```

Or run directly from an XYZ file, changing the Gaussian path if needed:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home /path/to/gaussian
```

Check that the command is available:

```powershell
gqteaMD --help
```

## 3. Packaging gqteaMD For Students

If you want to distribute gqteaMD to students, build a Python wheel package.
Do not distribute the `venv` folder, because virtual environments are specific
to one computer and usually do not work correctly on other machines.

### Build The Package

On the instructor computer, open PowerShell in the project folder:

```powershell
cd C:\gqteaMD\venv\src
```

Install the Python build tool:

```powershell
python -m pip install build
```

Build the package:

```powershell
python -m build
```

This creates a `dist` folder containing files similar to:

```text
dist\gqteamd-0.1.0-py3-none-any.whl
dist\gqteamd-0.1.0.tar.gz
```

These two files are Python package distribution files:

- `gqteamd-0.1.0-py3-none-any.whl` is the wheel package. This is the
  easiest file for students to install, because it is already built.
- `gqteamd-0.1.0.tar.gz` is the source distribution. It contains the
  package source code and packaging metadata. It is mostly a backup or
  source package for package indexes, and students usually do not need it.

For normal student installation, give students the `.whl` file and have them
install that file with `pip`. You do not need to give students both files
unless you specifically want them to have the source distribution too.

If the student computer does not have internet access, also provide wheel
files for any required Python dependencies that are not already installed.

### What To Give Students

For a class distribution, make a zip file containing:

```text
gqteamd-0.1.0-py3-none-any.whl
water.xyz
water.toml
examples\methane.xyz
examples\uff_water.toml
examples\uff_methane.toml
README.md
USER_MANUAL.md
```

You can also include additional example XYZ and TOML files for different
molecules or methods.

Gaussian is not included in the gqteaMD package. Each student must have
Gaussian installed separately, and each TOML file must point to the correct
Gaussian executable on that student's computer.

For example, if Gaussian 09 for Windows is installed in `C:\G09W`, use:

```toml
command = "C:/G09W/g09.exe"
```

### Student Installation

Students should create their own Python environment:

```powershell
python -m venv gqteaMD-env
.\gqteaMD-env\Scripts\Activate.ps1
```

Then install the wheel file:

```powershell
python -m pip install .\gqteamd-0.1.0-py3-none-any.whl
```

Check that the command is available:

```powershell
gqteaMD --help
```

Then run an example:

```powershell
gqteaMD run water.toml
```

If PowerShell does not recognize `gqteaMD`, run it using the full path inside
the student's environment:

```powershell
& .\gqteaMD-env\Scripts\gqteaMD.exe run water.toml
```

In PowerShell, the `&` symbol is the call operator. It tells PowerShell to run
the following path as a command. This is useful when running an executable by
its full path, especially if the path contains spaces.

### Student Quick Run Without TOML

Students can also run directly from an XYZ file:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09W
```

This command runs a 10 fs simulation using a 0.5 fs timestep. The
`--gaussian-home` folder must be changed if Gaussian is installed somewhere
else.

## 4. Running The Example

The project includes a small harmonic-force example:

```powershell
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
C:\AJCamargo\testeMD
```

and this folder contains:

```text
water.xyz
```

If Gaussian 09 is installed in:

```text
C:\G09
```

run:

```powershell
cd C:\AJCamargo\testeMD
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09
```

This means:

- `water.xyz`: starting geometry.
- `--time-fs 10`: total MD simulation time is 10 femtoseconds.
- `--dt-fs 0.5`: each MD step is 0.5 femtoseconds.
- `--gaussian-home C:\G09`: tells gqteaMD where to find Gaussian 09.

Because:

```text
10 fs / 0.5 fs = 20 steps
```

gqteaMD runs 20 integration steps. If you prefer to give the maximum number of
steps directly, use `--steps`:

```powershell
gqteaMD run water.xyz --steps 20 --dt-fs 0.5 --gaussian-home C:\G09
```

Default output files are written in the same folder as `water.xyz`:

```text
TRAJEC.xyz
water_gqteaMD.log
GEOMETRY
gaussian_steps\
```

The default Gaussian route is:

```text
# B3LYP/6-31G(d) SCF=Tight
```

gqteaMD automatically adds `Force` and `NoSymm` if they are missing. To choose a
different Gaussian route, pass `--route`:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09 --route "# HF/3-21G SCF=Tight"
```

By default, direct XYZ runs use a cubic 20 angstrom cell. To change it:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09 --cell 30 30 30
```

For a quick test without Gaussian, use the harmonic provider:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider harmonic
```

To start a direct XYZ run with thermal velocities instead of starting from
rest, add `--temperature` in kelvin. Use `--seed` for reproducible velocities:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff --temperature 300 --seed 12345
```

gqteaMD draws Maxwell-Boltzmann velocities at the requested temperature, removes
the net center-of-mass drift, and rescales so the reported initial temperature
matches the requested value.

For a small UFF run without Gaussian or a TOML file, use:

```powershell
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

```powershell
gqteaMD run path\to\config.toml
```

Paths inside the configuration file are interpreted relative to the location of the configuration file.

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
  Bussi-Donadio-Parrinello stochastic velocity-rescaling (CSVR) thermostat for
  canonical NVT sampling. A thermostat requires `temperature_K`.
- `thermostat_tau_fs`: thermostat relaxation time in femtoseconds. Larger values
  couple to the heat bath more weakly. The default is `100.0`.

gqteaMD integrates with velocity Verlet. Without a thermostat the dynamics are
NVE (constant energy), and the center-of-mass motion removed at initialization
stays removed throughout the run. With the Bussi thermostat the dynamics sample
the canonical (NVT) ensemble at `temperature_K`. Barostats are a planned
extension point and are not implemented yet.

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

Trajectory and log files are appended if they already exist.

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

When a run is resumed, `steps` in `[dynamics]` means the number of additional
steps to run after loading the restart state.

### Thermostat (NVT Temperature Control)

By default gqteaMD runs constant-energy NVE dynamics: the total energy is
conserved and the temperature is free to drift. To hold the temperature near a
target value and sample the canonical (NVT) ensemble, enable a thermostat in the
`[dynamics]` section.

The available thermostat is the Bussi-Donadio-Parrinello stochastic
velocity-rescaling thermostat (CSVR), described in Bussi, Donadio, and
Parrinello, J. Chem. Phys. 126, 014101 (2007). Each step it rescales all
velocities by a single stochastic factor so the kinetic energy relaxes toward
the target while reproducing the correct canonical fluctuations.

```toml
[dynamics]
timestep_fs = 0.5
steps = 1000
temperature_K = 300.0
thermostat = "bussi"
thermostat_tau_fs = 100.0
seed = 12345
```

Fields:

- `thermostat`: `"none"` (default, NVE) or `"bussi"` (NVT). A thermostat
  requires `temperature_K`, which is used as the target temperature.
- `thermostat_tau_fs`: relaxation time in femtoseconds. Smaller values couple
  more strongly to the heat bath and equilibrate faster but perturb the
  dynamics more; larger values are gentler. A common choice is many times the
  timestep, for example `50`-`200` fs. The default is `100.0`.
- `seed`: shared with velocity initialization. Setting it makes both the initial
  velocities and the thermostat noise reproducible.

Notes:

- Because the thermostat exchanges energy with a virtual heat bath, the
  `total_eV` column in the log is no longer conserved under NVT. That is
  expected: the thermostat is doing work on the system to control temperature.
- The thermostat rescales every velocity by the same factor, so a system that
  started with zero center-of-mass momentum keeps it.
- The reported temperature uses `3N - 3` degrees of freedom, the same
  convention used to define the thermostat target.

Direct XYZ runs enable the same thermostat with command-line flags:

```powershell
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat bussi --thermostat-tau-fs 100
```

### Surface Hopping (Nonadiabatic Dynamics)

gqteaMD can run excited-state (nonadiabatic) dynamics with Tully's fewest-switches
surface hopping (FSSH), J. Chem. Phys. 93, 1061 (1990), following the method
choices of the Newton-X platform. The nuclei propagate on a single active
electronic surface while the electronic wavefunction amplitudes are propagated
alongside and used to make stochastic hops between surfaces. Hops are accompanied
by a velocity rescaling that conserves the total energy.

Surface hopping needs a force provider that supplies *all* electronic states, not
just one. Two are available: the Gaussian TD-DFT provider (`type = "gaussian_td"`)
for real molecules, and the analytic Tully model provider (`type = "tully_model"`)
for testing and teaching. Add a `[surface_hopping]` section to switch it on:

```toml
[force_provider]
type = "gaussian_td"
route = "# B3LYP/6-31G(d)"
n_states = 3                 # ground state + 2 excited states

[dynamics]
timestep_fs = 0.5
steps = 2000

[surface_hopping]
enabled = true
initial_state = 1            # 0 = ground state, 1 = first excited state, ...
propagator = "local_diabatization"   # or "nac_vector"
decoherence = "sdm"          # "none", "sdm", or "odc"
rescaling = "nac"            # "nac" or "isotropic"
frustrated = "reject"        # "reject" or "reverse"
electronic_substeps = 50     # electronic integration sub-steps per nuclear step
seed = 12345                 # makes the stochastic hops reproducible
```

Keys:

- `enabled`: set to `false` to keep the section but disable surface hopping.
- `initial_state`: the surface the trajectory starts on (`0` is the ground state).
- `propagator`: `"local_diabatization"` propagates the amplitudes from
  orthonormalized wavefunction time-overlaps and stays stable through surface
  crossings (the Newton-X default); `"nac_vector"` uses explicit nonadiabatic
  coupling vectors projected onto the nuclear velocities (the original Tully form).
- `decoherence`: coherence damping. `"sdm"` is the Granucci–Persico simplified
  decay of mixing, `"odc"` is the overlap-gated variant, and `"none"` is pure FSSH.
- `rescaling`: after an accepted hop, conserve the total energy by rescaling
  velocities along the coupling vector (`"nac"`) or uniformly (`"isotropic"`).
- `frustrated`: a hop that lacks the kinetic energy to climb to the new surface is
  either rejected (`"reject"`) or has its velocity component reversed (`"reverse"`).
- `electronic_substeps`: number of electronic sub-steps integrated per nuclear
  step (more sub-steps integrate the fast electronic phase more accurately).
- `seed`: seeds the random number generator used for the hopping decisions.

A surface-hopping run writes a `SURFACE_HOPPING` log next to the other outputs with
the step, time, active state, per-state energies, and electronic populations, plus
a note whenever a hop or a frustrated hop occurs. Rename it with
`surface_hopping_log` in the `[output]` section. As in NVE dynamics, an accepted
hop conserves the logged `total_eV` because the velocities are rescaled.

The analytic Tully models reproduce the standard one-dimensional scattering
problems and need no quantum-chemistry program:

```toml
[force_provider]
type = "tully_model"
model = "tully1"             # "tully1" (single avoided crossing),
                             # "tully2" (dual avoided crossing),
                             # "tully3" (extended coupling with reflection)
```

Limitation: the Gaussian TD-DFT provider returns the state energies and the
active-state gradient, but the amplitude propagators also need wavefunction
time-overlaps or nonadiabatic coupling vectors, which Gaussian does not print
directly. Driving a full Gaussian surface-hopping trajectory therefore requires an
external wavefunction-overlap step that is not yet wired in. The analytic Tully
models exercise the complete surface-hopping algorithm end to end.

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

The classical force provider is a simple classical molecular dynamics
implementation in gqteaMD. This version supports:

- harmonic bond stretching
- Lennard-Jones nonbonded interactions
- minimum-image distances in the orthorhombic simulation cell
- optional exclusion of directly bonded atom pairs from Lennard-Jones

It does not include standard force-field topology reading, angle bending,
dihedral torsions, Coulomb electrostatics, constraints, or full molecular
mechanics force-field support.

Example:

```toml
[force_provider]
type = "classical"
cutoff_angstrom = 10.0
exclude_bonded = true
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
- `cutoff_angstrom`: optional nonbonded cutoff in angstrom.
- `exclude_bonded`: when `true`, directly bonded atom pairs are skipped in the
  Lennard-Jones calculation.

Run the included classical example with:

```powershell
gqteaMD run examples/classical_water.toml
```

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
# Optional per-atom charges, stored for future electrostatics support.
charges = [-0.834, 0.417, 0.417]
# Fixed-charge Coulomb electrostatics. If omitted, electrostatics turns on
# automatically when charges are provided.
electrostatics = true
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
- `cutoff_angstrom`: optional nonbonded cutoff in angstrom.
- `atom_types`: optional explicit UFF atom type list. If omitted, gqteaMD
  assigns simple atom types automatically.
- `charges`: optional per-atom charge list in elementary charge units. The
  list length must match the number of atoms.
- `electrostatics`: optional boolean. If omitted, electrostatics is enabled
  when `charges` are provided and disabled when they are not. When enabled,
  gqteaMD computes pairwise fixed-charge Coulomb energy and forces using the
  same cutoff and exclusion policy as the Lennard-Jones term.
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
Torsion and inversion forces are evaluated by local central finite
differences, while angle forces are analytic.

Run the included UFF examples with:

```powershell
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

```powershell
gqteaMD run examples/water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff
```

The current electrostatics implementation is a simple direct pairwise Coulomb
term. It does not include Ewald/PME summation, dielectric screening,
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

The optional xTB force provider builds an ASE `Atoms` object at each force
evaluation, attaches the xtb-python ASE calculator, and reads the resulting
potential energy and Cartesian forces. ASE/xTB energies are in eV and forces
are in eV/angstrom, so no unit conversion is needed inside gqteaMD.

To use xtb.exe as an external program, like Gaussian, go to https://github.com/grimme-lab/xtb/releasesOpens a new window, 
download the Windows version, and extract it.

Install the optional dependencies before using this provider(this option only work for linux)

```powershell
cd C:\gqteaMD\venv\src
python -m pip install -e .[xtb]
```

On Windows or newer Python versions, pip may only install ASE from this extra.
In that case, install `xtb-python` separately, for example with conda-forge.

Example:

```toml
[force_provider]
type = "xtb"
# Optional on Linux when xtb-python is installed; recommended on Windows.
command = "C:/xTB/xtb-6.7.1/bin/xtb.exe"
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
- `command`: optional xTB executable path. When present, gqteaMD runs this
  executable with `--grad` and reads the generated gradient file. This is the
  recommended Windows/pip-only mode.
- `method`: xTB method name. The default is `"GFN2-xTB"`.
- `charge`: total molecular charge. The value is stored on the ASE `Atoms`
  object as initial charges for xTB.
- `multiplicity`: spin multiplicity. gqteaMD maps this to an unpaired-electron
  count of `multiplicity - 1` on the ASE `Atoms` object.
- `accuracy`: numerical xTB accuracy setting. The default is `1.0`.
- `electronic_temperature`: electronic temperature in K. The default is
  `300.0`.
- `max_iterations`: maximum self-consistent iterations. The default is `250`.
- `omp_num_threads`: when set, gqteaMD sets `OMP_NUM_THREADS` and
  `MKL_NUM_THREADS` to this positive integer before calling xtb-python or
  launching the xTB executable. This makes the setting effective for xTB builds
  linked against Intel MKL as well as OpenMP-controlled regions.
- `solvent`: GBSA implicit solvent name accepted by xtb-python. The default is
  `"none"`.
- `cache_api`: when `true`, ask xtb-python to reuse API objects where possible.
- `use_unwrapped_positions`: when `true`, pass continuous unwrapped
  coordinates reconstructed from gqteaMD image flags. The default is `true`.

Run the included xTB example with:

```powershell
gqteaMD run examples/xtb_water.toml
```

You can also run xTB directly from an XYZ file:

```powershell
gqteaMD run examples/water.xyz --time-fs 10 --dt-fs 0.5 --force-provider xtb --xtb-method GFN2-xTB
```

The direct XYZ xTB mode also uses `--charge` and `--multiplicity`.

## 13. Important xTB/PBC Note

gqteaMD has periodic boundary handling for the MD coordinates, but molecular
xTB calculations through the ASE calculator are not automatically equivalent
to a fully periodic condensed-phase simulation.

This means:

- gqteaMD wraps atoms inside the orthorhombic box.
- xTB receives the atomic coordinates for the current molecular structure.
- By default, gqteaMD sends unwrapped coordinates to avoid breaking molecules
  across a periodic boundary.
- You should validate the chosen xTB method and boundary treatment for the
  chemistry and system size you want to simulate.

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

On Linux, the command is often:

```toml
command = "g16"
```

On Windows, it may be:

```toml
command = "g16.exe"
```

Use the command that works in your terminal.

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
eV/angstrom.

The legacy `pos.xyz`, `vel.xyz`, and `forces.xyz` files are no longer written.

For direct XYZ runs, use the matching command-line options:

```powershell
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

```powershell
gqteaMD run your_input.toml
```

The simulation continues from the saved step, time, positions, velocities, and
forces in `RESTART`.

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

The reported instantaneous temperature uses `3N - 3` kinetic degrees of freedom,
where `N` is the number of atoms. The three subtracted degrees of freedom
account for overall center-of-mass translation, matching the convention used by
common MD codes and by gqteaMD's Maxwell-Boltzmann velocity initialization. A
single atom therefore reports a temperature of zero.

## 18. Testing

Run the test suite:

```powershell
python -m pytest
```

Expected result:

```text
all tests passed
```

The UFF tests are organized as a validation ladder:

- topology detection and explicit topology override tests
- atom-type and parameter-table validation tests
- force-gradient checks for bond, angle, Lennard-Jones, and Coulomb terms
- torsion and inversion finite-force smoke tests
- nonbonded exclusion, 1-4 scaling, shifted-cutoff, and neighbor-list tests
- example TOML parsing tests for the bundled UFF examples

For force-field development, run at least:

```powershell
python -m pytest tests/test_uff.py tests/test_cli.py
```

Then run representative examples:

```powershell
gqteaMD run examples/uff_water.toml
gqteaMD run examples/uff_water_charged.toml
gqteaMD run examples/uff_ethene_explicit_topology.toml
```

Inspect the MD log for finite energies and the trajectory in a molecular
viewer. The tests check mathematical consistency and input parsing, but they
do not prove chemical transferability for every UFF atom type or molecule.

## 19. Troubleshooting

### `gqteaMD` command is not recognized

The package may not be installed in the active Python environment.

Run:

```powershell
python -m pip install -e .[dev]
```

Then try:

```powershell
gqteaMD --help
```

### Gaussian command fails

Check that Gaussian works directly from the same terminal.

For example:

```powershell
g16
```

or:

```powershell
g16.exe
```

If your Gaussian command has a different name, update the TOML file:

```toml
command = "your_gaussian_command"
```

### `No built-in atomic mass for element`

The internal mass table does not yet include every element. Add the missing element to:

```text
gqteaMD/core/masses.py
```

### Energy jumps in Gaussian MD

Possible causes:

- Timestep is too large.
- SCF convergence is inconsistent between steps.
- Gaussian route section changed between runs.
- The system is not suitable for molecular Gaussian calculations with wrapped coordinates.

Try a smaller timestep and tighter SCF settings.

### Access denied when using `Get-Content`

Do not run `Get-Content` on a folder. Use it on a file:

```powershell
Get-Content .\gqteaMD\cli.py
```

To list files:

```powershell
Get-ChildItem .\gqteaMD -Recurse
```

## 20. Current Limitations

The first version does not yet include:

- Barostats.
- Thermostats other than Bussi (CSVR), such as Nose-Hoover or Berendsen.
- Classical dihedral and Coulomb force-field terms.
- Constraints.
- Standard force-field topology readers.
- Neighbor lists for large classical simulations.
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
