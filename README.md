# gqteaMD

**Website:** https://ademircamargo57.github.io/gqteaMD/ · Licence: MIT ([LICENSE](LICENSE))

gqteaMD is a first-version molecular dynamics program built around velocity Verlet integration and modular force providers.

The initial implementation supports:

- XYZ input and XYZ trajectory output.
- Orthorhombic simulation cells with periodic wrapping.
- Velocity Verlet NVE propagation.
- Swappable force providers.
- A classical force-field provider: harmonic bonds and angles, Lennard-Jones, fixed-charge Coulomb (plain or damped shifted-force), exclusions and 1-4 scaling, parameters by atom type.
- A first UFF provider with automatic bond detection, atom typing, harmonic bonds, harmonic angles, and Lennard-Jones interactions.
- An xTB provider through the xtb executable or the xtb-python ASE calculator.
- A Gaussian single-point force provider.
- A deterministic harmonic force provider for tests and dry runs.

## Platform

gqteaMD runs **only on Linux**: Oracle Linux 9 (a workstation or a cluster),
other x86-64 Linux distributions, or Linux under WSL2 on Windows. On any other
system `gqteaMD` stops at once with an error. The environment is managed with
conda from the conda-forge channel.

## Install

You need conda; [Miniforge](https://github.com/conda-forge/miniforge) is
recommended (micromamba works the same way). Work in a Linux shell (on Windows:
in WSL).

### A release

Download `environment.lock.txt` and the wheel `gqteamd-0.12.0-py3-none-any.whl`
from the [GitHub release](https://github.com/AdemirCamargo57/gqteaMD/releases/latest),
then:

```bash
conda create -n gqteamd-0.12.0 --file environment.lock.txt
conda activate gqteamd-0.12.0
pip install --no-deps gqteamd-0.12.0-py3-none-any.whl
gqteaMD --version     # gqteaMD 0.12.0
```

What changed in each release: [CHANGELOG.md](CHANGELOG.md).

### From the source (for development)

```bash
git clone https://github.com/AdemirCamargo57/gqteaMD.git
cd gqteaMD
conda create -n gqteamd --file environment.lock.txt   # the exact, tested environment
conda activate gqteamd
pip install -e . --no-deps
gqteaMD --version
```

`environment.lock.txt` holds the exact linux-64 packages that the tests ran
with: Python 3.12, NumPy, SciPy, cclib, ASE, the `xtb` executable and xtb-python.
`environment.yml` lists the same packages with loose versions, for development
(`conda env create -f environment.yml` creates `gqteamd-dev`); see
[docs/development.md](docs/development.md).

Gaussian is licensed software and is not part of the environment. Set it up as
usual, for example `source $g16root/g16/bsd/g16.profile` or `module load
gaussian`, so `g16` is on `PATH`.

Keep runs on a Linux disk, for example `~/gqteaMD-runs/<name>`, not on a Windows
drive under `/mnt/c` (much slower file access under WSL).

See [USER_MANUAL.md](USER_MANUAL.md) for complete usage instructions.

## Minimal Run

```bash
gqteaMD run examples/harmonic.toml
```

## Initial Velocities And Temperature

By default a run starts from rest. To start with thermal velocities, set a
target temperature. In a TOML file, add it to `[dynamics]`:

```toml
[dynamics]
timestep_fs = 0.5
steps = 100
temperature_K = 300.0
seed = 12345
```

gqteaMD draws initial velocities from a Maxwell-Boltzmann distribution at
`temperature_K`, removes the net center-of-mass drift, and rescales so the
reported initial temperature matches the requested value. The optional `seed`
makes the velocities reproducible. The setting is ignored when explicit
velocities are supplied or when resuming from a restart file.

Direct XYZ runs use the matching CLI flags:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff --temperature 300 --seed 12345
```

The reported temperature uses `3N - 3` degrees of freedom, so a single atom
reports zero.

## Temperature Control (NVT)

Without a thermostat, gqteaMD runs constant-energy NVE dynamics. To hold the
temperature near a target value and sample the canonical (NVT) ensemble, enable
a thermostat: the Bussi stochastic velocity-rescaling thermostat (CSVR), a
deterministic Nose-Hoover chain, or Langevin dynamics (friction and noise on
every atom):

```toml
[dynamics]
timestep_fs = 0.5
steps = 1000
temperature_K = 300.0
thermostat = "nose-hoover"     # or "bussi" or "langevin"
thermostat_tau_fs = 100.0
thermostat_chain_length = 3    # Nose-Hoover only, default 3
```

`thermostat_tau_fs` is the coupling time in femtoseconds; larger values couple
to the heat bath more gently. A thermostat requires `temperature_K`. Under NVT
the logged `total_eV` is no longer conserved, because the thermostat exchanges
energy with the heat bath; instead the log gains a `conserved_eV` column (K + V
plus the thermostat's own energy), which should stay constant.

Direct XYZ runs use the matching flags:

```bash
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat bussi --thermostat-tau-fs 100
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat nose-hoover
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat langevin
```

With `barostat = "c-rescale"` (classical or UFF with a cutoff, plus a thermostat)
the box follows `pressure_bar`: NPT.

```toml
[dynamics]
thermostat = "bussi"
temperature_K = 300.0
barostat = "c-rescale"
pressure_bar = 1.0
```

## Bond Constraints (1 fs Time Steps)

The stretches of bonds to hydrogen are the fastest motions and limit the time
step to about 0.5 fs. Keeping those bonds at their starting length (RATTLE)
allows about 1 fs, which halves the number of xTB or Gaussian calculations:

```toml
[dynamics]
timestep_fs = 1.0

[constraints]
h_bonds = true
```

The lengths come from the input geometry (start from an optimized structure);
`bonds = [ { atoms = [0, 1], length_angstrom = 1.43 } ]` adds other pairs. The
temperature counts `3N - 3` minus one degree of freedom per constraint. Direct
XYZ runs use `--constrain-h-bonds`.

## Classical Run

The classical provider supports harmonic bonds and angles, Lennard-Jones and
fixed-charge Coulomb interactions, exclusions and 1-4 scaling, periodic and
OPLS dihedrals and improper dihedrals, with parameters given by atom type (see section 10 of the user manual):

```bash
gqteaMD run examples/classical_water.toml
gqteaMD run examples/classical_tip3p_water_box_npt.toml   # flexible TIP3P, NPT
gqteaMD run examples/classical_ethane_opls_npt.toml       # OPLS-AA ethane, NPT
```

Rigid water (SETTLE) and reading force-field files are not included yet.

## UFF Run

The UFF provider assigns a small built-in Universal Force Field subset directly
from XYZ elements and coordinates. It currently supports H, C, N, O, F, P, S,
Cl, Br, and I with automatic bond detection, harmonic bonds, harmonic angles,
and Lennard-Jones nonbonded interactions. Directly bonded pairs and
angle-neighbor pairs are excluded from Lennard-Jones interactions:

```bash
gqteaMD run examples/uff_water.toml
gqteaMD run examples/uff_methane.toml
```

You can also run UFF directly from an XYZ file:

```bash
gqteaMD run examples/water.xyz --force-provider uff --time-fs 10 --dt-fs 0.5
```

This first milestone does not include torsions, inversion/out-of-plane terms,
aromatic/ring typing, bond-order correction, or electrostatics.

## xTB Run

The xTB provider obtains single-point energies and forces from xTB at every MD
step. Both ways of calling xTB come with the conda environment: the
xtb-python ASE calculator (the default) and the `xtb` executable. Run the
included example:

```bash
gqteaMD run examples/xtb_water.toml
```

You can also use xTB directly from an XYZ file:

```bash
gqteaMD run examples/water.xyz --force-provider xtb --xtb-method GFN2-xTB --time-fs 10 --dt-fs 0.5
```

xTB energies are used in eV and forces in eV/angstrom, matching gqteaMD's
internal units. xTB treats the system as an isolated molecule (no periodic
boundaries), using unwrapped coordinates, in both modes.

To run the `xtb` executable instead of xtb-python, set `command` in the TOML
file (`"xtb"` uses the one in the conda environment; a full path selects
another build):

```toml
[force_provider]
type = "xtb"
command = "xtb"
method = "GFN2-xTB"
omp_num_threads = 4
```

When `omp_num_threads` is set, gqteaMD passes the value through both
`OMP_NUM_THREADS` and `MKL_NUM_THREADS` so xTB builds linked against Intel MKL
honor the same thread count.

## Ensembles Of Runs

One trajectory is one sample. To run the same input with several seeds and
compare the runs:

```bash
gqteaMD ensemble input.toml --runs 8 --parallel 4
```

Each run gets its own folder under `input_ensemble/` with a standalone
`input.toml` (only the seed differs), and `ensemble_summary.txt` lists every run's
mean temperature and total-energy range and drift, with the mean and spread over
the runs. The input needs `[dynamics] temperature_K`, since the seed draws the
initial velocities.

## Restart Files

TOML runs can periodically save a restart file named `RESTART`:

```toml
[restart]
path = "RESTART"
interval = 10
```

To resume after a crash, keep the same TOML file and add:

```toml
[restart]
path = "RESTART"
interval = 10
resume_from_RESTART = true
```

The resumed run loads positions, velocities, forces, energy, step, time, image
flags, symbols, masses, and cell from the restart file. The `steps` value is
the number of additional steps to run after restart.

## Output Files

Existing trajectory and log files are appended instead of overwritten. Log
headers are only written when the log file is new or empty.

Trajectory atom lines contain seven columns: symbol, x, y, z, vx, vy, vz.

```toml
[output]
trajectory = "TRAJEC.xyz"
log = "log.csv"
log_interval = 1
wrap_trajectory = false
```

Trajectory positions are continuous unwrapped coordinates by default, so a
molecule that crosses a periodic boundary keeps moving outward instead of
reappearing on the opposite face (better for diffusion analysis, but molecules
can be drawn outside the cell). Set `wrap_trajectory = true` — or pass
`--wrap-trajectory` for direct XYZ runs — to write positions wrapped into the
box so every atom stays inside it.

TOML and direct XYZ runs also write `GEOMETRY` at every calculation step. Each
atom line has ten columns: symbol, x, y, z, vx, vy, vz, Fx, Fy, Fz.

To restart from `GEOMETRY` plus the energies in `RESTART`, set:

```toml
[restart]
resume_from_GEOMETRY = true
```

Velocities and forces at every saved step go to their own trajectories when you
ask for them in `[output]` (one frame every `log_interval` steps):

```toml
[output]
velocity_trajectory = "TRAJEC.vel"
force_trajectory = "TRAJEC.for"
```

Direct XYZ runs use the matching CLI flags:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --velocities trajectory.vel --forces trajectory.for
```

When something fails, gqteaMD prints a one-line error; add `--traceback` to the
same command to see the full Python traceback.

## Easy Gaussian Run From An XYZ File

If you are in a folder that contains `water.xyz` and `g16` is on `PATH`, run:

```bash
cd ~/gqteaMD-runs/water
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-command g16
```

`--gaussian-home /usr/local/g16` instead picks `g16`, `g09` or `g03` from that
folder.

This runs 20 MD steps because `10 fs / 0.5 fs = 20 steps`. By default, gqteaMD
uses a 20 angstrom cubic box and writes:

```text
TRAJEC.xyz
water_gqteaMD.log
GEOMETRY
gaussian_steps/
```

You can choose the Gaussian method/basis with `--route`:

```bash
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-command g16 --route "# B3LYP/6-31G(d) SCF=Tight"
```

## Gaussian Run

Create a TOML file like:

```toml
[input]
xyz = "initial.xyz"

[cell]
a = 20.0
b = 20.0
c = 20.0

[dynamics]
timestep_fs = 0.5
steps = 100

[force_provider]
type = "gaussian"
command = "g16"
route = "# B3LYP/6-31G(d) Force NoSymm SCF=Tight"
charge = 0
multiplicity = 1
nproc = 4
workdir = "gaussian_steps"

[output]
trajectory = "TRAJEC.xyz"
log = "initial_gqteaMD.log"
```

Then run:

```bash
gqteaMD run gaussian.toml
```

`nproc` is optional. When set, gqteaMD writes `%nprocshared=<nproc>` into each
Gaussian input file. Gaussian forces are converted from Hartree/Bohr to
eV/angstrom before integration.

From the second step on, each SCF starts from the previous step's converged
orbitals (`Guess=Read` with `%OldChk`), which saves SCF cycles without changing
the converged energies and forces. Set `reuse_guess = false` in
`[force_provider]` (or pass `--no-reuse-guess`) to start every SCF from
scratch, for example with Gaussian 03, which has no `%OldChk`.
