# gqteaMD

gqteaMD is a first-version molecular dynamics program built around velocity Verlet integration and modular force providers.

The initial implementation supports:

- XYZ input and XYZ trajectory output.
- Orthorhombic simulation cells with periodic wrapping.
- Velocity Verlet NVE propagation.
- Bussi (CSVR) thermostat for NVT, and Tully fewest-switches surface hopping for excited-state (nonadiabatic) dynamics.
- Swappable force providers.
- A simple classical force provider with harmonic bonds and Lennard-Jones nonbonded interactions.
- A first UFF provider with automatic bond detection, atom typing, harmonic bonds, harmonic angles, and Lennard-Jones interactions.
- An optional xTB provider through the xtb-python ASE calculator.
- A Gaussian single-point force provider.
- A deterministic harmonic force provider for tests and dry runs.

## Install

From this folder:

```powershell
python -m pip install -e .[dev]
```

To use the optional xTB provider, install the extra dependencies:

```powershell
python -m pip install -e .[xtb]
```

On platforms where the `xtb` Python wheels are unavailable, install
`xtb-python` separately, for example with conda-forge.

Check the installed version at any time:

```powershell
gqteaMD --version
```

See [USER_MANUAL.md](USER_MANUAL.md) for complete usage instructions.

## Minimal Run

```powershell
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

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --force-provider uff --temperature 300 --seed 12345
```

The reported temperature uses `3N - 3` degrees of freedom, so a single atom
reports zero.

## Temperature Control (NVT)

Without a thermostat, gqteaMD runs constant-energy NVE dynamics. To hold the
temperature near a target value and sample the canonical (NVT) ensemble, enable
the Bussi-Donadio-Parrinello stochastic velocity-rescaling thermostat (CSVR):

```toml
[dynamics]
timestep_fs = 0.5
steps = 1000
temperature_K = 300.0
thermostat = "bussi"
thermostat_tau_fs = 100.0
```

`thermostat_tau_fs` is the relaxation time in femtoseconds; larger values couple
to the heat bath more gently. A thermostat requires `temperature_K`. Under NVT
the logged `total_eV` is no longer conserved, because the thermostat exchanges
energy with the heat bath to control temperature.

Direct XYZ runs use the matching flags:

```powershell
gqteaMD run water.xyz --time-fs 1000 --dt-fs 0.5 --force-provider uff --temperature 300 --thermostat bussi --thermostat-tau-fs 100
```

## Nonadiabatic Dynamics (Surface Hopping)

gqteaMD implements Tully's fewest-switches surface hopping (FSSH) for excited-state
dynamics, following the method choices of the Newton-X platform. The nuclei move on
one electronic surface at a time while the electronic amplitudes are propagated and
used to make stochastic hops between surfaces. Enable it with a `[surface_hopping]`
section and a many-state electronic force provider:

```toml
[force_provider]
type = "gaussian_td"        # Gaussian TD-DFT excited states
route = "# B3LYP/6-31G(d)"
n_states = 3                 # ground state + 2 excited states

[dynamics]
timestep_fs = 0.5
steps = 2000

[surface_hopping]
enabled = true
initial_state = 1            # start on the first excited state (0 = ground)
propagator = "local_diabatization"   # or "nac_vector"
decoherence = "sdm"          # "none", "sdm", or "odc"
rescaling = "nac"            # "nac" or "isotropic"
frustrated = "reject"        # "reject" or "reverse"
electronic_substeps = 50
seed = 12345
```

Options:

- `propagator` — how the electronic amplitudes are advanced. `local_diabatization`
  uses orthonormalized wavefunction time-overlaps and is numerically stable through
  surface crossings (Newton-X default); `nac_vector` uses explicit nonadiabatic
  coupling vectors projected on the velocities (the classic Tully 1990 prescription).
- `decoherence` — coherence damping. `sdm` is the Granucci–Persico simplified decay
  of mixing; `odc` is the overlap-gated variant; `none` is pure FSSH.
- `rescaling` — after an accepted hop, velocities are rescaled to conserve total
  energy either along the coupling vector (`nac`) or uniformly (`isotropic`).
- `frustrated` — a hop with insufficient kinetic energy is either rejected
  (`reject`) or has its velocity component reversed (`reverse`).

Surface hopping writes a `SURFACE_HOPPING` log with the active state, per-state
energies, and electronic populations each step (set `output.surface_hopping_log` to
rename it). Like NVE, an accepted hop conserves the logged `total_eV` by rescaling
velocities.

To validate the implementation without a quantum-chemistry backend, the analytic
Tully scattering models are available as a force provider:

```toml
[force_provider]
type = "tully_model"
model = "tully1"             # "tully1", "tully2", or "tully3"
```

Note: the Gaussian TD-DFT backend currently provides state energies and the
active-state gradient. The amplitude propagators additionally require wavefunction
time-overlaps or nonadiabatic coupling vectors, which Gaussian does not emit
directly; supplying them needs an external overlap step. The analytic Tully models
exercise the full surface-hopping machinery end to end.

## Classical Run

The simple classical molecular dynamics provider supports harmonic bonds and
Lennard-Jones nonbonded interactions:

```powershell
gqteaMD run examples/classical_water.toml
```

It does not include standard force-field topology reading, angles, dihedrals,
Coulomb electrostatics, constraints, or force-field file support.

## UFF Run

The UFF provider assigns a small built-in Universal Force Field subset directly
from XYZ elements and coordinates. It currently supports H, C, N, O, F, P, S,
Cl, Br, and I with automatic bond detection, harmonic bonds, harmonic angles,
and Lennard-Jones nonbonded interactions. Directly bonded pairs and
angle-neighbor pairs are excluded from Lennard-Jones interactions:

```powershell
gqteaMD run examples/uff_water.toml
gqteaMD run examples/uff_methane.toml
```

You can also run UFF directly from an XYZ file:

```powershell
gqteaMD run examples/water.xyz --force-provider uff --time-fs 10 --dt-fs 0.5
```

This first milestone does not include torsions, inversion/out-of-plane terms,
aromatic/ring typing, bond-order correction, or electrostatics.

## xTB Run

The optional xTB provider uses the xtb-python ASE calculator to obtain single
point energies and forces during gqteaMD propagation. Install the optional
dependencies first:

```powershell
python -m pip install -e .[xtb]
```

On Windows or newer Python versions, install `xtb-python` separately if pip
cannot provide the compiled `xtb` package.

Then run the included example:

```powershell
gqteaMD run examples/xtb_water.toml
```

You can also use xTB directly from an XYZ file:

```powershell
gqteaMD run examples/water.xyz --force-provider xtb --xtb-method GFN2-xTB --time-fs 10 --dt-fs 0.5
```

xTB energies are used in eV and forces in eV/angstrom, matching gqteaMD's
internal units.

On Windows, where the Python `xtb` package may be unavailable, set the xTB
executable path in the TOML file:

```toml
[force_provider]
type = "xtb"
command = "C:/xTB/xtb-6.7.1/bin/xtb.exe"
method = "GFN2-xTB"
omp_num_threads = 4
```

When `omp_num_threads` is set, gqteaMD passes the value through both
`OMP_NUM_THREADS` and `MKL_NUM_THREADS` so xTB builds linked against Intel MKL
honor the same thread count.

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

Direct XYZ runs can use the matching CLI flags:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --velocities trajectory.vel --forces trajectory.for
```

## Easy Gaussian Run From An XYZ File

If you are in a folder that contains `water.xyz` and Gaussian 09 is installed in
`C:\G09`, run:

```powershell
cd C:\AJCamargo\testeMD
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09
```

This runs 20 MD steps because `10 fs / 0.5 fs = 20 steps`. By default, gqteaMD
uses a 20 angstrom cubic box and writes:

```text
TRAJEC.xyz
water_gqteaMD.log
GEOMETRY
gaussian_steps\
```

You can choose the Gaussian method/basis with `--route`:

```powershell
gqteaMD run water.xyz --time-fs 10 --dt-fs 0.5 --gaussian-home C:\G09 --route "# B3LYP/6-31G(d) SCF=Tight"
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

```powershell
gqteaMD run gaussian.toml
```

`nproc` is optional. When set, gqteaMD writes `%nprocshared=<nproc>` into each
Gaussian input file. Gaussian forces are converted from Hartree/Bohr to
eV/angstrom before integration.
