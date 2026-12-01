"""Command-line entry points and configuration builders for gqteaMD."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version as _package_version
from pathlib import Path

import numpy as np

from gqteaMD.barostats.c_rescale import CRescaleBarostat
from gqteaMD.config import load_config
from gqteaMD.core.cell import Cell
from gqteaMD.core.constraints import BondConstraint, Rattle, bond_length, detect_h_bond_constraints
from gqteaMD.core.masses import masses_for_symbols
from gqteaMD.core.pressure import require_virial
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType
from gqteaMD.forces.gaussian import GaussianForceProvider
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.forces.xtb import XTBCommandForceProvider, XTBForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.io.restart import read_barostat_state, read_restart, read_thermostat_state
from gqteaMD.io.xyz import read_geometry, read_xyz
from gqteaMD.simulation.engine import Simulation
from gqteaMD.simulation.ensemble import SUMMARY_NAME, prepare_ensemble, run_ensemble, summary_text
from gqteaMD.thermostats.base import Thermostat
from gqteaMD.thermostats.bussi import BussiThermostat
from gqteaMD.thermostats.langevin import LangevinThermostat
from gqteaMD.thermostats.nose_hoover import NoseHooverChainThermostat


DEFAULT_GAUSSIAN_ROUTE = "# B3LYP/6-31G(d) SCF=Tight"
GAUSSIAN_EXECUTABLES = ("g16", "g09", "g03")
LINUX_ONLY_MESSAGE = (
    "gqteaMD runs only on Linux (Oracle Linux, other Linux distributions, or Linux under WSL2); "
    "this system reports platform {platform!r}. On Windows, run gqteaMD inside WSL."
)


def _require_linux(platform: str | None = None) -> None:
    """Exit with a clear message unless gqteaMD is running on Linux."""
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux"):
        sys.stderr.write(f"gqteaMD: error: {LINUX_ONLY_MESSAGE.format(platform=platform)}\n")
        raise SystemExit(1)


def _gqteamd_version() -> str:
    """Return the installed gqteaMD version, or 'unknown' when not installed."""
    try:
        return _package_version("gqteaMD")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and dispatch the requested subcommand."""
    _require_linux()
    parser = argparse.ArgumentParser(prog="gqteaMD")
    parser.add_argument(
        "--version",
        action="version",
        version=f"gqteaMD {_gqteamd_version()}",
        help="Show the gqteaMD version and exit",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run a molecular dynamics simulation")
    run_parser.add_argument("input", help="Path to a TOML configuration file or an XYZ geometry file")
    run_parser.add_argument("--time-fs", type=float, help="Total simulation time in femtoseconds for XYZ runs")
    run_parser.add_argument("--dt-fs", "--timestep-fs", dest="timestep_fs", type=float, help="MD timestep in femtoseconds")
    run_parser.add_argument("--steps", type=int, help="Number of MD integration steps. Overrides --time-fs when both are given")
    run_parser.add_argument("--cell", nargs=3, type=float, metavar=("A", "B", "C"), help="Orthorhombic cell lengths in angstrom")
    run_parser.add_argument("--box-size", type=float, default=20.0, help="Cubic box length in angstrom when --cell is omitted")
    run_parser.add_argument(
        "--force-provider",
        choices=("gaussian", "harmonic", "uff", "xtb"),
        default="gaussian",
        help="Force provider for XYZ runs",
    )
    run_parser.add_argument(
        "--gaussian-home",
        help="Gaussian installation folder that holds g16, g09 or g03, for example /usr/local/g16",
    )
    run_parser.add_argument("--gaussian-command", help="Gaussian executable or full path. Overrides --gaussian-home")
    run_parser.add_argument("--route", default=DEFAULT_GAUSSIAN_ROUTE, help="Gaussian route section")
    run_parser.add_argument("--charge", type=int, default=0, help="Molecular charge for Gaussian and xTB runs")
    run_parser.add_argument("--multiplicity", type=int, default=1, help="Spin multiplicity for Gaussian and xTB runs")
    run_parser.add_argument("--memory", help="Gaussian memory Link 0 value, for example 4GB or 4000MB")
    run_parser.add_argument("--chk", help="Gaussian checkpoint file. Defaults to a per-step file when not provided")
    run_parser.add_argument("--workdir", default="gaussian_steps", help="Folder for Gaussian input/output files")
    run_parser.add_argument(
        "--no-reuse-guess",
        dest="reuse_guess",
        action="store_false",
        help="Start every Gaussian SCF from scratch instead of from the previous step's orbitals",
    )
    run_parser.add_argument("--xtb-command", help="xTB executable for direct XYZ xTB runs")
    run_parser.add_argument("--xtb-method", default="GFN2-xTB", help="xTB method for direct XYZ xTB runs")
    run_parser.add_argument("--trajectory", default="TRAJEC.xyz", help="Output XYZ trajectory path")
    run_parser.add_argument("--log", help="Output MD log path")
    run_parser.add_argument("--velocities", help="Optional output velocity frame path, usually ending in .vel")
    run_parser.add_argument("--forces", help="Optional output force frame path, usually ending in .for")
    run_parser.add_argument("--log-interval", type=int, default=1, help="Write output every N steps")
    run_parser.add_argument(
        "--wrap-trajectory",
        dest="wrap_trajectory",
        action="store_true",
        help="Write trajectory positions wrapped into the cell instead of unwrapped",
    )
    run_parser.add_argument("--k", type=float, default=0.1, help="Harmonic force constant in eV/angstrom^2")
    run_parser.add_argument(
        "--temperature",
        type=float,
        help="Initial temperature in K. Generates Maxwell-Boltzmann velocities for XYZ runs",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducible initial-velocity generation",
    )
    run_parser.add_argument(
        "--thermostat",
        choices=("none", "bussi", "nose-hoover", "langevin"),
        default="none",
        help="Thermostat for NVT temperature control (XYZ runs). Requires --temperature",
    )
    run_parser.add_argument(
        "--thermostat-tau-fs",
        dest="thermostat_tau_fs",
        type=float,
        default=100.0,
        help="Thermostat relaxation time in femtoseconds",
    )
    run_parser.add_argument(
        "--thermostat-chain-length",
        dest="thermostat_chain_length",
        type=int,
        default=3,
        help="Number of thermostats in the Nose-Hoover chain (default 3)",
    )
    run_parser.add_argument("--bond-detection-scale", type=float, default=1.2, help="UFF bond detection scale")
    run_parser.add_argument(
        "--constrain-h-bonds",
        dest="constrain_h_bonds",
        action="store_true",
        help="Keep every bond to hydrogen at its starting length (RATTLE), which allows about 1 fs time steps",
    )
    run_parser.add_argument(
        "--traceback",
        action="store_true",
        help="On an error, show the full Python traceback instead of a one-line message (for debugging)",
    )
    ensemble_parser = subparsers.add_parser(
        "ensemble",
        help="Run a TOML input several times with different seeds, and summarize the runs",
    )
    ensemble_parser.add_argument("input", help="Path to a TOML configuration file (with [dynamics] temperature_K)")
    ensemble_parser.add_argument("--runs", type=int, required=True, help="Number of runs")
    ensemble_parser.add_argument(
        "--seed-start",
        dest="seed_start",
        type=int,
        help="Seed of the first run; run i uses seed-start + i - 1. Default: the input's seed, or 1",
    )
    ensemble_parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Runs at a time (default 1). Keep runs x threads per run within the cores you have",
    )
    ensemble_parser.add_argument(
        "--directory",
        help="Ensemble folder (default: <input name>_ensemble next to the input); must not exist yet",
    )
    ensemble_parser.add_argument(
        "--traceback",
        action="store_true",
        help="On an error, show the full Python traceback instead of a one-line message (for debugging)",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            return run_command(args)
        if args.command == "ensemble":
            return ensemble_command(args)
    except Exception as exc:
        if getattr(args, "traceback", False):
            raise
        parser.exit(1, f"gqteaMD: error: {exc} (run again with --traceback for details)\n")
    return 2


def ensemble_command(args: argparse.Namespace) -> int:
    """Prepare, run and summarize an ensemble; exit 1 when a run failed."""
    config_path = Path(args.input)
    if config_path.suffix.lower() != ".toml":
        raise ValueError("ensemble needs a .toml configuration file")
    prepared = prepare_ensemble(config_path, args.runs, args.seed_start, args.directory)
    root = prepared[0][0].parent
    print(f"Ensemble of {len(prepared)} runs in {root}, {args.parallel} at a time")
    results = run_ensemble(prepared, args.parallel)
    thermostat = str(load_config(config_path).get("dynamics", {}).get("thermostat", "none")).strip().lower() not in {"", "none"}
    text = summary_text(results, config_path.name, thermostat)
    (root / SUMMARY_NAME).write_text(text, encoding="utf-8", newline="\n")
    print()
    print(text, end="")
    print(f"Summary written to {root / SUMMARY_NAME}")
    return 0 if all(r.exit_code == 0 for r in results) else 1


def run_command(args: argparse.Namespace | str) -> int:
    """Run either a TOML-configured or direct-XYZ simulation."""
    if isinstance(args, str):
        return run_config_command(args)

    input_path = Path(args.input)
    if input_path.suffix.lower() == ".toml":
        return run_config_command(input_path)
    if input_path.suffix.lower() == ".xyz":
        return run_xyz_command(args)
    raise ValueError("input must be a .toml configuration file or a .xyz geometry file")


def run_config_command(config_path: str | Path) -> int:
    """Build and run a simulation from a TOML configuration file."""
    config_file = Path(config_path)
    config = load_config(config_file)
    base_dir = config_file.parent
    output_config = config.get("output", {})

    restart_config = config.get("restart", {})
    restart_path = _resolve(base_dir, restart_config.get("path", "RESTART"))
    resuming = True
    if _restart_bool(restart_config, "resume_from_GEOMETRY", "resume_from_outputs"):
        system, state = _read_output_restart(config, base_dir, restart_path)
        symbols = system.symbols
        system = replace(system, constraints=_constraints_from_config(config, base_dir, system, state.positions))
    elif _restart_bool(restart_config, "resume_from_RESTART", "resume"):
        system, state = read_restart(restart_path)
        symbols = system.symbols
        system = replace(system, constraints=_constraints_from_config(config, base_dir, system, state.positions))
    else:
        resuming = False
        xyz_path = _resolve(base_dir, config["input"]["xyz"])
        symbols, positions, _comment = read_xyz(xyz_path)
        cell_config = config["cell"]
        cell = Cell(float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
        system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=cell)
        system = replace(system, constraints=_constraints_from_config(config, base_dir, system, positions))

        velocities = np.zeros_like(positions)
        if "velocities" in config:
            velocities = np.array(config["velocities"], dtype=float)
        elif config.get("dynamics", {}).get("temperature_K") is not None:
            dyn = config["dynamics"]
            velocities = initial_velocities(
                system,
                positions,
                float(dyn["temperature_K"]),
                seed=None if dyn.get("seed") is None else int(dyn["seed"]),
                remove_com=_config_bool(dyn.get("remove_com_motion", True)),
            )

        state = State(positions=positions, velocities=velocities, forces=np.zeros_like(positions))
    state = _onto_constraints(system, state)
    dynamics_config = config["dynamics"]
    integrator = VelocityVerletIntegrator(float(dynamics_config["timestep_fs"]))
    thermostat = _build_thermostat(dynamics_config)
    if resuming and thermostat is not None:
        _restore_thermostat(thermostat, restart_path, state.step)
    force_provider = _build_force_provider(config, base_dir, symbols)
    barostat = _build_barostat(dynamics_config, thermostat, force_provider)
    if resuming and barostat is not None:
        _restore_state(barostat, read_barostat_state, "barostat", restart_path, state.step)

    trajectory = output_config.get("trajectory", "TRAJEC.xyz")
    log = output_config.get("log", _default_log_name_from_config(config))
    log_interval = int(output_config.get("log_interval", 1))
    wrap_trajectory = _config_bool(output_config.get("wrap_trajectory", False))
    velocity_trajectory = _optional_path(base_dir, output_config.get("velocity_trajectory"))
    force_trajectory = _optional_path(base_dir, output_config.get("force_trajectory"))
    restart_interval = restart_config.get("interval")

    simulation = Simulation(
        system,
        state,
        integrator,
        force_provider,
        thermostat=thermostat,
        log_pressure=_config_bool(output_config.get("log_pressure", False)),
        barostat=barostat,
    )
    simulation.run(
        int(dynamics_config["steps"]),
        trajectory_path=_resolve(base_dir, trajectory),
        log_path=_resolve(base_dir, log),
        geometry_path=_resolve(base_dir, "GEOMETRY"),
        velocity_path=velocity_trajectory,
        force_path=force_trajectory,
        log_interval=log_interval,
        restart_path=restart_path,
        restart_interval=None if restart_interval is None else int(restart_interval),
        wrap_trajectory=wrap_trajectory,
    )
    return 0


def run_xyz_command(args: argparse.Namespace) -> int:
    """Build and run a simulation directly from an XYZ file and CLI options."""
    xyz_path = Path(args.input)
    if not xyz_path.exists():
        raise FileNotFoundError(f"XYZ file not found: {xyz_path}")
    if args.timestep_fs is None:
        raise ValueError("XYZ runs need --dt-fs, for example --dt-fs 0.5")

    steps = _steps_from_args(args.steps, args.time_fs, args.timestep_fs)
    base_dir = xyz_path.parent if xyz_path.parent != Path("") else Path.cwd()
    symbols, positions, _comment = read_xyz(xyz_path)

    if args.cell is None:
        cell = Cell(args.box_size, args.box_size, args.box_size)
    else:
        cell = Cell(args.cell[0], args.cell[1], args.cell[2])

    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=cell)
    if getattr(args, "constrain_h_bonds", False):
        system = replace(system, constraints=tuple(detect_h_bond_constraints(symbols, cell, positions)))
    if args.temperature is not None:
        velocities = initial_velocities(system, positions, args.temperature, seed=args.seed)
    else:
        velocities = np.zeros_like(positions)
    state = _onto_constraints(
        system, State(positions=positions, velocities=velocities, forces=np.zeros_like(positions))
    )
    integrator = VelocityVerletIntegrator(args.timestep_fs)
    thermostat = _build_thermostat_from_args(args)
    force_provider = _build_quick_force_provider(args, base_dir)

    simulation = Simulation(system, state, integrator, force_provider, thermostat=thermostat)
    simulation.run(
        steps,
        trajectory_path=_resolve(base_dir, args.trajectory),
        log_path=_resolve(base_dir, args.log or _default_log_name_for_xyz(xyz_path)),
        geometry_path=_resolve(base_dir, "GEOMETRY"),
        velocity_path=None if args.velocities is None else _resolve(base_dir, args.velocities),
        force_path=None if args.forces is None else _resolve(base_dir, args.forces),
        log_interval=args.log_interval,
        wrap_trajectory=args.wrap_trajectory,
    )
    return 0


def _steps_from_args(steps: int | None, time_fs: float | None, timestep_fs: float) -> int:
    """Resolve explicit step count or total time into an integer step count."""
    if steps is not None:
        if steps < 0:
            raise ValueError("--steps must be zero or greater")
        return steps
    if time_fs is None:
        raise ValueError("XYZ runs need --time-fs or --steps")
    if time_fs < 0:
        raise ValueError("--time-fs must be zero or greater")
    raw_steps = time_fs / timestep_fs
    rounded_steps = round(raw_steps)
    if not math.isclose(raw_steps, rounded_steps, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("--time-fs must be an exact multiple of --dt-fs, or pass --steps explicitly")
    return int(rounded_steps)


NOSE_HOOVER_NAMES = {"nose-hoover", "nose_hoover", "nosehoover", "nhc"}


def _make_thermostat(
    name: str,
    temperature_K: float | None,
    tau_fs: float,
    timestep_fs: float,
    seed: int | None,
    chain_length: int,
    missing_temperature: str,
) -> Thermostat | None:
    """Create the named thermostat ("none", "bussi", "nose-hoover" or "langevin"), or None."""
    name = str(name).strip().lower()
    if name in {"", "none"}:
        return None
    if name not in {"bussi", "langevin", *NOSE_HOOVER_NAMES}:
        raise ValueError(f"Unknown thermostat: {name} (use none, bussi, nose-hoover or langevin)")
    if temperature_K is None:
        raise ValueError(missing_temperature)
    if name in {"bussi", "langevin"}:
        stochastic = BussiThermostat if name == "bussi" else LangevinThermostat
        return stochastic(
            target_temperature_K=float(temperature_K),
            tau_fs=float(tau_fs),
            timestep_fs=float(timestep_fs),
            seed=None if seed is None else [int(seed), 1],  # its own stream, not the initial velocities'
        )
    return NoseHooverChainThermostat(
        target_temperature_K=float(temperature_K),
        tau_fs=float(tau_fs),
        timestep_fs=float(timestep_fs),
        chain_length=int(chain_length),
    )


def _build_thermostat(dynamics_config: dict) -> Thermostat | None:
    """Create a thermostat from the TOML [dynamics] section, or None."""
    name = dynamics_config.get("thermostat")
    if name is None:
        return None
    temperature = dynamics_config.get("temperature_K")
    return _make_thermostat(
        name,
        None if temperature is None else float(temperature),
        float(dynamics_config.get("thermostat_tau_fs", 100.0)),
        float(dynamics_config["timestep_fs"]),
        None if dynamics_config.get("seed") is None else int(dynamics_config["seed"]),
        int(dynamics_config.get("thermostat_chain_length", 3)),
        f"The {str(name).strip().lower()} thermostat requires [dynamics] temperature_K",
    )


def _restore_thermostat(thermostat: Thermostat, restart_path: Path, step: int) -> None:
    """Continue the thermostat saved in the restart file, or say why it starts fresh."""
    _restore_state(thermostat, read_thermostat_state, "thermostat", restart_path, step)


def _restore_state(target, reader, label: str, restart_path: Path, step: int) -> None:
    """Continue the thermostat or barostat saved in the restart file, or say why it starts fresh.

    The saved state belongs to the restart file's step, so it is used only when the run resumes
    from that step (a GEOMETRY file is written every step, a restart file only every interval).
    """
    name = restart_path.name
    saved = reader(restart_path)
    if saved is None:
        _note(f"{name} has no {label} state (no {label}, or gqteaMD before 0.12): the {label} starts fresh")
        return
    restart_step = read_restart(restart_path)[1].step
    if restart_step != step:
        _note(
            f"the {label} state in {name} is from step {restart_step} and the geometry from step {step}:"
            f" the {label} starts fresh"
        )
        return
    try:
        target.load_restart_state(saved)
    except ValueError as error:
        _note(f"{error}: the {label} starts fresh")


C_RESCALE_NAMES = {"c-rescale", "crescale", "c_rescale"}


def _build_barostat(dynamics_config: dict, thermostat: Thermostat | None, force_provider) -> CRescaleBarostat | None:
    """Create the barostat of the TOML [dynamics] section, or None; refuse what NPT cannot run with."""
    name = str(dynamics_config.get("barostat", "none")).strip().lower()
    if name in {"", "none"}:
        return None
    if name not in C_RESCALE_NAMES:
        raise ValueError(f"Unknown barostat: {name} (use none or c-rescale)")
    if thermostat is None:
        raise ValueError("The barostat needs a thermostat (NPT): set [dynamics] thermostat")
    temperature = dynamics_config.get("temperature_K")
    if temperature is None:
        raise ValueError("The barostat needs [dynamics] temperature_K")
    require_virial(force_provider, "The barostat")
    if getattr(force_provider, "cutoff_angstrom", None) is None:
        raise ValueError("The barostat needs a nonbonded cutoff: set [force_provider] cutoff_angstrom")
    seed = dynamics_config.get("seed")
    return CRescaleBarostat(
        pressure_bar=float(dynamics_config.get("pressure_bar", 1.0)),
        temperature_K=float(temperature),
        tau_fs=float(dynamics_config.get("barostat_tau_fs", 2000.0)),
        compressibility_per_bar=float(dynamics_config.get("barostat_compressibility_per_bar", 4.5e-5)),
        timestep_fs=float(dynamics_config["timestep_fs"]),
        interval=int(dynamics_config.get("barostat_interval", 10)),
        seed=None if seed is None else [int(seed), 2],  # its own stream, not the thermostat's or the velocities'
    )


def _note(message: str) -> None:
    """Tell the user something about the run that is not an error."""
    print(f"Note: {message}", file=sys.stderr)


def _build_thermostat_from_args(args: argparse.Namespace) -> Thermostat | None:
    """Create a thermostat from direct-XYZ CLI options, or None."""
    name = getattr(args, "thermostat", "none") or "none"
    return _make_thermostat(
        name,
        args.temperature,
        float(args.thermostat_tau_fs),
        float(args.timestep_fs),
        args.seed,
        int(getattr(args, "thermostat_chain_length", 3)),
        f"--thermostat {name} requires --temperature",
    )


def _build_quick_force_provider(args: argparse.Namespace, base_dir: Path):
    """Create the force provider used by direct XYZ runs."""
    if args.force_provider == "harmonic":
        return HarmonicForceProvider(args.k)
    if args.force_provider == "uff":
        return UFFForceProvider(bond_detection_scale=args.bond_detection_scale)
    if args.force_provider == "xtb":
        if getattr(args, "xtb_command", None):
            return XTBCommandForceProvider(
                command=args.xtb_command,
                method=args.xtb_method,
                charge=float(args.charge),
                multiplicity=int(args.multiplicity),
                workdir=_resolve(base_dir, "xtb_steps"),
            )
        return XTBForceProvider(
            method=args.xtb_method,
            charge=float(args.charge),
            multiplicity=int(args.multiplicity),
        )
    command = args.gaussian_command or _gaussian_command_from_home(args.gaussian_home) or "g16"
    return GaussianForceProvider(
        route=args.route,
        charge=args.charge,
        multiplicity=args.multiplicity,
        workdir=_resolve(base_dir, args.workdir),
        command=command,
        memory=args.memory,
        chk=args.chk,
        reuse_guess=getattr(args, "reuse_guess", True),
    )


def _gaussian_command_from_home(gaussian_home: str | None) -> str | None:
    """Choose a Gaussian executable from a Gaussian installation directory."""
    if not gaussian_home:
        return None
    home = Path(gaussian_home)
    if not home.exists():
        raise FileNotFoundError(f"Gaussian folder not found: {home}")
    for name in GAUSSIAN_EXECUTABLES:
        candidate = home / name
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"No Gaussian executable ({', '.join(GAUSSIAN_EXECUTABLES)}) found in {home}. "
        "Pass the folder that contains it, for example /usr/local/g16, or use --gaussian-command."
    )


def _build_force_provider(config: dict, base_dir: Path, symbols: list[str]):
    """Create the force provider described by the TOML configuration."""
    provider_config = config["force_provider"]
    provider_type = provider_config["type"].lower()
    if provider_type == "harmonic":
        return HarmonicForceProvider(float(provider_config.get("k_ev_per_angstrom2", 1.0)))
    if provider_type == "classical":
        return _build_classical_force_provider(config, symbols)
    if provider_type == "uff":
        return _build_uff_force_provider(provider_config)
    if provider_type == "xtb":
        return _build_xtb_force_provider(provider_config, base_dir)
    if provider_type == "gaussian":
        nproc = provider_config.get("nproc", provider_config.get("nprocshared"))
        return GaussianForceProvider(
            route=provider_config["route"],
            charge=int(provider_config.get("charge", 0)),
            multiplicity=int(provider_config.get("multiplicity", 1)),
            workdir=_resolve(base_dir, provider_config.get("workdir", "gaussian_steps")),
            command=provider_config.get("command", "g16"),
            nproc=None if nproc is None else int(nproc),
            memory=provider_config.get("memory", provider_config.get("mem")),
            chk=provider_config.get("chk", provider_config.get("checkpoint")),
            reuse_guess=_config_bool(provider_config.get("reuse_guess", True)),
        )
    raise ValueError(f"Unknown force provider type: {provider_type}")


def _build_xtb_force_provider(provider_config: dict, base_dir: Path | None = None) -> XTBForceProvider:
    """Create an xTB provider from TOML force-provider settings."""
    provider_kwargs = {
        "method": str(provider_config.get("method", "GFN2-xTB")),
        "charge": None if provider_config.get("charge") is None else float(provider_config.get("charge", 0.0)),
        "multiplicity": None
        if provider_config.get("multiplicity") is None
        else int(provider_config.get("multiplicity", 1)),
        "accuracy": float(provider_config.get("accuracy", 1.0)),
        "electronic_temperature": float(provider_config.get("electronic_temperature", 300.0)),
        "omp_num_threads": None
        if provider_config.get("omp_num_threads") is None
        else int(provider_config.get("omp_num_threads")),
        "solvent": str(provider_config.get("solvent", "none")),
        "use_unwrapped_positions": _config_bool(provider_config.get("use_unwrapped_positions", True)),
    }
    command = provider_config.get("command")
    if command:
        workdir = provider_config.get("workdir", "xtb_steps")
        if base_dir is not None:
            workdir = _resolve(base_dir, workdir)
        return XTBCommandForceProvider(
            command=str(command),
            workdir=workdir,
            **provider_kwargs,
        )
    return XTBForceProvider(
        method=str(provider_config.get("method", "GFN2-xTB")),
        charge=None if provider_config.get("charge") is None else float(provider_config.get("charge", 0.0)),
        multiplicity=None
        if provider_config.get("multiplicity") is None
        else int(provider_config.get("multiplicity", 1)),
        accuracy=float(provider_config.get("accuracy", 1.0)),
        electronic_temperature=float(provider_config.get("electronic_temperature", 300.0)),
        max_iterations=int(provider_config.get("max_iterations", 250)),
        omp_num_threads=None
        if provider_config.get("omp_num_threads") is None
        else int(provider_config.get("omp_num_threads")),
        solvent=str(provider_config.get("solvent", "none")),
        cache_api=_config_bool(provider_config.get("cache_api", True)),
        use_unwrapped_positions=_config_bool(provider_config.get("use_unwrapped_positions", True)),
    )


def _read_output_restart(config: dict, base_dir: Path, restart_path: str | Path) -> tuple[System, State]:
    """Create a restart state from GEOMETRY and RESTART output files."""
    geometry_path = _resolve(base_dir, "GEOMETRY")
    symbols, positions, velocities, forces, comment = read_geometry(geometry_path)
    restart_system, restart_state = read_restart(restart_path)
    if restart_system.symbols != symbols:
        raise ValueError("GEOMETRY and RESTART files must contain the same atoms in the same order")

    step, time_fs, geometry_cell = _parse_output_restart_comment(comment)
    if geometry_cell is not None:
        cell = Cell(*geometry_cell)
    else:
        cell_config = config["cell"]
        cell = Cell(float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=cell)
    state = State(
        positions=positions,
        velocities=velocities,
        forces=forces,
        energy=restart_state.energy,
        total_energy=restart_state.total_energy,
        step=step,
        time_fs=time_fs,
    )
    return system, state


def _default_log_name_from_config(config: dict) -> str:
    """Build the default log filename from the configured XYZ input stem."""
    xyz = config.get("input", {}).get("xyz")
    if xyz is None:
        return "gqteaMD.log"
    return _default_log_name_for_xyz(Path(str(xyz)))


def _default_log_name_for_xyz(xyz_path: str | Path) -> str:
    """Build the default log filename from an XYZ path stem."""
    return f"{Path(xyz_path).stem}_gqteaMD.log"


def _parse_output_restart_comment(comment: str) -> tuple[int, float, tuple[float, float, float] | None]:
    """Extract step, time and (when present) the cell from a final Cartesian output comment."""
    values: dict[str, str] = {}
    for item in comment.split():
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        values[key] = value
    cell = tuple(float(x) for x in values["cell"].split(",")) if "cell" in values else None
    return int(values.get("step", 0)), float(values.get("time_fs", 0.0)), cell


def _build_uff_force_provider(provider_config: dict) -> UFFForceProvider:
    """Create a UFF provider from TOML force-provider settings."""
    cutoff = provider_config.get("cutoff_angstrom")
    atom_types = provider_config.get("atom_types")
    charges = provider_config.get("charges")
    electrostatics = provider_config.get("electrostatics")
    bond_orders = {}
    bonds = None
    if "bonds" in provider_config:
        bonds = []
        for bond_config in provider_config.get("bonds", []):
            atoms = bond_config["atoms"]
            if len(atoms) != 2:
                raise ValueError("UFF bonds entries must list exactly two atom indices")
            pair = (int(atoms[0]), int(atoms[1]))
            bonds.append(pair)
            if "order" in bond_config:
                bond_orders[pair] = float(bond_config["order"])
    for bond_order_config in provider_config.get("bond_orders", []):
        atoms = bond_order_config["atoms"]
        if len(atoms) != 2:
            raise ValueError("UFF bond_orders entries must list exactly two atom indices")
        bond_orders[(int(atoms[0]), int(atoms[1]))] = float(bond_order_config["order"])
    angles = _parse_uff_interactions(provider_config, "angles", 3)
    torsions = _parse_uff_interactions(provider_config, "torsions", 4)
    inversions = _parse_uff_interactions(provider_config, "inversions", 4)
    electrostatics_value = None if electrostatics is None else _config_bool(electrostatics)
    return UFFForceProvider(
        bond_detection_scale=float(provider_config.get("bond_detection_scale", 1.2)),
        cutoff_angstrom=None if cutoff is None else float(cutoff),
        atom_types=None if atom_types is None else list(atom_types),
        bonds=bonds,
        bond_orders=None if not bond_orders else bond_orders,
        angles=angles,
        torsions=torsions,
        inversions=inversions,
        charges=None if charges is None else [float(charge) for charge in charges],
        electrostatics=electrostatics_value,
        nonbonded_exclusions=str(provider_config.get("nonbonded_exclusions", "exclude_12_13")),
        lj_14_scale=float(provider_config.get("lj_14_scale", 1.0)),
        electrostatic_14_scale=float(provider_config.get("electrostatic_14_scale", 1.0)),
        lj_cutoff_mode=str(provider_config.get("lj_cutoff_mode", "plain")),
        use_neighbor_list=_config_bool(provider_config.get("use_neighbor_list", True)),
        neighbor_skin_angstrom=float(provider_config.get("neighbor_skin_angstrom", 2.0)),
        coulomb=str(provider_config.get("coulomb", "plain")),
        dsf_alpha_per_angstrom=float(provider_config.get("dsf_alpha_per_angstrom", 0.2)),
        tail_correction=_config_bool(provider_config.get("tail_correction", False)),
    )


def _parse_uff_interactions(provider_config: dict, key: str, atom_count: int) -> list[tuple[int, ...]] | None:
    """Parse optional UFF interaction arrays from TOML."""
    if key not in provider_config:
        return None
    interactions: list[tuple[int, ...]] = []
    for interaction_config in provider_config.get(key, []):
        atoms = interaction_config["atoms"]
        if len(atoms) != atom_count:
            raise ValueError(f"UFF {key} entries must list exactly {atom_count} atom indices")
        interactions.append(tuple(int(atom) for atom in atoms))
    return interactions


def _config_bool(value: object) -> bool:
    """Parse booleans from TOML-native bools or simple string values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return bool(value)


def _restart_bool(restart_config: dict, key: str, legacy_key: str) -> bool:
    """Read a restart boolean, preferring the current key over its legacy alias."""
    if key in restart_config:
        return _config_bool(restart_config[key])
    return _config_bool(restart_config.get(legacy_key, False))


def _build_classical_force_provider(config: dict, symbols: list[str]) -> ClassicalForceProvider:
    """Create a classical provider with harmonic bonds and Lennard-Jones terms."""
    provider_config = config["force_provider"]
    cutoff = provider_config.get("cutoff_angstrom")
    exclude_bonded = bool(provider_config.get("exclude_bonded", True))
    atom_types = list(provider_config.get("atom_types", symbols))

    bonds = []
    for bond_config in provider_config.get("bonds", []):
        atoms = bond_config["atoms"]
        if len(atoms) != 2:
            raise ValueError("Classical bonds must list exactly two atom indices")
        bonds.append(
            HarmonicBond(
                atom_i=int(atoms[0]),
                atom_j=int(atoms[1]),
                k_ev_per_angstrom2=float(bond_config["k_ev_per_angstrom2"]),
                r0_angstrom=float(bond_config["r0_angstrom"]),
            )
        )

    lj_config = provider_config.get("lennard_jones", {})
    lennard_jones = {
        atom_type: LennardJonesType(
            epsilon_ev=float(params["epsilon_ev"]),
            sigma_angstrom=float(params["sigma_angstrom"]),
        )
        for atom_type, params in lj_config.items()
    }

    return ClassicalForceProvider(
        atom_types=atom_types,
        bonds=bonds,
        lennard_jones=lennard_jones,
        cutoff_angstrom=None if cutoff is None else float(cutoff),
        exclude_bonded=exclude_bonded,
        use_neighbor_list=_config_bool(provider_config.get("use_neighbor_list", True)),
        tail_correction=_config_bool(provider_config.get("tail_correction", False)),
        neighbor_skin_angstrom=float(provider_config.get("neighbor_skin_angstrom", 2.0)),
    )


def _constraints_from_config(
    config: dict, base_dir: Path, system: System, positions: np.ndarray
) -> tuple[BondConstraint, ...]:
    """Build the bond constraints of the TOML [constraints] section.

    The lengths come from the starting geometry of the input XYZ file (also when resuming, if
    the file is still named and has the same atoms), else from ``positions``; an explicit
    ``length_angstrom`` overrides that. ``h_bonds = true`` adds every bond to hydrogen.
    """
    section = config.get("constraints")
    if not section:
        return ()
    reference = positions
    xyz = config.get("input", {}).get("xyz")
    if xyz is not None and _resolve(base_dir, xyz).is_file():
        xyz_symbols, xyz_positions, _comment = read_xyz(_resolve(base_dir, xyz))
        if xyz_symbols == list(system.symbols):
            reference = xyz_positions

    by_pair: dict[tuple[int, int], BondConstraint] = {}
    if _config_bool(section.get("h_bonds", False)):
        scale = float(section.get("bond_detection_scale", 1.2))
        for constraint in detect_h_bond_constraints(system.symbols, system.cell, reference, scale):
            by_pair[constraint.pair] = constraint
    for entry in section.get("bonds", []):
        atoms = entry.get("atoms") if isinstance(entry, dict) else None
        if atoms is None or len(atoms) != 2:
            raise ValueError("[constraints] bonds entries must be tables like { atoms = [0, 1] }")
        i, j = int(atoms[0]), int(atoms[1])
        if not (0 <= i < system.natoms and 0 <= j < system.natoms):
            raise ValueError(
                f"[constraints] bond {i}-{j} names an atom beyond the {system.natoms} atoms (indices start at 0)"
            )
        length = entry.get("length_angstrom")
        length = bond_length(system.cell, reference, i, j) if length is None else float(length)
        constraint = BondConstraint(i, j, length)
        by_pair[constraint.pair] = constraint
    return tuple(by_pair[pair] for pair in sorted(by_pair))


def _onto_constraints(system: System, state: State) -> State:
    """Bring the starting positions and velocities onto the bond constraints (no-op without)."""
    if not system.constraints:
        return state
    positions, velocities = Rattle(system.constraints).satisfy(
        system.cell, system.masses, state.positions, state.velocities
    )
    return state.with_updates(positions=positions, velocities=velocities)


def _optional_path(base_dir: Path, value: object) -> Path | None:
    """Resolve an optional output path from TOML; a missing or blank value means no file."""
    if value is None or not str(value).strip():
        return None
    return _resolve(base_dir, str(value).strip())


def _resolve(base_dir: Path, path: str | Path) -> Path:
    """Resolve relative config paths against the config file directory."""
    path = Path(path)
    return path if path.is_absolute() else base_dir / path


if __name__ == "__main__":
    raise SystemExit(main())
