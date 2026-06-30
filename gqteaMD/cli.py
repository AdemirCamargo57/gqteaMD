"""Command-line entry points and configuration builders for gqteaMD."""

from __future__ import annotations

import argparse
import math
from importlib.metadata import PackageNotFoundError, version as _package_version
from pathlib import Path

import numpy as np

from gqteaMD.config import load_config
from gqteaMD.core.cell import Cell
from gqteaMD.core.masses import masses_for_symbols
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import maxwell_boltzmann_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType
from gqteaMD.forces.gaussian import GaussianForceProvider
from gqteaMD.forces.mock import HarmonicForceProvider
from gqteaMD.forces.uff import UFFForceProvider
from gqteaMD.forces.xtb import XTBCommandForceProvider, XTBForceProvider
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.io.restart import read_restart
from gqteaMD.io.xyz import read_geometry, read_xyz
from gqteaMD.nonadiabatic.amplitudes import LocalDiabatizationPropagator, NACVectorPropagator
from gqteaMD.nonadiabatic.decoherence import NoDecoherence, ODCDecoherence, SDMDecoherence
from gqteaMD.nonadiabatic.gaussian_td import GaussianExcitedStateProvider
from gqteaMD.nonadiabatic.hopping import SurfaceHopper
from gqteaMD.nonadiabatic.models import TullyModelProvider
from gqteaMD.simulation.engine import Simulation
from gqteaMD.thermostats.bussi import BussiThermostat


DEFAULT_GAUSSIAN_ROUTE = "# B3LYP/6-31G(d) SCF=Tight"


def _gqteamd_version() -> str:
    """Return the installed gqteaMD version, or 'unknown' when not installed."""
    try:
        return _package_version("gqteaMD")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and dispatch the requested subcommand."""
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
    run_parser.add_argument("--gaussian-home", help=r"Gaussian installation folder, for example C:\G09")
    run_parser.add_argument("--gaussian-command", help="Gaussian executable or full path. Overrides --gaussian-home")
    run_parser.add_argument("--route", default=DEFAULT_GAUSSIAN_ROUTE, help="Gaussian route section")
    run_parser.add_argument("--charge", type=int, default=0, help="Molecular charge for Gaussian and xTB runs")
    run_parser.add_argument("--multiplicity", type=int, default=1, help="Spin multiplicity for Gaussian and xTB runs")
    run_parser.add_argument("--memory", help="Gaussian memory Link 0 value, for example 4GB or 4000MB")
    run_parser.add_argument("--chk", help="Gaussian checkpoint file. Defaults to a per-step file when not provided")
    run_parser.add_argument("--workdir", default="gaussian_steps", help="Folder for Gaussian input/output files")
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
        choices=("none", "bussi"),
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
    run_parser.add_argument("--bond-detection-scale", type=float, default=1.2, help="UFF bond detection scale")
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            return run_command(args)
    except Exception as exc:
        parser.exit(1, f"gqteaMD: error: {exc}\n")
    return 2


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
    if _restart_bool(restart_config, "resume_from_GEOMETRY", "resume_from_outputs"):
        system, state = _read_output_restart(config, base_dir, restart_path)
        symbols = system.symbols
    elif _restart_bool(restart_config, "resume_from_RESTART", "resume"):
        system, state = read_restart(restart_path)
        symbols = system.symbols
    else:
        xyz_path = _resolve(base_dir, config["input"]["xyz"])
        symbols, positions, _comment = read_xyz(xyz_path)
        cell_config = config["cell"]
        cell = Cell(float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
        system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=cell)

        velocities = np.zeros_like(positions)
        if "velocities" in config:
            velocities = np.array(config["velocities"], dtype=float)
        elif config.get("dynamics", {}).get("temperature_K") is not None:
            dyn = config["dynamics"]
            velocities = maxwell_boltzmann_velocities(
                system.masses,
                float(dyn["temperature_K"]),
                seed=None if dyn.get("seed") is None else int(dyn["seed"]),
                remove_com=_config_bool(dyn.get("remove_com_motion", True)),
            )

        state = State(positions=positions, velocities=velocities, forces=np.zeros_like(positions))
    dynamics_config = config["dynamics"]
    integrator = VelocityVerletIntegrator(float(dynamics_config["timestep_fs"]))
    thermostat = _build_thermostat(dynamics_config)
    force_provider = _build_force_provider(config, base_dir, symbols)
    surface_hopper = _build_surface_hopper(config)
    if surface_hopper is not None and state.amplitudes is None:
        initial_state_index = int(config.get("surface_hopping", {}).get("initial_state", 0))
        state = state.with_updates(active_state=initial_state_index)

    trajectory = output_config.get("trajectory", "TRAJEC.xyz")
    log = output_config.get("log", _default_log_name_from_config(config))
    log_interval = int(output_config.get("log_interval", 1))
    wrap_trajectory = _config_bool(output_config.get("wrap_trajectory", False))
    restart_interval = restart_config.get("interval")
    surface_hopping_log = None
    if surface_hopper is not None:
        surface_hopping_log = _resolve(base_dir, output_config.get("surface_hopping_log", "SURFACE_HOPPING"))

    simulation = Simulation(
        system, state, integrator, force_provider, thermostat=thermostat, surface_hopper=surface_hopper
    )
    simulation.run(
        int(dynamics_config["steps"]),
        trajectory_path=_resolve(base_dir, trajectory),
        log_path=_resolve(base_dir, log),
        geometry_path=_resolve(base_dir, "GEOMETRY"),
        log_interval=log_interval,
        restart_path=restart_path,
        restart_interval=None if restart_interval is None else int(restart_interval),
        wrap_trajectory=wrap_trajectory,
        surface_hopping_path=surface_hopping_log,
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
    if args.temperature is not None:
        velocities = maxwell_boltzmann_velocities(system.masses, args.temperature, seed=args.seed)
    else:
        velocities = np.zeros_like(positions)
    state = State(positions=positions, velocities=velocities, forces=np.zeros_like(positions))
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


def _build_thermostat(dynamics_config: dict) -> BussiThermostat | None:
    """Create a thermostat from the TOML [dynamics] section, or None."""
    name = dynamics_config.get("thermostat")
    if name is None:
        return None
    name = str(name).strip().lower()
    if name in {"", "none"}:
        return None
    if name == "bussi":
        if dynamics_config.get("temperature_K") is None:
            raise ValueError("The Bussi thermostat requires [dynamics] temperature_K")
        return BussiThermostat(
            target_temperature_K=float(dynamics_config["temperature_K"]),
            tau_fs=float(dynamics_config.get("thermostat_tau_fs", 100.0)),
            timestep_fs=float(dynamics_config["timestep_fs"]),
            seed=None if dynamics_config.get("seed") is None else int(dynamics_config["seed"]),
        )
    raise ValueError(f"Unknown thermostat: {name}")


def _build_thermostat_from_args(args: argparse.Namespace) -> BussiThermostat | None:
    """Create a thermostat from direct-XYZ CLI options, or None."""
    name = getattr(args, "thermostat", "none") or "none"
    if name == "none":
        return None
    if name == "bussi":
        if args.temperature is None:
            raise ValueError("--thermostat bussi requires --temperature")
        return BussiThermostat(
            target_temperature_K=float(args.temperature),
            tau_fs=float(args.thermostat_tau_fs),
            timestep_fs=float(args.timestep_fs),
            seed=args.seed,
        )
    raise ValueError(f"Unknown thermostat: {name}")


def _build_surface_hopper(config: dict) -> SurfaceHopper | None:
    """Create a fewest-switches surface hopper from the TOML [surface_hopping] section."""
    sh_config = config.get("surface_hopping")
    if sh_config is None or not _config_bool(sh_config.get("enabled", True)):
        return None

    substeps = int(sh_config.get("electronic_substeps", 50))
    propagator_name = str(sh_config.get("propagator", "local_diabatization")).strip().lower()
    if propagator_name in {"local_diabatization", "local", "overlap"}:
        propagator = LocalDiabatizationPropagator(substeps=substeps)
    elif propagator_name in {"nac_vector", "nac"}:
        propagator = NACVectorPropagator(substeps=substeps)
    else:
        raise ValueError(f"Unknown surface-hopping propagator: {propagator_name}")

    decoherence = _build_decoherence(sh_config.get("decoherence", "none"))
    rescaling = str(sh_config.get("rescaling", "nac")).strip().lower()
    frustrated = str(sh_config.get("frustrated", "reject")).strip().lower()
    seed = None if sh_config.get("seed") is None else int(sh_config["seed"])
    return SurfaceHopper(
        propagator=propagator,
        decoherence=decoherence,
        rescaling=rescaling,
        frustrated=frustrated,
        seed=seed,
    )


def _build_decoherence(name: object):
    """Create a decoherence correction from a TOML name (none/sdm/odc)."""
    decoherence_name = str(name).strip().lower()
    if decoherence_name in {"", "none"}:
        return NoDecoherence()
    if decoherence_name == "sdm":
        return SDMDecoherence()
    if decoherence_name == "odc":
        return ODCDecoherence()
    raise ValueError(f"Unknown decoherence correction: {decoherence_name}")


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
    )


def _gaussian_command_from_home(gaussian_home: str | None) -> str | None:
    """Choose a Gaussian executable from a Gaussian installation directory."""
    if not gaussian_home:
        return None
    home = Path(gaussian_home)
    if not home.exists():
        raise FileNotFoundError(f"Gaussian folder not found: {home}")
    candidates = ("g09.exe", "g09", "g16.exe", "g16", "g03.exe", "g03")
    for name in candidates:
        candidate = home / name
        if candidate.exists():
            return str(candidate)
    return str(home / "g09.exe")


def _build_force_provider(config: dict, base_dir: Path, symbols: list[str]):
    """Create the force provider described by the TOML configuration."""
    provider_config = config["force_provider"]
    provider_type = provider_config["type"].lower()
    if provider_type == "harmonic":
        return HarmonicForceProvider(float(provider_config.get("k_ev_per_angstrom2", 1.0)))
    if provider_type in {"tully_model", "tully"}:
        return TullyModelProvider(model=str(provider_config.get("model", "tully1")))
    if provider_type == "classical":
        return _build_classical_force_provider(config, symbols)
    if provider_type == "uff":
        return _build_uff_force_provider(provider_config)
    if provider_type == "xtb":
        return _build_xtb_force_provider(provider_config, base_dir)
    if provider_type in {"gaussian_td", "gaussian_excited"}:
        nproc = provider_config.get("nproc", provider_config.get("nprocshared"))
        return GaussianExcitedStateProvider(
            route=provider_config["route"],
            charge=int(provider_config.get("charge", 0)),
            multiplicity=int(provider_config.get("multiplicity", 1)),
            workdir=_resolve(base_dir, provider_config.get("workdir", "gaussian_steps")),
            n_states=int(provider_config.get("n_states", 2)),
            command=provider_config.get("command", "g16"),
            nproc=None if nproc is None else int(nproc),
            memory=provider_config.get("memory", provider_config.get("mem")),
            chk=provider_config.get("chk", provider_config.get("checkpoint")),
        )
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

    cell_config = config["cell"]
    cell = Cell(float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=cell)
    step, time_fs = _parse_output_restart_comment(comment)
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


def _parse_output_restart_comment(comment: str) -> tuple[int, float]:
    """Extract step and time metadata from a final Cartesian output comment."""
    values: dict[str, str] = {}
    for item in comment.split():
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        values[key] = value
    return int(values.get("step", 0)), float(values.get("time_fs", 0.0))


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
    )


def _resolve(base_dir: Path, path: str | Path) -> Path:
    """Resolve relative config paths against the config file directory."""
    path = Path(path)
    return path if path.is_absolute() else base_dir / path


if __name__ == "__main__":
    raise SystemExit(main())
