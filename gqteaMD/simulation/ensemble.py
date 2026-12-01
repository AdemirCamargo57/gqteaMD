"""Ensembles: the same TOML input run several times with different seeds.

``gqteaMD ensemble input.toml --runs N`` makes an ensemble folder (``<input>_ensemble`` next to
the input by default) with one folder per run, ``run_001`` ... Each holds a complete
``input.toml``: the original input with its own ``[dynamics] seed`` and the input geometry named
by a path relative to the run folder, so ``gqteaMD run run_003/input.toml`` repeats that run on
its own. The runs are started as separate ``gqteaMD run`` processes, ``parallel`` at a time,
each writing its output to ``run.out`` in its folder. At the end ``ensemble_summary.txt`` lists
every run (seed, status, steps, mean temperature, total-energy range and drift) and the mean and
spread over the finished runs.

The seed draws the initial velocities (and drives the Bussi or Langevin thermostat), so the input must set
``[dynamics] temperature_K``; without it, or with explicit velocities, every run would be the
same trajectory.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gqteaMD.config import dump_config, load_config

SUMMARY_NAME = "ensemble_summary.txt"


@dataclass
class RunResult:
    """What one run of an ensemble did."""

    name: str
    seed: int
    exit_code: int
    wall_s: float
    steps: int | None = None
    mean_temperature_k: float | None = None
    total_range_mev: float | None = None
    total_drift_mev: float | None = None
    message: str = ""


def prepare_ensemble(
    config_path: str | Path,
    runs: int,
    seed_start: int | None = None,
    directory: str | Path | None = None,
) -> list[tuple[Path, int]]:
    """Check the input and write one run folder with its ``input.toml`` per run.

    Returns (run folder, seed) pairs. Refuses an input whose runs would all be identical, an
    input that resumes from a restart, and an ensemble folder that already exists.
    """
    config_path = Path(config_path).resolve()
    if runs < 1:
        raise ValueError("--runs must be 1 or greater")
    config = load_config(config_path)
    dynamics = config.get("dynamics", {})
    if dynamics.get("temperature_K") is None:
        raise ValueError(
            "An ensemble needs [dynamics] temperature_K: the seed draws the initial velocities, so "
            "without a temperature every run would be the same trajectory"
        )
    if "velocities" in config:
        raise ValueError("An ensemble cannot use explicit velocities: every run would be the same trajectory")
    restart = config.get("restart", {})
    for key in ("resume_from_RESTART", "resume_from_GEOMETRY", "resume", "resume_from_outputs"):
        if str(restart.get(key, False)).strip().lower() in {"true", "1", "yes", "on"}:
            raise ValueError(f"An ensemble starts every run fresh: remove [restart] {key} from the input")

    if seed_start is None:
        seed_start = int(dynamics["seed"]) if dynamics.get("seed") is not None else 1
    root = Path(directory) if directory is not None else config_path.with_name(f"{config_path.stem}_ensemble")
    root = root.resolve()
    if root.exists():
        raise ValueError(f"The ensemble folder {root} already exists: remove it, or choose another with --directory")

    source_dir = config_path.parent
    xyz = (source_dir / config["input"]["xyz"]).resolve()
    if not xyz.is_file():
        raise FileNotFoundError(f"Input geometry not found: {xyz}")
    output = config.setdefault("output", {})
    output.setdefault("log", f"{xyz.stem}_gqteaMD.log")
    output.setdefault("trajectory", "TRAJEC.xyz")
    command = config.get("force_provider", {}).get("command")
    if isinstance(command, str) and "/" in command and not Path(command).is_absolute():
        config["force_provider"]["command"] = str((source_dir / command).resolve())

    width = max(3, len(str(runs)))
    prepared: list[tuple[Path, int]] = []
    for index in range(runs):
        seed = seed_start + index
        run_dir = root / f"run_{index + 1:0{width}d}"
        run_dir.mkdir(parents=True)
        run_config = {**config, "input": {**config["input"], "xyz": os.path.relpath(xyz, run_dir)}}
        run_config["dynamics"] = {**dynamics, "seed": seed}
        (run_dir / "input.toml").write_text(
            f"# Run {index + 1} of {runs} of the ensemble made from {config_path.name} (seed {seed}).\n"
            + dump_config(run_config),
            encoding="utf-8",
            newline="\n",
        )
        prepared.append((run_dir, seed))
    return prepared


def run_ensemble(prepared: list[tuple[Path, int]], parallel: int = 1, echo=print) -> list[RunResult]:
    """Run every prepared run as a ``gqteaMD run`` process, ``parallel`` at a time."""
    if parallel < 1:
        raise ValueError("--parallel must be 1 or greater")

    def one(item: tuple[Path, int]) -> RunResult:
        run_dir, seed = item
        started = time.perf_counter()
        with (run_dir / "run.out").open("w", encoding="utf-8") as out:
            completed = subprocess.run(
                [sys.executable, "-m", "gqteaMD.cli", "run", "input.toml"],
                cwd=run_dir,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result = summarize_run(run_dir, seed, completed.returncode, time.perf_counter() - started)
        status = "finished" if result.exit_code == 0 else f"FAILED (exit {result.exit_code})"
        echo(f"{run_dir.name} (seed {seed}): {status} in {result.wall_s:.1f} s")
        return result

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(one, prepared))


def summarize_run(run_dir: Path, seed: int, exit_code: int, wall_s: float) -> RunResult:
    """Read one run's log into a RunResult (the last lines of run.out when it failed)."""
    result = RunResult(run_dir.name, seed, exit_code, wall_s)
    log = run_dir / load_config(run_dir / "input.toml")["output"]["log"]
    if log.is_file():
        lines = log.read_text(encoding="utf-8").splitlines()
        header = lines[0].split() if lines else []
        # with a thermostat, the conserved quantity (K + V + thermostat energy) is the check
        energy_column = header.index("conserved_eV") if "conserved_eV" in header else 4
        rows = [line.split() for line in lines[1:] if line.strip()]
        if rows:
            total = np.array([float(row[energy_column]) for row in rows]) * 1000.0
            result.steps = int(rows[-1][0])
            result.mean_temperature_k = float(np.mean([float(row[5]) for row in rows]))
            result.total_range_mev = float(total.max() - total.min())
            result.total_drift_mev = float(total[-1] - total[0])
    if exit_code != 0:
        out = run_dir / "run.out"
        tail = out.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] if out.is_file() else []
        result.message = tail[0] if tail else ""
    return result


def summary_text(results: list[RunResult], source: str, thermostat: bool) -> str:
    """The ensemble summary: one line per run, then the mean and spread over finished runs."""
    lines = [
        f"Ensemble of {len(results)} runs of {source}.",
        (
            "With a thermostat, E_range and E_drift are those of the conserved quantity conserved_eV "
            "(K + V + the thermostat's energy, + P_0 V + the barostat's heat with a barostat), "
            "which only the integration error should change."
            if thermostat
            else "E_range and E_drift are those of the total energy, which NVE conserves."
        ),
        "",
        f"{'run':>8s} {'seed':>8s} {'status':>10s} {'steps':>8s} {'mean_T_K':>10s} {'E_range_meV':>12s} "
        f"{'E_drift_meV':>12s} {'wall_s':>9s}",
    ]
    for r in results:
        def fmt(value, spec):
            return format(value, spec) if value is not None else "-"
        status = "finished" if r.exit_code == 0 else "FAILED"
        lines.append(
            f"{r.name:>8s} {r.seed:8d} {status:>10s} {fmt(r.steps, '8d'):>8s} {fmt(r.mean_temperature_k, '10.1f'):>10s} "
            f"{fmt(r.total_range_mev, '12.2f'):>12s} {fmt(r.total_drift_mev, '12.2f'):>12s} {r.wall_s:9.1f}"
        )
    finished = [r for r in results if r.exit_code == 0 and r.mean_temperature_k is not None]
    lines.append("")
    if finished:
        temperatures = np.array([r.mean_temperature_k for r in finished])
        ranges = np.array([r.total_range_mev for r in finished])
        spread = float(np.std(temperatures, ddof=1)) if len(finished) > 1 else 0.0
        lines.append(
            f"{len(finished)} of {len(results)} runs finished. Mean temperature over the runs: "
            f"{temperatures.mean():.1f} K (standard deviation between runs {spread:.1f} K). "
            f"Largest total-energy range: {ranges.max():.2f} meV."
        )
    failed = [r for r in results if r.exit_code != 0]
    for r in failed:
        lines.append(f"{r.name} failed: {r.message or 'see run.out'} (details in {r.name}/run.out)")
    return "\n".join(lines) + "\n"
