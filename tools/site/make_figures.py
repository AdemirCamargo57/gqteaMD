"""Build the two data figures of the project website (docs/) from a gqteaMD run.

Usage, in WSL from the repository root, after running examples/xtb_ethanol_nve.toml:

    python tools/site/make_figures.py RUN_DIR --docs docs

RUN_DIR holds the run's ethanol_traj.xyz and ethanol_md.log (--trajectory and --log name
other files). The script writes DOCS/trajectory.json, the frames of the 3D player, and replaces
the energy figure between the two markers of DOCS/index.html. The run is only read.

The figure carries its key numbers as data attributes (steps, time step, mean temperature,
total-energy range and drift); the site test checks the captions of index.html against them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

BEGIN = "<!-- energy-svg:begin -->"
END = "<!-- energy-svg:end -->"
WIDTH, HEIGHT = 640, 420
LEFT, RIGHT, TOP, BOTTOM = 64, 16, 44, 52
FRAME_EVERY_FS = 2.0
PLOT_EVERY_FS = 2.0
LEGEND = (("en-line en-kin", "kinetic"), ("en-line en-pot", "potential"), ("en-line en-tot", "total"))


def read_trajectory(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Symbols, frame times (fs) and positions (frames x atoms x 3, angstrom) of a gqteaMD XYZ trajectory."""
    lines = path.read_text(encoding="utf-8").splitlines()
    symbols: list[str] | None = None
    times: list[float] = []
    frames: list[list[list[float]]] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        natoms = int(lines[i].split()[0])
        fields = dict(item.split("=", 1) for item in lines[i + 1].split() if "=" in item)
        atoms = [line.split() for line in lines[i + 2 : i + 2 + natoms]]
        frame_symbols = [atom[0] for atom in atoms]
        if symbols is None:
            symbols = frame_symbols
        elif frame_symbols != symbols:
            raise ValueError(f"{path}: the atoms change between frames")
        times.append(float(fields["time_fs"]))
        frames.append([[float(value) for value in atom[1:4]] for atom in atoms])
        i += 2 + natoms
    if symbols is None:
        raise ValueError(f"{path}: no frames")
    return symbols, np.array(times), np.array(frames)


def read_log(path: Path) -> dict[str, np.ndarray]:
    """The columns of a gqteaMD MD log, by header name."""
    lines = path.read_text(encoding="utf-8").splitlines()
    names = lines[0].split()
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:] if line.strip()])
    return {name: rows[:, k] for k, name in enumerate(names)}


def every(times: np.ndarray, spacing_fs: float) -> np.ndarray:
    """Indices of the samples on a grid of `spacing_fs` (the first and the last always kept)."""
    keep = [k for k, t in enumerate(times) if math.isclose(t / spacing_fs, round(t / spacing_fs), abs_tol=1e-6)]
    if keep[-1] != len(times) - 1:
        keep.append(len(times) - 1)
    return np.array(keep)


def trajectory_record(symbols: list[str], times: np.ndarray, positions: np.ndarray) -> dict:
    """The player's data: every FRAME_EVERY_FS femtoseconds, positions to 1e-3 angstrom."""
    keep = every(times, FRAME_EVERY_FS)
    return {
        "symbols": symbols,
        "time_fs": [round(float(t), 3) for t in times[keep]],
        "positions_angstrom": [
            [[round(float(x), 3) for x in atom] for atom in positions[k]] for k in keep
        ],
    }


def energy_summary(log: dict[str, np.ndarray]) -> dict[str, float]:
    """The numbers the captions quote."""
    total = log["total_eV"]
    time = log["time_fs"]
    return {
        "steps": int(log["step"][-1]),
        "dt_fs": float(time[1] - time[0]),
        "duration_fs": float(time[-1]),
        "initial_temperature_k": float(log["temperature_K"][0]),
        "mean_temperature_k": float(np.mean(log["temperature_K"])),
        "total_range_mev": float((total.max() - total.min()) * 1000.0),
        "total_drift_mev": float((total[-1] - total[0]) * 1000.0),
        "kinetic_mean_mev": float(np.mean(log["kinetic_eV"]) * 1000.0),
    }


def _nice_step(span: float) -> float:
    raw = span / 4.0
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)


def energy_svg(log: dict[str, np.ndarray]) -> str:
    """Kinetic, potential and total energy in meV, all relative to the initial potential energy."""
    keep = every(log["time_fs"], PLOT_EVERY_FS)
    time = log["time_fs"][keep]
    base = log["potential_eV"][0]
    curves = {
        "en-kin": log["kinetic_eV"][keep] * 1000.0,
        "en-pot": (log["potential_eV"][keep] - base) * 1000.0,
        "en-tot": (log["total_eV"][keep] - base) * 1000.0,
    }
    top_value = max(float(c.max()) for c in curves.values())
    step = _nice_step(top_value)
    y_max = step * math.ceil(top_value / step)
    t_max = float(time[-1])
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    def x(t: float) -> float:
        return LEFT + plot_w * t / t_max

    def y(v: float) -> float:
        return TOP + plot_h * (1.0 - v / y_max)

    s = energy_summary(log)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-labelledby="energy-title" data-steps="{s["steps"]}" data-dt-fs="{s["dt_fs"]:g}" '
        f'data-duration-fs="{s["duration_fs"]:g}" '
        f'data-initial-temperature-k="{s["initial_temperature_k"]:.0f}" '
        f'data-mean-temperature-k="{s["mean_temperature_k"]:.0f}" '
        f'data-total-range-mev="{s["total_range_mev"]:.1f}" '
        f'data-total-drift-mev="{s["total_drift_mev"]:.1f}" '
        f'data-kinetic-mean-mev="{s["kinetic_mean_mev"]:.0f}">',
        f'<title id="energy-title">Kinetic, potential and total energy over {s["duration_fs"]:g} fs of '
        f"NVE dynamics, in meV relative to the initial potential energy: the kinetic and potential "
        f"energies exchange while the total stays within {s['total_range_mev']:.1f} meV</title>",
    ]
    tick = 0.0
    while tick <= y_max + 1e-9:
        out.append(f'<line class="en-grid" x1="{LEFT}" y1="{y(tick):.1f}" x2="{WIDTH - RIGHT}" y2="{y(tick):.1f}"/>')
        out.append(f'<text class="en-label" x="{LEFT - 8}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:g}</text>')
        tick += step
    t_step = _nice_step(t_max) if t_max > 0 else 1.0
    t = 0.0
    while t <= t_max + 1e-9:
        out.append(f'<text class="en-label" x="{x(t):.1f}" y="{HEIGHT - BOTTOM + 20}" text-anchor="middle">{t:g}</text>')
        t += t_step
    bottom = y(0.0)
    out += [
        f'<line class="en-axis" x1="{LEFT}" y1="{bottom:.1f}" x2="{WIDTH - RIGHT}" y2="{bottom:.1f}"/>',
        f'<line class="en-axis" x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{bottom:.1f}"/>',
        f'<text class="en-label" x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 10}" text-anchor="middle">time (fs)</text>',
        f'<text class="en-label" transform="translate(16 {TOP + plot_h / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">energy (meV)</text>',
    ]
    for css, values in curves.items():
        points = " ".join(f"{x(float(tt)):.1f},{y(float(v)):.1f}" for tt, v in zip(time, values))
        out.append(f'<polyline class="en-line {css}" points="{points}"/>')
    x0 = LEFT
    for css, label in LEGEND:
        out.append(f'<line class="{css}" x1="{x0}" y1="18" x2="{x0 + 24}" y2="18"/>')
        out.append(f'<text class="en-label" x="{x0 + 30}" y="22">{label}</text>')
        x0 += 40 + 9 * len(label)
    out.append("</svg>")
    return "\n".join(out)


def splice(page: str, svg: str) -> str:
    """Replace what is between the two markers of the page by the figure."""
    if page.count(BEGIN) != 1 or page.count(END) != 1:
        raise ValueError(f"the page must contain {BEGIN} and {END} once each")
    head, rest = page.split(BEGIN)
    _, tail = rest.split(END)
    return f"{head}{BEGIN}\n{svg}\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--trajectory", default="ethanol_traj.xyz")
    parser.add_argument("--log", default="ethanol_md.log")
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)

    symbols, times, positions = read_trajectory(args.run_dir / args.trajectory)
    log = read_log(args.run_dir / args.log)
    record = trajectory_record(symbols, times, positions)
    (args.docs / "trajectory.json").write_text(
        json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    index = args.docs / "index.html"
    index.write_text(splice(index.read_text(encoding="utf-8"), energy_svg(log)), encoding="utf-8", newline="\n")
    summary = energy_summary(log)
    print(json.dumps({k: round(v, 2) for k, v in summary.items()}, indent=1))
    print(f"wrote {args.docs / 'trajectory.json'} ({len(record['time_fs'])} frames) and the figure in {index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
