"""Gaussian force-provider integration and output parsing."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, HARTREE_TO_EV
from gqteaMD.forces.base import ForceResult


SCF_DONE_RE = re.compile(r"SCF Done:\s+E\([^)]+\)\s+=\s+([-+]?\d+\.\d+)")
GUESS_KEYWORD_RE = re.compile(r"\bguess\b", re.IGNORECASE)


@dataclass
class GaussianForceProvider:
    """Force provider that runs Gaussian single-point force calculations."""

    route: str
    charge: int
    multiplicity: int
    workdir: Path
    command: str = "g16"
    nproc: int | None = None
    memory: str | None = None
    chk: str | None = None
    # Start each SCF from the previous step's converged orbitals (Guess=Read), which cuts
    # SCF cycles in MD, where the geometry changes little between steps.
    reuse_guess: bool = True
    _previous_chk: Path | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Create the work directory and validate Gaussian options."""
        self.workdir = Path(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        if self.nproc is not None and self.nproc <= 0:
            raise ValueError("Gaussian nproc must be a positive integer")
        self.memory = (self.memory or "").strip() or None
        self.chk = (self.chk or "").strip() or None

    def compute(self, system: System, state: State) -> ForceResult:
        """Write one Gaussian input, run it, and parse the resulting forces."""
        command = self._resolve_command()
        stem = f"step_{state.step:06d}"
        input_path = self.workdir / f"{stem}.gjf"
        output_path = self.workdir / f"{stem}.log"

        input_path.write_text(self._render_input(system, state), encoding="utf-8")
        completed = self._run_gaussian(command, input_path, output_path)
        if completed.returncode != 0:
            raise RuntimeError(f"Gaussian command failed with exit code {completed.returncode}: {output_path}")

        result = parse_gaussian_output(output_path)
        # Only a checkpoint this run has just written successfully seeds the next guess, so a
        # first step (or a restart) never reads a stale checkpoint left in the work directory.
        checkpoint = self._checkpoint_path(state)
        self._previous_chk = checkpoint if self.reuse_guess and checkpoint.exists() else None
        return result

    def _checkpoint_path(self, state: State) -> Path:
        """Return this step's checkpoint: the configured `chk`, or one file per step."""
        if self.chk is not None:
            return _resolve_link0_path(self.workdir, self.chk)
        return self.workdir / f"step_{state.step:06d}.chk"

    def _guess_lines(self, checkpoint: Path, route: str) -> tuple[list[str], str]:
        """Return the extra Link 0 lines and the route that read the previous orbitals."""
        if not self.reuse_guess or self._previous_chk is None or GUESS_KEYWORD_RE.search(route):
            return [], route
        link0 = []
        if self._previous_chk.resolve() != checkpoint.resolve():
            link0.append(f"%OldChk={_gaussian_link0_path(self._previous_chk)}")
        return link0, route.rstrip() + " Guess=Read"

    def _run_gaussian(self, command: str, input_path: Path, output_path: Path) -> subprocess.CompletedProcess[str]:
        """Run Gaussian with an isolated scratch directory for this step."""
        scratch_prefix = f"{input_path.stem}_scratch_"
        with tempfile.TemporaryDirectory(
            dir=self.workdir,
            prefix=scratch_prefix,
            ignore_cleanup_errors=True,
        ) as scratch_dir:
            env = os.environ.copy()
            env["GAUSS_SCRDIR"] = str(Path(scratch_dir).resolve())
            with output_path.open("w", encoding="utf-8") as output:
                return subprocess.run(
                    [command, input_path.name],
                    cwd=self.workdir,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                    env=env,
                )

    def _resolve_command(self) -> str:
        """Resolve the configured Gaussian command to an executable path."""
        command_path = Path(self.command)
        if command_path.parent != Path(".") or command_path.is_absolute():
            if not command_path.exists():
                raise FileNotFoundError(
                    f"Gaussian command not found: {self.command}. "
                    "Check the command path in the TOML file, or use --gaussian-home with the folder "
                    "that contains g16 or g09, for example /usr/local/g16."
                )
            return str(command_path)

        resolved = shutil.which(self.command)
        if resolved is None:
            raise FileNotFoundError(
                f"Gaussian command not found on PATH: {self.command}. "
                "Source your Gaussian profile (for example g16.profile) so the command is on PATH, "
                "use a full path such as /usr/local/g16/g16, or run with --gaussian-home /usr/local/g16."
            )
        return resolved

    def _render_input(self, system: System, state: State) -> str:
        """Render the Gaussian input text for the current MD state."""
        route = self.route
        if "force" not in route.lower():
            route = route.rstrip() + " Force"
        if "nosymm" not in route.lower() and "symmetry=none" not in route.lower():
            route = route.rstrip() + " NoSymm"

        chk_path = self._checkpoint_path(state)
        guess_link0, route = self._guess_lines(chk_path, route)
        lines = [f"%chk={_gaussian_link0_path(chk_path)}", *guess_link0]
        if self.memory is not None:
            lines.append(f"%Mem={self.memory}")
        if self.nproc is not None:
            lines.append(f"%nprocshared={self.nproc}")
        lines.extend(
            [
                route,
                "",
                f"gqteaMD step {state.step}",
                "",
                f"{self.charge} {self.multiplicity}",
            ]
        )
        positions = _gaussian_positions(system, state)
        for symbol, xyz in zip(system.symbols, positions, strict=True):
            lines.append(f"{symbol:>2s} {xyz[0]:16.8f} {xyz[1]:16.8f} {xyz[2]:16.8f}")
        lines.extend(["", ""])
        return "\n".join(lines)


def _gaussian_positions(system: System, state: State) -> np.ndarray:
    """Return coordinates suitable for nonperiodic Gaussian calculations."""
    # Gaussian does not know about this MD cell, so write continuous molecular
    # coordinates rather than the wrapped positions stored for periodic MD.
    return state.unwrapped_positions(system.cell)


def _gaussian_link0_path(path: Path) -> str:
    """Format a path for Gaussian Link 0 directives."""
    return str(path.resolve())


def _resolve_link0_path(workdir: Path, value: str) -> Path:
    """Resolve a Link 0 file path relative to the Gaussian work directory."""
    path = Path(value)
    if path.is_absolute():
        return path
    return workdir / path


def parse_gaussian_output(path: str | Path) -> ForceResult:
    """Parse Gaussian energy and force tables into a ForceResult."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    energy_hartree = _parse_energy_hartree(text)
    forces_hartree_bohr = _parse_forces_hartree_bohr(text)
    return ForceResult(
        energy=energy_hartree * HARTREE_TO_EV,
        forces=forces_hartree_bohr * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
        metadata={"provider": "gaussian", "source": str(path)},
    )


def _parse_energy_hartree(text: str) -> float:
    """Extract the last SCF energy from Gaussian output text."""
    matches = SCF_DONE_RE.findall(text)
    if not matches:
        raise ValueError("Could not find Gaussian SCF energy in output")
    return float(matches[-1])


def _parse_forces_hartree_bohr(text: str) -> np.ndarray:
    """Extract the last Cartesian force block from Gaussian output text."""
    lines = text.splitlines()
    blocks: list[np.ndarray] = []
    for index, line in enumerate(lines):
        if "Forces (Hartrees/Bohr)" not in line:
            continue
        values: list[list[float]] = []
        cursor = index + 3
        while cursor < len(lines):
            row = lines[cursor].strip()
            if not row or row.startswith("-"):
                if values:
                    break
                cursor += 1
                continue
            parts = row.split()
            if len(parts) >= 5 and parts[0].lstrip("-").isdigit() and parts[1].lstrip("-").isdigit():
                values.append([float(parts[2]), float(parts[3]), float(parts[4])])
            elif values:
                break
            cursor += 1
        if values:
            blocks.append(np.array(values, dtype=float))

    if not blocks:
        raise ValueError("Could not find Gaussian force table in output")
    return blocks[-1]
