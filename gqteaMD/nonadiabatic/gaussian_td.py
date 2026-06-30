"""Gaussian TD-DFT excited-state provider for surface hopping.

This backend runs a Gaussian time-dependent DFT (TD-DFT) single point with forces
on the active electronic root and parses the ground-state SCF energy, the
vertical excitation energies, and the active-state gradient into an
:class:`~gqteaMD.nonadiabatic.base.ElectronicResult`. The Gaussian execution
machinery (command resolution, isolated scratch directory, input rendering) is
reused from :class:`~gqteaMD.forces.gaussian.GaussianForceProvider`.

Known limitation (see the project plan): Gaussian does not emit the
configuration-interaction time-overlaps or state-to-state nonadiabatic coupling
vectors that the amplitude propagators consume. Pairing this provider with a
propagator therefore requires an external wavefunction-overlap step, which is not
yet wired in; :meth:`compute_electronic` returns energies and the active-state
gradient with ``nac_vectors=None`` and raises a clear error from the propagator
until that hook is supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.core.units import HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, HARTREE_TO_EV
from gqteaMD.forces.gaussian import GaussianForceProvider, _parse_energy_hartree, _parse_forces_hartree_bohr
from gqteaMD.nonadiabatic.base import BaseElectronicProvider, ElectronicResult

EXCITED_STATE_RE = re.compile(r"Excited State\s+(\d+):\s+\S+\s+([-+]?\d+\.\d+)\s+eV")


def parse_gaussian_td_output(path_or_text: str | Path, total_states: int | None = None) -> ElectronicResult:
    """Parse Gaussian TD-DFT energies and the active-state gradient.

    ``path_or_text`` may be a path to a Gaussian log or the log text itself.
    Returns an :class:`ElectronicResult` whose ``energies`` are absolute state
    energies in eV (ground state first, then excited states ordered by Gaussian's
    state index) and whose ``forces`` are the parsed active-root gradient.
    """
    text = path_or_text if isinstance(path_or_text, str) and "\n" in path_or_text else Path(path_or_text).read_text(
        encoding="utf-8", errors="replace"
    )

    ground_energy_ev = _parse_energy_hartree(text) * HARTREE_TO_EV
    excitations = sorted((int(index), float(energy)) for index, energy in EXCITED_STATE_RE.findall(text))
    energies = [ground_energy_ev] + [ground_energy_ev + excitation for _index, excitation in excitations]
    if total_states is not None and len(energies) < total_states:
        raise ValueError(
            f"Gaussian TD output reported {len(energies)} states but {total_states} were requested. "
            "Increase NStates in the route or lower n_states."
        )

    forces = _parse_forces_hartree_bohr(text) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    return ElectronicResult(
        energies=np.array(energies, dtype=float),
        forces=forces,
        active_state=0,
        nac_vectors=None,
        eigenvectors=None,
        metadata={"provider": "gaussian_td"},
    )


@dataclass
class GaussianExcitedStateProvider(BaseElectronicProvider):
    """Electronic provider backed by Gaussian TD-DFT single-point gradients."""

    route: str
    charge: int
    multiplicity: int
    workdir: Path
    n_states: int
    command: str = "g16"
    nproc: int | None = None
    memory: str | None = None
    chk: str | None = None
    last_result: ElectronicResult | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Validate the requested number of states and the work directory."""
        self.workdir = Path(self.workdir)
        if self.n_states < 2:
            raise ValueError("Surface hopping needs at least two electronic states (ground + one excited)")

    def _td_route(self, active_state: int) -> str:
        """Build the Gaussian route requesting TD states and the active root gradient."""
        n_excited = self.n_states - 1
        td = f"TD(NStates={n_excited}"
        if active_state > 0:
            td += f",Root={active_state}"
        td += ")"
        return f"{self.route.rstrip()} {td}"

    def compute_electronic(self, system: System, state: State) -> ElectronicResult:
        """Run Gaussian TD-DFT for the active root and parse the excited states."""
        active_state = int(state.active_state)
        runner = GaussianForceProvider(
            route=self._td_route(active_state),
            charge=self.charge,
            multiplicity=self.multiplicity,
            workdir=self.workdir,
            command=self.command,
            nproc=self.nproc,
            memory=self.memory,
            chk=self.chk,
        )
        command = runner._resolve_command()
        runner._validate_memory_for_command(command)
        stem = f"step_{state.step:06d}_s{active_state}"
        input_path = self.workdir / f"{stem}.gjf"
        output_path = self.workdir / f"{stem}.log"
        input_path.write_text(runner._render_input(system, state), encoding="utf-8")
        completed = runner._run_gaussian(command, input_path, output_path)
        if completed.returncode != 0:
            raise RuntimeError(f"Gaussian TD-DFT command failed with exit code {completed.returncode}: {output_path}")

        result = parse_gaussian_td_output(output_path, total_states=self.n_states)
        return ElectronicResult(
            energies=result.energies,
            forces=result.forces,
            active_state=active_state,
            nac_vectors=result.nac_vectors,
            eigenvectors=result.eigenvectors,
            metadata={**result.metadata, "source": str(output_path)},
        )
