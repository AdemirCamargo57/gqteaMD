"""Many-state electronic-structure interface used by surface hopping.

Surface hopping needs richer information than the single-surface
:class:`~gqteaMD.forces.base.ForceProvider` returns: the energies of *all*
electronic states, the gradient of the currently active state, and the couplings
between states (nonadiabatic coupling vectors and/or wavefunction time-overlap
matrices). :class:`ElectronicResult` carries that bundle, and
:class:`BaseElectronicProvider` adapts it to the existing ``ForceProvider``
protocol so the unchanged velocity-Verlet integrator can drive it: the active
state's energy and gradient flow through ``ForceResult`` while the full
``ElectronicResult`` rides along in ``metadata`` and is cached on the provider
for the surface hopper to read after each step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.forces.base import ForceResult


@dataclass(frozen=True)
class ElectronicResult:
    """All-state energies, the active-state gradient, and inter-state couplings.

    Attributes
    ----------
    energies:
        Adiabatic state energies in electronvolts, shape ``(nstates,)``.
    forces:
        Cartesian forces of the active state in eV/Angstrom, shape
        ``(natoms, 3)``.
    active_state:
        Index of the state whose gradient ``forces`` holds.
    nac_vectors:
        Optional nonadiabatic coupling vectors ``d_ij`` keyed by the ordered
        pair ``(i, j)`` with ``i < j``; each value has shape ``(natoms, 3)`` in
        units of 1/Angstrom. ``d_ji = -d_ij``. Needed by the NAC-vector
        propagator and by NAC-direction velocity rescaling.
    eigenvectors:
        Optional adiabatic eigenvector matrix ``U`` (columns are adiabatic
        states expressed in the model diabatic basis), shape
        ``(nstates, nstates)``. Used to build wavefunction time-overlap matrices
        for the local-diabatization propagator.
    metadata:
        Provider-specific extra information.
    """

    energies: np.ndarray
    forces: np.ndarray
    active_state: int
    nac_vectors: dict[tuple[int, int], np.ndarray] | None = None
    eigenvectors: np.ndarray | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        """Return the number of electronic states described by this result."""
        return int(np.asarray(self.energies).shape[0])

    def nac_vector(self, i: int, j: int) -> np.ndarray:
        """Return the coupling vector ``d_ij``, using antisymmetry for ``i > j``."""
        if self.nac_vectors is None:
            raise KeyError("This ElectronicResult carries no nonadiabatic coupling vectors")
        if i == j:
            raise KeyError("Nonadiabatic coupling vectors are only defined for i != j")
        if i < j:
            return self.nac_vectors[(i, j)]
        return -self.nac_vectors[(j, i)]


class BaseElectronicProvider:
    """Adapt a many-state electronic provider to the ``ForceProvider`` protocol.

    Subclasses implement :meth:`compute_electronic`; this base wraps it so the
    integrator can call :meth:`compute`. The most recent :class:`ElectronicResult`
    is cached on ``last_result`` for the surface hopper to consume.
    """

    last_result: ElectronicResult | None = None

    def compute_electronic(self, system: System, state: State) -> ElectronicResult:
        """Return the all-state electronic structure for ``state``."""
        raise NotImplementedError

    def compute(self, system: System, state: State) -> ForceResult:
        """Evaluate the active state's energy and forces and cache full result."""
        result = self.compute_electronic(system, state)
        self.last_result = result
        return ForceResult(
            energy=float(result.energies[result.active_state]),
            forces=result.forces,
            metadata={"electronic": result, **result.metadata},
        )
