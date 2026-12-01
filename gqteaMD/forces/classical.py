"""Classical harmonic bond, harmonic angle and Lennard-Jones force provider."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.forces.base import ForceResult
from gqteaMD.forces.geometry import harmonic_angles, harmonic_bonds
from gqteaMD.forces.neighbors import VerletList
from gqteaMD.forces.nonbonded import pair_keys
from gqteaMD.forces.pair_kernels import lennard_jones_12_6, lj_tail_correction, pair_displacements, reduce_pairs


@dataclass(frozen=True)
class HarmonicBond:
    """Parameters for one harmonic bond interaction."""

    atom_i: int
    atom_j: int
    k_ev_per_angstrom2: float
    r0_angstrom: float


@dataclass(frozen=True)
class HarmonicAngle:
    """One harmonic angle i-j-k, j the center: 1/2 k (theta - theta0)^2."""

    atom_i: int
    atom_j: int
    atom_k: int
    k_ev_per_rad2: float
    theta0_rad: float


@dataclass(frozen=True, eq=False)
class ClassicalTopology:
    """Bonded terms in internal units and nonbonded pair keys, built on the first force call."""

    bonds: tuple[tuple[int, int], ...]
    bond_k: np.ndarray
    bond_r0: np.ndarray
    angles: tuple[tuple[int, int, int], ...]
    angle_k: np.ndarray
    angle_theta0: np.ndarray
    excluded_keys: np.ndarray
    one_four_keys: np.ndarray


@dataclass(frozen=True)
class LennardJonesType:
    """Lennard-Jones epsilon and sigma for one atom type."""

    epsilon_ev: float
    sigma_angstrom: float


class ClassicalForceProvider:
    """Harmonic bonds and angles plus Lennard-Jones nonbonded interactions."""

    def __init__(
        self,
        atom_types: list[str],
        bonds: list[HarmonicBond] | None = None,
        lennard_jones: dict[str, LennardJonesType] | None = None,
        cutoff_angstrom: float | None = None,
        exclude_bonded: bool = True,
        use_neighbor_list: bool = True,
        neighbor_skin_angstrom: float = 2.0,
        tail_correction: bool = False,
        angles: list[HarmonicAngle] | None = None,
    ):
        """Store force-field parameters, check them, and set up the nonbonded pair tables."""
        self.atom_types = list(atom_types)
        self.bonds = list(bonds or [])
        self.lennard_jones = dict(lennard_jones or {})
        self.cutoff_angstrom = None if cutoff_angstrom is None else float(cutoff_angstrom)
        self.exclude_bonded = bool(exclude_bonded)
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_skin_angstrom = float(neighbor_skin_angstrom)
        self.tail_correction = bool(tail_correction)
        self.angles = list(angles or [])
        self._topology: ClassicalTopology | None = None
        self._bond_index = np.empty((0, 2), dtype=int)
        self._angle_index = np.empty((0, 3), dtype=int)

        if self.cutoff_angstrom is not None and self.cutoff_angstrom <= 0:
            raise ValueError("Classical cutoff_angstrom must be positive")
        if self.tail_correction and self.cutoff_angstrom is None:
            raise ValueError("Classical tail_correction requires cutoff_angstrom")
        if self.neighbor_skin_angstrom < 0.0:
            raise ValueError("Classical neighbor_skin_angstrom must be non-negative")
        for angle in self.angles:
            if len({angle.atom_i, angle.atom_j, angle.atom_k}) < 3:
                raise ValueError("Classical angle atoms must be distinct")
            if angle.k_ev_per_rad2 < 0:
                raise ValueError("Classical angle force constants must be non-negative")
            if not 0.0 < angle.theta0_rad <= math.pi:
                raise ValueError("Classical angle theta0 must be within (0, 180] degrees")
        for params in self.lennard_jones.values():
            if params.epsilon_ev < 0:
                raise ValueError("Classical Lennard-Jones epsilon values must be non-negative")
            if params.sigma_angstrom <= 0:
                raise ValueError("Classical Lennard-Jones sigma values must be positive")

        # per-atom LJ tables; atoms of a type without LJ parameters take no part
        self._has_lj = np.array([t in self.lennard_jones for t in self.atom_types], dtype=bool)
        self._epsilon = np.array([self.lennard_jones[t].epsilon_ev if t in self.lennard_jones else 0.0
                                  for t in self.atom_types])
        self._sigma = np.array([self.lennard_jones[t].sigma_angstrom if t in self.lennard_jones else 1.0
                                for t in self.atom_types])
        lj_types = sorted({t for t in self.atom_types if t in self.lennard_jones})
        self._tail_counts = np.array([self.atom_types.count(t) for t in lj_types], dtype=float)
        type_epsilon = np.array([self.lennard_jones[t].epsilon_ev for t in lj_types])
        type_sigma = np.array([self.lennard_jones[t].sigma_angstrom for t in lj_types])
        self._tail_epsilon = np.sqrt(np.outer(type_epsilon, type_epsilon))
        self._tail_sigma = 0.5 * np.add.outer(type_sigma, type_sigma)
        self._neighbor_list = (
            VerletList(self.cutoff_angstrom, self.neighbor_skin_angstrom)
            if self.use_neighbor_list and self.cutoff_angstrom is not None
            else None
        )

    @property
    def topology(self) -> ClassicalTopology | None:
        """The topology, or None before the first force call."""
        return self._topology

    def compute(self, system: System, state: State) -> ForceResult:
        """Compute classical bonded and nonbonded forces for a state."""
        if len(self.atom_types) != system.natoms:
            raise ValueError("Classical atom_types length must match the number of atoms")
        system.cell.check_cutoff(self.cutoff_angstrom, "The classical cutoff_angstrom")

        topology = self._ensure_topology(system, state)

        bond_energy, forces, virial = harmonic_bonds(
            system.cell, state.positions, self._bond_index[:, 0], self._bond_index[:, 1],
            topology.bond_k, topology.bond_r0,
        )
        angle_energy, angle_forces, angle_virial = harmonic_angles(
            system.cell, state.positions, self._angle_index[:, 0], self._angle_index[:, 1],
            self._angle_index[:, 2], topology.angle_k, topology.angle_theta0,
        )
        forces += angle_forces
        virial += angle_virial
        lj_energy = self._compute_lennard_jones(system, state, forces, virial)
        tail_energy = 0.0
        if self.tail_correction:
            volume = system.cell.volume
            tail_energy, tail_pressure = lj_tail_correction(
                self._tail_counts, self._tail_epsilon, self._tail_sigma, self.cutoff_angstrom, volume
            )
            virial += tail_pressure * volume * np.eye(3)
        energy = bond_energy + angle_energy + lj_energy + tail_energy
        return ForceResult(
            energy=energy,
            forces=forces,
            metadata={
                "provider": "classical",
                "bond_energy": bond_energy,
                "angle_energy": angle_energy,
                "bond_count": len(topology.bonds),
                "angle_count": len(topology.angles),
                "lennard_jones_energy": lj_energy,
                "tail_energy": tail_energy,
                "use_neighbor_list": self.use_neighbor_list,
                "neighbor_skin_angstrom": self.neighbor_skin_angstrom,
                "neighbor_pair_count": self._neighbor_pair_count(system),
                "neighbor_list_rebuilds": 0 if self._neighbor_list is None else self._neighbor_list.rebuilds,
            },
            virial=virial,
        )

    def molecule_bonds(self) -> list[tuple[int, int]]:
        """The bonded atom pairs, which define the molecules for the molecular pressure."""
        if self._topology is not None:
            return list(self._topology.bonds)
        return [(bond.atom_i, bond.atom_j) for bond in self.bonds]

    def _neighbor_pair_count(self, system: System) -> int:
        """Return the current number of candidate nonbonded pairs."""
        if self._neighbor_list is not None and self._neighbor_list.rebuilds > 0:
            return self._neighbor_list.pair_count
        return system.natoms * (system.natoms - 1) // 2

    def _ensure_topology(self, system: System, state: State) -> ClassicalTopology:
        """Build the topology and its index arrays once, on first use."""
        if self._topology is None:
            self._topology = self._build_topology(system, state)
            self._bond_index = np.array(self._topology.bonds, dtype=int).reshape(-1, 2)
            self._angle_index = np.array(self._topology.angles, dtype=int).reshape(-1, 3)
        return self._topology

    def _build_topology(self, system: System, state: State) -> ClassicalTopology:
        """Check the explicit bonds and angles and collect them, with the nonbonded exclusions."""
        natoms = system.natoms
        for bond in self.bonds:
            _validate_atom_index(bond.atom_i, natoms)
            _validate_atom_index(bond.atom_j, natoms)
            if bond.atom_i == bond.atom_j:
                raise ValueError("Classical bond cannot connect an atom to itself")
            if bond.k_ev_per_angstrom2 < 0:
                raise ValueError("Classical bond force constants must be non-negative")
            if bond.r0_angstrom <= 0:
                raise ValueError("Classical bond equilibrium distances must be positive")
        for angle in self.angles:
            for atom in (angle.atom_i, angle.atom_j, angle.atom_k):
                _validate_atom_index(atom, natoms)
        bonds = tuple((bond.atom_i, bond.atom_j) for bond in self.bonds)
        excluded = pair_keys(bonds, natoms) if self.exclude_bonded else np.array([], dtype=np.int64)
        return ClassicalTopology(
            bonds=bonds,
            bond_k=np.array([bond.k_ev_per_angstrom2 for bond in self.bonds], dtype=float),
            bond_r0=np.array([bond.r0_angstrom for bond in self.bonds], dtype=float),
            angles=tuple((angle.atom_i, angle.atom_j, angle.atom_k) for angle in self.angles),
            angle_k=np.array([angle.k_ev_per_rad2 for angle in self.angles], dtype=float),
            angle_theta0=np.array([angle.theta0_rad for angle in self.angles], dtype=float),
            excluded_keys=excluded,
            one_four_keys=np.array([], dtype=np.int64),
        )

    def _compute_lennard_jones(self, system: System, state: State, forces: np.ndarray,
                               virial: np.ndarray | None = None) -> float:
        """Accumulate Lennard-Jones nonbonded energy and forces (vectorized over pairs)."""
        natoms = system.natoms
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(natoms, k=1)
        keep = self._has_lj[i] & self._has_lj[j]
        excluded_keys = self._ensure_topology(system, state).excluded_keys
        if excluded_keys.size:
            keep &= ~np.isin(i.astype(np.int64) * natoms + j, excluded_keys)
        i, j = i[keep], j[keep]
        d = pair_displacements(system.cell, state.positions, i, j)
        distance2 = np.einsum("pk,pk->p", d, d)
        if np.any(distance2 == 0.0):
            raise ValueError("Classical Lennard-Jones pair has zero atom-atom distance")
        if self.cutoff_angstrom is not None:
            inside = distance2 <= self.cutoff_angstrom**2
            i, j, d = i[inside], j[inside], d[inside]
        epsilon = np.sqrt(self._epsilon[i] * self._epsilon[j])
        sigma = 0.5 * (self._sigma[i] + self._sigma[j])
        pair_energy, pair_force = lennard_jones_12_6(d, epsilon, sigma)
        energy, pair_forces, pair_virial = reduce_pairs(natoms, i, j, d, pair_energy, pair_force)
        forces += pair_forces
        if virial is not None:
            virial += pair_virial
        return energy


def _validate_atom_index(index: int, natoms: int) -> None:
    """Raise a clear error when a force-field atom index is invalid."""
    if index < 0 or index >= natoms:
        raise ValueError(f"Classical atom index out of range: {index}")
