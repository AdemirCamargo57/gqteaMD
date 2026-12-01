"""Classical harmonic bond, harmonic angle and Lennard-Jones force provider."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from gqteaMD.core.state import State, System
from gqteaMD.forces.base import ForceResult
from gqteaMD.forces.classical_types import MISSING_DIHEDRAL_POLICIES, ClassicalTypeTables  # noqa: F401 (re-exported)
from gqteaMD.forces.geometry import harmonic_angles, harmonic_bonds, periodic_torsions
from gqteaMD.forces.neighbors import VerletList
from gqteaMD.forces.nonbonded import (
    COULOMB_METHODS,
    NONBONDED_EXCLUSION_POLICIES,
    NonbondedPairs,
    coulomb_energy,
    excluded_pairs,
    one_four_pairs,
    pair_keys,
    select_pairs,
)
from gqteaMD.forces.pair_kernels import lennard_jones_12_6, lj_tail_correction, reduce_pairs
from gqteaMD.forces.topology import (
    detect_bonds,
    generate_angles,
    generate_inversions,
    generate_torsions,
    normalize_pair,
)

COMBINING_RULES = {"lorentz-berthelot", "geometric"}
LJ_CUTOFF_MODES = {"plain", "shift"}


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
    dihedrals: tuple[tuple[int, int, int, int], ...] = ()
    impropers: tuple[tuple[int, int, int, int], ...] = ()
    dihedral_rows: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=int))
    dihedral_k: np.ndarray = field(default_factory=lambda: np.empty(0))
    dihedral_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    dihedral_phase: np.ndarray = field(default_factory=lambda: np.empty(0))
    improper_rows: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=int))
    improper_k: np.ndarray = field(default_factory=lambda: np.empty(0))
    improper_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    improper_phase: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True)
class LennardJonesType:
    """Lennard-Jones epsilon and sigma for one atom type."""

    epsilon_ev: float
    sigma_angstrom: float


class ClassicalForceProvider:
    """Harmonic bonds and angles plus Lennard-Jones and Coulomb nonbonded interactions.

    Two modes, chosen by ``nonbonded_exclusions``. ``None`` is the legacy mode: ``exclude_bonded``
    drops the 1-2 pairs (or nothing), every other pair is a full LJ pair, no 1-4 scaling. A policy
    name (``none``, ``exclude_12``, ``exclude_12_13``) is the force-field mode: pairs are excluded
    by that policy over the whole bond graph (``exclude_bonded`` is ignored), and the 1-4 pairs
    (ends of a torsion) count ``lj_14_scale`` and ``electrostatic_14_scale`` times. Electrostatics
    (plain 1/r or damped shifted force) is on exactly when ``charges`` is given. Charges with
    ``nonbonded_exclusions=None`` use the legacy exclusions (1-2 only), so the 1-3 Coulomb pairs
    count; the TOML path (``build_classical_provider``) always pairs charges with force-field mode.
    LJ pair sigma follows ``combining_rule``; pair epsilon is always the geometric mean.
    ``lj_cutoff_mode="shift"`` subtracts the LJ energy at the cutoff from every pair inside it, so the
    energy is continuous there; the forces are the plain ones.

    Bonds are the explicit ``bonds``, then ``bond_pairs`` or, with ``detect_bonds``, the pairs found
    from covalent radii at the first force call; the latter take their parameters from
    ``type_tables``, which also gives every angle of the bond graph when it has ``angle_types``.
    """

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
        charges: list[float] | None = None,
        coulomb: str = "plain",
        dsf_alpha_per_angstrom: float = 0.2,
        combining_rule: str = "lorentz-berthelot",
        nonbonded_exclusions: str | None = None,
        lj_14_scale: float = 0.5,
        electrostatic_14_scale: float = 0.5,
        bond_pairs: list[tuple[int, int]] | None = None,
        detect_bonds: bool = False,
        bond_detection_scale: float = 1.2,
        type_tables: ClassicalTypeTables | None = None,
        lj_cutoff_mode: str = "plain",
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
        self.charges = None if charges is None else np.array(charges, dtype=float)
        self.electrostatics = charges is not None
        self.coulomb = str(coulomb).strip().lower()
        self.dsf_alpha_per_angstrom = float(dsf_alpha_per_angstrom)
        self.combining_rule = str(combining_rule).strip().lower()
        self.nonbonded_exclusions = None if nonbonded_exclusions is None else str(nonbonded_exclusions).strip().lower()
        self.lj_14_scale = float(lj_14_scale)
        self.electrostatic_14_scale = float(electrostatic_14_scale)
        self.bond_pairs = [(int(i), int(j)) for i, j in (bond_pairs or [])]
        self.detect_bonds = bool(detect_bonds)
        self.bond_detection_scale = float(bond_detection_scale)
        self.type_tables = type_tables if type_tables is not None else ClassicalTypeTables()
        self.lj_cutoff_mode = str(lj_cutoff_mode).strip().lower()
        self._topology: ClassicalTopology | None = None
        self._bond_index = np.empty((0, 2), dtype=int)
        self._angle_index = np.empty((0, 3), dtype=int)
        self._dihedral_index = np.empty((0, 4), dtype=int)
        self._improper_index = np.empty((0, 4), dtype=int)

        if self.cutoff_angstrom is not None and self.cutoff_angstrom <= 0:
            raise ValueError("Classical cutoff_angstrom must be positive")
        if self.tail_correction and self.cutoff_angstrom is None:
            raise ValueError("Classical tail_correction requires cutoff_angstrom")
        if self.lj_cutoff_mode not in LJ_CUTOFF_MODES:
            raise ValueError(f"Classical lj_cutoff_mode must be one of {sorted(LJ_CUTOFF_MODES)}")
        if self.lj_cutoff_mode == "shift" and self.cutoff_angstrom is None:
            raise ValueError('Classical lj_cutoff_mode = "shift" requires cutoff_angstrom')
        if self.lj_cutoff_mode == "shift" and self.tail_correction:
            raise ValueError('Classical tail_correction cannot be combined with lj_cutoff_mode = "shift"')
        if self.neighbor_skin_angstrom < 0.0:
            raise ValueError("Classical neighbor_skin_angstrom must be non-negative")
        if self.coulomb not in COULOMB_METHODS:
            raise ValueError(f"Classical coulomb must be one of {sorted(COULOMB_METHODS)}")
        if self.coulomb == "dsf" and self.cutoff_angstrom is None:
            raise ValueError('Classical coulomb = "dsf" requires cutoff_angstrom')
        if self.dsf_alpha_per_angstrom < 0.0:
            raise ValueError("Classical dsf_alpha_per_angstrom must be non-negative")
        if self.combining_rule not in COMBINING_RULES:
            raise ValueError(f"Classical combining_rule must be one of {sorted(COMBINING_RULES)}")
        if self.nonbonded_exclusions is not None and self.nonbonded_exclusions not in NONBONDED_EXCLUSION_POLICIES:
            raise ValueError(f"Classical nonbonded_exclusions must be one of {sorted(NONBONDED_EXCLUSION_POLICIES)}")
        if self.lj_14_scale < 0.0:
            raise ValueError("Classical lj_14_scale must be non-negative")
        if self.electrostatic_14_scale < 0.0:
            raise ValueError("Classical electrostatic_14_scale must be non-negative")
        if self.bond_detection_scale <= 0.0:
            raise ValueError("Classical bond_detection_scale must be positive")
        if self.detect_bonds and (self.bonds or self.bond_pairs):
            raise ValueError("Classical detect_bonds cannot be combined with a bonds list")
        if self.angles and self.type_tables.angle_types is not None:
            raise ValueError("Classical angles and angle_types cannot be combined")
        for k, r0 in self.type_tables.bond_types.values():
            if k < 0:
                raise ValueError("Classical bond_types force constants must be non-negative")
            if r0 <= 0:
                raise ValueError("Classical bond_types r0 must be positive")
        for k, theta0 in (self.type_tables.angle_types or {}).values():
            if k < 0:
                raise ValueError("Classical angle_types force constants must be non-negative")
            if not 0.0 < theta0 <= math.pi:
                raise ValueError("Classical angle_types theta0 must be within (0, 180] degrees")
        if self.type_tables.missing_dihedrals not in MISSING_DIHEDRAL_POLICIES:
            raise ValueError('Classical missing_dihedrals must be "error" or "zero"')
        for table_name in ("dihedral_types", "improper_types"):
            _check_torsion_table(table_name, getattr(self.type_tables, table_name))
        if self.charges is not None and self.charges.shape != (len(self.atom_types),):
            raise ValueError("Classical charges length must match the number of atoms")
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
        self._tail_sigma = self._mix_sigma(type_sigma[:, None], type_sigma[None, :])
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
        dihedral_energy, dihedral_forces, dihedral_virial = periodic_torsions(
            system.cell, state.positions, *self._dihedral_index.T,
            topology.dihedral_k, topology.dihedral_n, topology.dihedral_phase, label="Classical",
        )
        improper_energy, improper_forces, improper_virial = periodic_torsions(
            system.cell, state.positions, *self._improper_index.T,
            topology.improper_k, topology.improper_n, topology.improper_phase, label="Classical",
        )
        forces += dihedral_forces + improper_forces
        virial += dihedral_virial + improper_virial
        pairs = self._nonbonded_pairs(system, state, topology)
        lj_energy = self._compute_lennard_jones(system, state, forces, virial, pairs)
        electrostatic_energy = 0.0
        if self.electrostatics:
            electrostatic_energy, coulomb_forces, coulomb_virial = coulomb_energy(
                system.natoms, pairs, self.charges, self.coulomb, self.dsf_alpha_per_angstrom, self.cutoff_angstrom
            )
            forces += coulomb_forces
            virial += coulomb_virial
        tail_energy = 0.0
        if self.tail_correction:
            volume = system.cell.volume
            tail_energy, tail_pressure = lj_tail_correction(
                self._tail_counts, self._tail_epsilon, self._tail_sigma, self.cutoff_angstrom, volume
            )
            virial += tail_pressure * volume * np.eye(3)
        energy = (bond_energy + angle_energy + dihedral_energy + improper_energy
                  + lj_energy + electrostatic_energy + tail_energy)
        return ForceResult(
            energy=energy,
            forces=forces,
            metadata={
                "provider": "classical",
                "bond_energy": bond_energy,
                "angle_energy": angle_energy,
                "bond_count": len(topology.bonds),
                "angle_count": len(topology.angles),
                "dihedral_energy": dihedral_energy,
                "improper_energy": improper_energy,
                "dihedral_count": len(topology.dihedrals),
                "improper_count": len(topology.impropers),
                "lennard_jones_energy": lj_energy,
                "electrostatic_energy": electrostatic_energy,
                "tail_energy": tail_energy,
                "coulomb": self.coulomb,
                "combining_rule": self.combining_rule,
                "lj_cutoff_mode": self.lj_cutoff_mode,
                "nonbonded_exclusions": "legacy" if self.nonbonded_exclusions is None else self.nonbonded_exclusions,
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
        if self.detect_bonds:
            raise ValueError("The classical topology is built on the first force call")
        return [(bond.atom_i, bond.atom_j) for bond in self.bonds] + self.bond_pairs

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
            self._dihedral_index = np.asarray(self._topology.dihedral_rows, dtype=int).reshape(-1, 4)
            self._improper_index = np.asarray(self._topology.improper_rows, dtype=int).reshape(-1, 4)
        return self._topology

    def _build_topology(self, system: System, state: State) -> ClassicalTopology:
        """Collect the bonds and angles (explicit, by type table, detected) and the nonbonded exclusions."""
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
        pairs = (detect_bonds(system, state, self.bond_detection_scale, label="Classical")
                 if self.detect_bonds else self.bond_pairs)
        seen = set()
        for bond in self.bonds:
            key = normalize_pair(bond.atom_i, bond.atom_j)
            if key in seen and self.nonbonded_exclusions is not None:
                raise ValueError(f"Classical bond {key[0]}-{key[1]} is listed twice")
            seen.add(key)
        pair_k, pair_r0 = [], []
        for i, j in pairs:
            _validate_atom_index(i, natoms)
            _validate_atom_index(j, natoms)
            if i == j:
                raise ValueError("Classical bond cannot connect an atom to itself")
            key = normalize_pair(i, j)
            if key in seen:
                raise ValueError(f"Classical bond {key[0]}-{key[1]} is listed twice")
            seen.add(key)
            entry = self.type_tables.bond(self.atom_types[i], self.atom_types[j])
            if entry is None:
                raise ValueError(f"Classical bond_types has no entry for {self.atom_types[i]}-{self.atom_types[j]} "
                                 f"(needed by atoms {i}-{j})")
            pair_k.append(entry[0])
            pair_r0.append(entry[1])
        bonds = tuple((bond.atom_i, bond.atom_j) for bond in self.bonds) + tuple(pairs)
        angle_atoms = [(angle.atom_i, angle.atom_j, angle.atom_k) for angle in self.angles]
        angle_k = [angle.k_ev_per_rad2 for angle in self.angles]
        angle_theta0 = [angle.theta0_rad for angle in self.angles]
        if self.type_tables.angle_types is not None:
            for i, j, k in generate_angles(natoms, list(bonds), label="Classical"):
                entry = self.type_tables.angle(self.atom_types[i], self.atom_types[j], self.atom_types[k])
                if entry is None:
                    raise ValueError(
                        f"Classical angle_types has no entry for {self.atom_types[i]}-{self.atom_types[j]}-"
                        f"{self.atom_types[k]} (needed by atoms {i}-{j}-{k})")
                angle_atoms.append((i, j, k))
                angle_k.append(entry[0])
                angle_theta0.append(entry[1])
        tables = self.type_tables
        dihedrals, improper_quads = [], []
        dihedral_terms, improper_terms = [], []
        if tables.dihedral_types is not None:
            for i, j, k, l in generate_torsions(natoms, list(bonds), label="Classical"):
                names = tuple(self.atom_types[a] for a in (i, j, k, l))
                terms = tables.dihedral(*names)
                if terms is None:
                    if tables.missing_dihedrals == "error":
                        raise ValueError(f"Classical dihedral_types has no entry for {'-'.join(names)} "
                                         f"(needed by atoms {i}-{j}-{k}-{l})")
                    continue
                dihedrals.append((i, j, k, l))
                dihedral_terms.extend(((i, j, k, l), term) for term in terms if term[0] != 0.0)
        if tables.improper_types is not None:
            for center, a, b, c in generate_inversions(natoms, list(bonds), label="Classical"):
                n1, n2, n3 = sorted((a, b, c), key=lambda atom: (self.atom_types[atom], atom))
                quad = (n1, n2, center, n3)
                terms = tables.improper(*(self.atom_types[atom] for atom in quad))
                if terms is None:
                    continue
                improper_quads.append(quad)
                improper_terms.extend((quad, term) for term in terms if term[0] != 0.0)
        if self.nonbonded_exclusions is None:
            excluded = pair_keys(bonds, natoms) if self.exclude_bonded else np.array([], dtype=np.int64)
            one_four = np.array([], dtype=np.int64)
        else:
            angle_triples = generate_angles(natoms, list(bonds), label="Classical")
            excluded = pair_keys(excluded_pairs(self.nonbonded_exclusions, bonds, angle_triples), natoms)
            one_four = pair_keys(one_four_pairs(generate_torsions(natoms, list(bonds), label="Classical")), natoms)
        return ClassicalTopology(
            bonds=bonds,
            bond_k=np.array([bond.k_ev_per_angstrom2 for bond in self.bonds] + pair_k, dtype=float),
            bond_r0=np.array([bond.r0_angstrom for bond in self.bonds] + pair_r0, dtype=float),
            angles=tuple(angle_atoms),
            angle_k=np.array(angle_k, dtype=float),
            angle_theta0=np.array(angle_theta0, dtype=float),
            excluded_keys=excluded,
            one_four_keys=one_four,
            dihedrals=tuple(dihedrals),
            impropers=tuple(improper_quads),
            dihedral_rows=np.array([quad for quad, _ in dihedral_terms], dtype=int).reshape(-1, 4),
            dihedral_k=np.array([term[0] for _, term in dihedral_terms], dtype=float),
            dihedral_n=np.array([term[1] for _, term in dihedral_terms], dtype=int),
            dihedral_phase=np.array([term[2] for _, term in dihedral_terms], dtype=float),
            improper_rows=np.array([quad for quad, _ in improper_terms], dtype=int).reshape(-1, 4),
            improper_k=np.array([term[0] for _, term in improper_terms], dtype=float),
            improper_n=np.array([term[1] for _, term in improper_terms], dtype=int),
            improper_phase=np.array([term[2] for _, term in improper_terms], dtype=float),
        )

    def _nonbonded_pairs(self, system: System, state: State, topology: ClassicalTopology) -> NonbondedPairs:
        """The candidate pairs within the cutoff that LJ or Coulomb counts, with their scales."""
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(system.natoms, k=1)
        legacy = self.nonbonded_exclusions is None
        return select_pairs(
            system.cell, state.positions, i, j,
            excluded_keys=topology.excluded_keys, one_four_keys=topology.one_four_keys,
            lj_14_scale=1.0 if legacy else self.lj_14_scale,
            coulomb_14_scale=1.0 if legacy else self.electrostatic_14_scale,
            electrostatics=self.electrostatics, cutoff=self.cutoff_angstrom, label="Classical",
            lj_atoms=self._has_lj,
        )

    def _mix_sigma(self, sigma_i: np.ndarray, sigma_j: np.ndarray) -> np.ndarray:
        """The pair sigma by the combining rule."""
        if self.combining_rule == "geometric":
            return np.sqrt(sigma_i * sigma_j)
        return 0.5 * (sigma_i + sigma_j)

    def _compute_lennard_jones(self, system: System, state: State, forces: np.ndarray,
                               virial: np.ndarray | None = None,
                               pairs: NonbondedPairs | None = None) -> float:
        """Accumulate Lennard-Jones nonbonded energy and forces (vectorized over pairs).

        Without ``pairs`` the pair selection is done here.
        """
        if pairs is None:
            pairs = self._nonbonded_pairs(system, state, self._ensure_topology(system, state))
        use = pairs.lj_scale != 0.0
        i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.lj_scale[use]
        epsilon = np.sqrt(self._epsilon[i] * self._epsilon[j])
        sigma = self._mix_sigma(self._sigma[i], self._sigma[j])
        pair_energy, pair_force = lennard_jones_12_6(d, epsilon, sigma)
        if self.lj_cutoff_mode == "shift":
            ratio6 = (sigma / self.cutoff_angstrom) ** 6
            pair_energy = pair_energy - 4.0 * epsilon * (ratio6 * ratio6 - ratio6)
        energy, pair_forces, pair_virial = reduce_pairs(
            system.natoms, i, j, d, scale * pair_energy, scale[:, None] * pair_force
        )
        forces += pair_forces
        if virial is not None:
            virial += pair_virial
        return energy


def _check_torsion_table(table_name: str, table) -> None:
    """Raise when a dihedral or improper table has a bad key, periodicity, k or phase."""
    for key, terms in (table or {}).items():
        if len(key) != 4:
            raise ValueError(f"Classical {table_name} keys must name four atom types")
        for k, n, phase in terms:
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 6:
                raise ValueError(f"Classical {table_name} periodicity n must be an integer from 1 to 6")
            if not (math.isfinite(k) and math.isfinite(phase)):
                raise ValueError(f"Classical {table_name} values must be finite numbers")


def _validate_atom_index(index: int, natoms: int) -> None:
    """Raise a clear error when a force-field atom index is invalid."""
    if index < 0 or index >= natoms:
        raise ValueError(f"Classical atom index out of range: {index}")
