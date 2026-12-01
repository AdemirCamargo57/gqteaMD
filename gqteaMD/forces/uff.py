"""Minimal Universal Force Field topology and force implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import acos, atan2, cos, log, radians, sin, sqrt

import numpy as np

from gqteaMD.core.molecules import Molecules
from gqteaMD.core.state import State, System
from gqteaMD.core.units import COULOMB_EV_ANGSTROM_PER_E2
from gqteaMD.forces.base import ForceResult
from gqteaMD.forces.neighbors import VerletList
from gqteaMD.forces.pair_kernels import (
    coulomb_dsf,
    coulomb_plain,
    lj_tail_correction,
    pair_displacements,
    reduce_pairs,
    uff_lennard_jones,
)
from gqteaMD.forces.uff_parameters import (
    COVALENT_RADII,
    KCAL_PER_MOL_TO_EV,
    UFFAtomParameters,
    get_uff_parameters,
)


UFF_BOND_ORDER_SCALE = 0.1332
MINIMUM_SIN_ANGLE = 1.0e-8
NONBONDED_EXCLUSION_POLICIES = {"none", "exclude_12", "exclude_12_13"}
LJ_CUTOFF_MODES = {"plain", "shift"}
COULOMB_METHODS = {"plain", "dsf"}


@dataclass(frozen=True)
class UFFTopology:
    """Detected and derived UFF topology for one system."""

    atom_types: list[str]
    bonds: list[tuple[int, int]]
    angles: list[tuple[int, int, int]]
    bond_orders: dict[tuple[int, int], float] = field(default_factory=dict)
    torsions: list[tuple[int, int, int, int]] = field(default_factory=list)
    inversions: list[tuple[int, int, int, int]] = field(default_factory=list)
    charges: list[float] | None = None
    bonded_pairs: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    angle_pairs: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    excluded_pairs: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    one_four_pairs: frozenset[tuple[int, int]] = field(default_factory=frozenset)


@dataclass(frozen=True)
class _NonbondedPairs:
    """Pairs within the cutoff that count for LJ or Coulomb: indices (i < j), minimum-image
    d = r_i - r_j, and the scale of each pair for each term (0 where that term skips it)."""

    i: np.ndarray
    j: np.ndarray
    d: np.ndarray
    lj_scale: np.ndarray
    coulomb_scale: np.ndarray


class UFFForceProvider:
    """First-milestone UFF provider: bond stretch, angle bend, and Lennard-Jones."""

    def __init__(
        self,
        bond_detection_scale: float = 1.2,
        cutoff_angstrom: float | None = None,
        atom_types: list[str] | None = None,
        bonds: list[tuple[int, int]] | None = None,
        bond_orders: dict[tuple[int, int], float] | None = None,
        angles: list[tuple[int, int, int]] | None = None,
        torsions: list[tuple[int, int, int, int]] | None = None,
        inversions: list[tuple[int, int, int, int]] | None = None,
        charges: list[float] | None = None,
        electrostatics: bool | None = None,
        nonbonded_exclusions: str = "exclude_12_13",
        lj_14_scale: float = 1.0,
        electrostatic_14_scale: float = 1.0,
        lj_cutoff_mode: str = "plain",
        use_neighbor_list: bool = True,
        neighbor_skin_angstrom: float = 2.0,
        coulomb: str = "plain",
        dsf_alpha_per_angstrom: float = 0.2,
        tail_correction: bool = False,
    ):
        """Configure topology detection and optional nonbonded cutoff."""
        self.bond_detection_scale = float(bond_detection_scale)
        self.cutoff_angstrom = None if cutoff_angstrom is None else float(cutoff_angstrom)
        self.atom_types_override = None if atom_types is None else list(atom_types)
        self.bonds_override = None if bonds is None else [tuple(bond) for bond in bonds]
        self.bond_orders_override = None if bond_orders is None else dict(bond_orders)
        self.angles_override = None if angles is None else [tuple(angle) for angle in angles]
        self.torsions_override = None if torsions is None else [tuple(torsion) for torsion in torsions]
        self.inversions_override = None if inversions is None else [tuple(inversion) for inversion in inversions]
        self.charges_override = None if charges is None else [float(charge) for charge in charges]
        self.electrostatics = self.charges_override is not None if electrostatics is None else bool(electrostatics)
        self.nonbonded_exclusions = nonbonded_exclusions
        self.lj_14_scale = float(lj_14_scale)
        self.electrostatic_14_scale = float(electrostatic_14_scale)
        self.lj_cutoff_mode = lj_cutoff_mode
        self.use_neighbor_list = bool(use_neighbor_list)
        self.neighbor_skin_angstrom = float(neighbor_skin_angstrom)
        self.coulomb = str(coulomb).strip().lower()
        self.dsf_alpha_per_angstrom = float(dsf_alpha_per_angstrom)
        self.tail_correction = bool(tail_correction)
        self._topology: UFFTopology | None = None
        self._tail_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        if self.bond_detection_scale <= 0:
            raise ValueError("UFF bond_detection_scale must be positive")
        if self.cutoff_angstrom is not None and self.cutoff_angstrom <= 0:
            raise ValueError("UFF cutoff_angstrom must be positive")
        if self.nonbonded_exclusions not in NONBONDED_EXCLUSION_POLICIES:
            raise ValueError(f"UFF nonbonded_exclusions must be one of {sorted(NONBONDED_EXCLUSION_POLICIES)}")
        if self.lj_14_scale < 0.0:
            raise ValueError("UFF lj_14_scale must be non-negative")
        if self.electrostatic_14_scale < 0.0:
            raise ValueError("UFF electrostatic_14_scale must be non-negative")
        if self.lj_cutoff_mode not in LJ_CUTOFF_MODES:
            raise ValueError(f"UFF lj_cutoff_mode must be one of {sorted(LJ_CUTOFF_MODES)}")
        if self.neighbor_skin_angstrom < 0.0:
            raise ValueError("UFF neighbor_skin_angstrom must be non-negative")
        if self.coulomb not in COULOMB_METHODS:
            raise ValueError(f"UFF coulomb must be one of {sorted(COULOMB_METHODS)}")
        if self.coulomb == "dsf" and self.cutoff_angstrom is None:
            raise ValueError('UFF coulomb = "dsf" requires cutoff_angstrom')
        if self.dsf_alpha_per_angstrom < 0.0:
            raise ValueError("UFF dsf_alpha_per_angstrom must be non-negative")
        if self.tail_correction and self.cutoff_angstrom is None:
            raise ValueError("UFF tail_correction requires cutoff_angstrom")
        if self.tail_correction and self.lj_cutoff_mode == "shift":
            raise ValueError('UFF tail_correction cannot be combined with lj_cutoff_mode = "shift"')
        if self.electrostatics and self.charges_override is None:
            raise ValueError("UFF electrostatics requires per-atom charges")

        self._neighbor_list = (
            VerletList(self.cutoff_angstrom, self.neighbor_skin_angstrom)
            if self.use_neighbor_list and self.cutoff_angstrom is not None
            else None
        )
        self._pair_tables: dict[str, np.ndarray] | None = None
        self._molecules: Molecules | None = None

    @property
    def topology(self) -> UFFTopology | None:
        """Return the cached topology after the first force evaluation."""
        return self._topology

    def molecule_bonds(self) -> list[tuple[int, int]]:
        """The topology bonds, which define the molecules for the molecular pressure."""
        if self._topology is None:
            raise ValueError("UFF topology is built on the first force call")
        return list(self._topology.bonds)

    def compute(self, system: System, state: State) -> ForceResult:
        """Compute UFF bond, angle, and Lennard-Jones forces."""
        self._check_cutoff_against_cell(system)
        if self._topology is None:
            self._topology = build_uff_topology(
                system,
                state,
                bond_detection_scale=self.bond_detection_scale,
                atom_types=self.atom_types_override,
                bonds=self.bonds_override,
                bond_orders=self.bond_orders_override,
                angles=self.angles_override,
                torsions=self.torsions_override,
                inversions=self.inversions_override,
                charges=self.charges_override,
            )
            self._molecules = Molecules(system.natoms, self._topology.bonds)
        if len(self._topology.atom_types) != system.natoms:
            raise ValueError("UFF topology atom count does not match the system")

        bonded = np.zeros_like(state.positions)
        bond_energy = self._compute_bonds(system, state, bonded)
        angle_energy = self._compute_angles(system, state, bonded)
        torsion_energy = self._compute_torsions(system, state, bonded)
        inversion_energy = self._compute_inversions(system, state, bonded)
        nonbonded = np.zeros_like(state.positions)
        virial = np.zeros((3, 3))
        pairs = self._nonbonded_pairs(system, state)
        lj_energy = self._compute_lennard_jones(system, state, nonbonded, pairs, virial)
        electrostatic_energy = self._compute_electrostatics(system, state, nonbonded, pairs, virial)
        # every bonded term acts within one molecule: its virial is sum x_i (x) F_i with the
        # molecule in one piece (exact, whatever the origin of each molecule)
        assert self._molecules is not None
        virial += self._molecules.local_positions(system.cell, state.positions).T @ bonded
        tail_energy = 0.0
        if self.tail_correction:
            assert self.cutoff_angstrom is not None
            counts, epsilon, sigma = self._tail_tables()
            volume = system.cell.volume
            tail_energy, tail_pressure = lj_tail_correction(counts, epsilon, sigma, self.cutoff_angstrom, volume)
            virial += tail_pressure * volume * np.eye(3)
        forces = bonded + nonbonded
        energy = (
            bond_energy + angle_energy + torsion_energy + inversion_energy + lj_energy + electrostatic_energy + tail_energy
        )
        return ForceResult(
            energy=energy,
            forces=forces,
            virial=virial,
            metadata={
                "provider": "uff",
                "atom_types": self._topology.atom_types,
                "bond_count": len(self._topology.bonds),
                "angle_count": len(self._topology.angles),
                "torsion_count": len(self._topology.torsions),
                "inversion_count": len(self._topology.inversions),
                "bond_energy": bond_energy,
                "angle_energy": angle_energy,
                "torsion_energy": torsion_energy,
                "inversion_energy": inversion_energy,
                "lennard_jones_energy": lj_energy,
                "electrostatic_energy": electrostatic_energy,
                "electrostatics": self.electrostatics,
                "nonbonded_exclusions": self.nonbonded_exclusions,
                "lj_14_scale": self.lj_14_scale,
                "electrostatic_14_scale": self.electrostatic_14_scale,
                "coulomb": self.coulomb,
                "dsf_alpha_per_angstrom": self.dsf_alpha_per_angstrom,
                "lj_cutoff_mode": self.lj_cutoff_mode,
                "tail_correction": self.tail_correction,
                "tail_energy": tail_energy,
                "use_neighbor_list": self.use_neighbor_list,
                "neighbor_skin_angstrom": self.neighbor_skin_angstrom,
                "neighbor_pair_count": self._neighbor_pair_count(system),
                "neighbor_list_rebuilds": 0 if self._neighbor_list is None else self._neighbor_list.rebuilds,
            },
        )

    def _tail_tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Atom-type counts and type-pair LJ parameters for the tail correction (eps = D, sigma = x / 2^(1/6))."""
        assert self._topology is not None
        if self._tail_cache is not None:
            return self._tail_cache
        kinds = sorted(set(self._topology.atom_types))
        counts = np.array([self._topology.atom_types.count(t) for t in kinds], dtype=float)
        x = np.array([_params(t).x1 for t in kinds])
        depth = np.array([_params(t).d1_kcal_per_mol for t in kinds]) * KCAL_PER_MOL_TO_EV
        self._tail_cache = (counts, np.sqrt(np.outer(depth, depth)), np.sqrt(np.outer(x, x)) / 2.0 ** (1.0 / 6.0))
        return self._tail_cache

    def _compute_bonds(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate UFF bond-stretch energy and forces."""
        assert self._topology is not None
        energy = 0.0
        for atom_i, atom_j in self._topology.bonds:
            params_i = _params(self._topology.atom_types[atom_i])
            params_j = _params(self._topology.atom_types[atom_j])
            bond_order = self._topology.bond_orders[_normalize_pair(atom_i, atom_j)]
            r0 = _bond_rest_length(params_i, params_j, bond_order)
            k = _bond_force_constant(params_i, params_j, r0)

            displacement = system.cell.minimum_image_displacement(state.positions[atom_i] - state.positions[atom_j])
            distance = float(np.linalg.norm(displacement))
            if distance == 0.0:
                raise ValueError("UFF bond has zero atom-atom distance")

            extension = distance - r0
            energy += 0.5 * k * extension * extension
            force = -k * extension * displacement / distance
            forces[atom_i] += force
            forces[atom_j] -= force

        return float(energy)

    def _compute_angles(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate UFF angle-bend energy and analytic forces."""
        assert self._topology is not None
        energy = 0.0
        for angle in self._topology.angles:
            energy += self._add_angle_energy_and_forces(system, state.positions, forces, angle)
        return float(energy)

    def _add_angle_energy_and_forces(
        self,
        system: System,
        positions: np.ndarray,
        forces: np.ndarray,
        angle: tuple[int, int, int],
    ) -> float:
        """Accumulate the harmonic angle energy and analytic forces for one angle."""
        assert self._topology is not None
        atom_i, atom_j, atom_k = angle
        params_i = _params(self._topology.atom_types[atom_i])
        params_j = _params(self._topology.atom_types[atom_j])
        params_k = _params(self._topology.atom_types[atom_k])
        vector_ji = system.cell.minimum_image_displacement(positions[atom_i] - positions[atom_j])
        vector_jk = system.cell.minimum_image_displacement(positions[atom_k] - positions[atom_j])
        norm_ji = float(np.linalg.norm(vector_ji))
        norm_jk = float(np.linalg.norm(vector_jk))
        if norm_ji == 0.0 or norm_jk == 0.0:
            raise ValueError("UFF angle has zero atom-atom distance")
        cosine = float(np.dot(vector_ji, vector_jk) / (norm_ji * norm_jk))
        cosine = max(-1.0, min(1.0, cosine))
        theta = acos(cosine)
        sine = max(sqrt(max(1.0 - cosine * cosine, 0.0)), MINIMUM_SIN_ANGLE)
        theta0 = radians(params_j.theta0_degrees)
        bond_order_ij = self._topology.bond_orders[_normalize_pair(atom_i, atom_j)]
        bond_order_jk = self._topology.bond_orders[_normalize_pair(atom_j, atom_k)]
        k = _angle_force_constant(params_i, params_j, params_k, bond_order_ij, bond_order_jk)
        delta = theta - theta0
        energy = 0.5 * k * delta * delta
        prefactor = k * delta / sine
        force_i = prefactor * (vector_jk / (norm_ji * norm_jk) - cosine * vector_ji / (norm_ji * norm_ji))
        force_k = prefactor * (vector_ji / (norm_ji * norm_jk) - cosine * vector_jk / (norm_jk * norm_jk))
        force_j = -force_i - force_k
        forces[atom_i] += force_i
        forces[atom_j] += force_j
        forces[atom_k] += force_k
        return float(energy)

    def _angle_energy(
        self,
        system: System,
        positions: np.ndarray,
        angle: tuple[int, int, int],
    ) -> float:
        """Return the harmonic angle-bend energy for one angle."""
        assert self._topology is not None
        atom_i, atom_j, atom_k = angle
        params_i = _params(self._topology.atom_types[atom_i])
        params_j = _params(self._topology.atom_types[atom_j])
        params_k = _params(self._topology.atom_types[atom_k])
        theta = _angle_rad(system, positions, atom_i, atom_j, atom_k)
        theta0 = radians(params_j.theta0_degrees)
        bond_order_ij = self._topology.bond_orders[_normalize_pair(atom_i, atom_j)]
        bond_order_jk = self._topology.bond_orders[_normalize_pair(atom_j, atom_k)]
        k = _angle_force_constant(params_i, params_j, params_k, bond_order_ij, bond_order_jk)
        delta = theta - theta0
        return float(0.5 * k * delta * delta)

    def _compute_torsions(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate UFF torsion energy and analytic forces.

        E = V/2 (1 - cos(n phi0) cos(n phi)), so dE/dphi = V/2 n cos(n phi0) sin(n phi), times the
        analytic gradient of the dihedral angle (_dihedral_gradient).
        """
        assert self._topology is not None
        energy = 0.0
        for torsion in self._topology.torsions:
            barrier, periodicity, phase = self._torsion_parameters(torsion)
            if barrier <= 0.0:
                continue
            phi, gradient = _dihedral_gradient(system, state.positions, torsion)
            energy += 0.5 * barrier * (1.0 - cos(periodicity * phase) * cos(periodicity * phi))
            if gradient is not None:
                d_energy = 0.5 * barrier * periodicity * cos(periodicity * phase) * sin(periodicity * phi)
                for atom, grad in zip(torsion, gradient):
                    forces[atom] -= d_energy * grad
        return float(energy)

    def _torsion_energy(
        self,
        system: System,
        positions: np.ndarray,
        torsion: tuple[int, int, int, int],
    ) -> float:
        """Return UFF cosine torsion energy for one torsion (the reference the force test differentiates)."""
        barrier, periodicity, phase = self._torsion_parameters(torsion)
        if barrier <= 0.0:
            return 0.0
        phi = _dihedral_rad(system, positions, torsion)
        return float(0.5 * barrier * (1.0 - cos(periodicity * phase) * cos(periodicity * phi)))

    def _torsion_parameters(self, torsion: tuple[int, int, int, int]) -> tuple[float, int, float]:
        """Return barrier, periodicity, and phase for a generated torsion."""
        assert self._topology is not None
        atom_i, atom_j, atom_k, atom_l = torsion
        params_j = _params(self._topology.atom_types[atom_j])
        params_k = _params(self._topology.atom_types[atom_k])
        type_j = self._topology.atom_types[atom_j]
        type_k = self._topology.atom_types[atom_k]
        type_i = self._topology.atom_types[atom_i]
        type_l = self._topology.atom_types[atom_l]
        bond_order = self._topology.bond_orders[_normalize_pair(atom_j, atom_k)]
        hybrid_j = _hybridization(type_j)
        hybrid_k = _hybridization(type_k)

        if hybrid_j == "sp3" and hybrid_k == "sp3":
            barrier = sqrt(params_j.vsp3_kcal_per_mol * params_k.vsp3_kcal_per_mol) * KCAL_PER_MOL_TO_EV
            return barrier, 3, radians(60.0)
        if hybrid_j == "sp2" and hybrid_k == "sp2":
            barrier = _sp2_torsion_barrier(params_j, params_k, bond_order) * KCAL_PER_MOL_TO_EV
            return barrier, 2, radians(180.0)
        if {hybrid_j, hybrid_k} == {"sp2", "sp3"} and (type_i.endswith("_2") or type_l.endswith("_2")):
            return 2.0 * KCAL_PER_MOL_TO_EV, 3, radians(180.0)
        return 0.0, 1, 0.0

    def _compute_inversions(self, system: System, state: State, forces: np.ndarray) -> float:
        """Accumulate out-of-plane inversion energy and analytic forces.

        E = K/2 gamma^2, so dE/dgamma = K gamma, times the analytic gradient of the out-of-plane
        angle (_out_of_plane_gradient).
        """
        assert self._topology is not None
        energy = 0.0
        for inversion in self._topology.inversions:
            barrier = self._inversion_barrier(inversion)
            if barrier <= 0.0:
                continue
            gamma, gradient = _out_of_plane_gradient(system, state.positions, inversion)
            energy += 0.5 * barrier * gamma * gamma
            if gradient is not None:
                for atom, grad in zip(inversion, gradient):
                    forces[atom] -= barrier * gamma * grad
        return float(energy)

    def _inversion_energy(
        self,
        system: System,
        positions: np.ndarray,
        inversion: tuple[int, int, int, int],
    ) -> float:
        """Return harmonic out-of-plane inversion energy for one center (the force test's reference)."""
        barrier = self._inversion_barrier(inversion)
        if barrier <= 0.0:
            return 0.0
        gamma = _out_of_plane_angle_rad(system, positions, inversion)
        return float(0.5 * barrier * gamma * gamma)

    def _inversion_barrier(self, inversion: tuple[int, int, int, int]) -> float:
        """Return a conservative UFF-like inversion barrier for a center atom."""
        assert self._topology is not None
        center, atom_i, atom_j, atom_k = inversion
        center_type = self._topology.atom_types[center]
        neighbor_types = [self._topology.atom_types[atom] for atom in (atom_i, atom_j, atom_k)]
        if center_type.startswith("C_2") or center_type.startswith("C_R"):
            value = 50.0 if any(atom_type.startswith("O_2") for atom_type in neighbor_types) else 6.0
        elif center_type.startswith("N_"):
            value = 6.0
        elif center_type.startswith("P_"):
            value = 6.0
        else:
            value = 0.0
        return value * KCAL_PER_MOL_TO_EV

    def _compute_lennard_jones(
        self, system: System, state: State, forces: np.ndarray, pairs: _NonbondedPairs | None = None,
        virial: np.ndarray | None = None,
    ) -> float:
        """Accumulate UFF Lennard-Jones energy and forces (vectorized over pairs)."""
        if pairs is None:
            pairs = self._nonbonded_pairs(system, state)
        use = pairs.lj_scale != 0.0
        i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.lj_scale[use]
        tables = self._nonbonded_tables(system.natoms)
        x = np.sqrt(tables["x1"][i] * tables["x1"][j])
        depth = np.sqrt(tables["d1"][i] * tables["d1"][j]) * KCAL_PER_MOL_TO_EV
        shift = self.cutoff_angstrom if self.cutoff_angstrom is not None and self.lj_cutoff_mode == "shift" else None
        pair_energy, pair_force = uff_lennard_jones(d, x, depth, shift)
        energy, pair_forces, pair_virial = reduce_pairs(
            system.natoms, i, j, d, scale * pair_energy, scale[:, None] * pair_force
        )
        forces += pair_forces
        if virial is not None:
            virial += pair_virial
        return float(energy)

    def _compute_electrostatics(
        self, system: System, state: State, forces: np.ndarray, pairs: _NonbondedPairs | None = None,
        virial: np.ndarray | None = None,
    ) -> float:
        """Accumulate Coulomb energy and forces for explicit fixed charges (vectorized over pairs)."""
        assert self._topology is not None
        if not self.electrostatics:
            return 0.0
        if self._topology.charges is None:
            raise ValueError("UFF electrostatics requires per-atom charges")
        if pairs is None:
            pairs = self._nonbonded_pairs(system, state)
        use = pairs.coulomb_scale != 0.0
        i, j, d, scale = pairs.i[use], pairs.j[use], pairs.d[use], pairs.coulomb_scale[use]
        charges = np.asarray(self._topology.charges, dtype=float)
        charge_products = scale * charges[i] * charges[j]
        if self.coulomb == "dsf":
            assert self.cutoff_angstrom is not None  # checked in the constructor
            pair_energy, pair_force = coulomb_dsf(d, charge_products, self.dsf_alpha_per_angstrom, self.cutoff_angstrom)
        else:
            pair_energy, pair_force = coulomb_plain(d, charge_products)
        energy, pair_forces, pair_virial = reduce_pairs(system.natoms, i, j, d, pair_energy, pair_force)
        forces += pair_forces
        if virial is not None:
            virial += pair_virial
        return float(energy)

    def _nonbonded_pairs(self, system: System, state: State) -> _NonbondedPairs:
        """The pairs that count for LJ or Coulomb within the cutoff, with both scales.

        Built once per force call and shared by both terms. A pair that neither term counts is
        dropped before the zero-distance check; a coincident pair that LJ counts names LJ in the
        error, else Coulomb (the order in which the two terms used to be computed).
        """
        if self._neighbor_list is not None:
            i, j = self._neighbor_list.pairs(system.cell, state.positions)
        else:
            i, j = np.triu_indices(system.natoms, k=1)
        tables = self._nonbonded_tables(system.natoms)
        keys = i.astype(np.int64) * system.natoms + j
        excluded = np.isin(keys, tables["excluded_keys"])
        one_four = np.isin(keys, tables["one_four_keys"])

        def scales(one_four_scale: float) -> np.ndarray:
            return np.where(excluded, 0.0, np.where(one_four, one_four_scale, 1.0))

        lj_scale = scales(self.lj_14_scale)
        coulomb_scale = scales(self.electrostatic_14_scale) if self.electrostatics else np.zeros(i.size)
        keep = (lj_scale != 0.0) | (coulomb_scale != 0.0)
        i, j, lj_scale, coulomb_scale = i[keep], j[keep], lj_scale[keep], coulomb_scale[keep]
        d = pair_displacements(system.cell, state.positions, i, j)
        distance2 = np.einsum("pk,pk->p", d, d)
        coincident = distance2 == 0.0
        if np.any(coincident & (lj_scale != 0.0)):
            raise ValueError("UFF Lennard-Jones pair has zero atom-atom distance")
        if np.any(coincident & (coulomb_scale != 0.0)):
            raise ValueError("UFF Coulomb pair has zero atom-atom distance")
        if self.cutoff_angstrom is not None:
            inside = distance2 <= self.cutoff_angstrom**2
            i, j, d, lj_scale, coulomb_scale = i[inside], j[inside], d[inside], lj_scale[inside], coulomb_scale[inside]
        return _NonbondedPairs(i, j, d, lj_scale, coulomb_scale)

    def _nonbonded_tables(self, natoms: int) -> dict[str, np.ndarray]:
        """Per-atom LJ parameters and the excluded / 1-4 pair keys (i * N + j), built once."""
        assert self._topology is not None
        if self._pair_tables is None:
            topology = self._topology
            excluded: set[tuple[int, int]] = set()
            if self.nonbonded_exclusions in {"exclude_12", "exclude_12_13"}:
                excluded |= set(topology.bonded_pairs)
            if self.nonbonded_exclusions == "exclude_12_13":
                excluded |= set(topology.angle_pairs)

            def keys(pairs) -> np.ndarray:
                return np.array(sorted(a * natoms + b for a, b in pairs), dtype=np.int64)

            params = [_params(atom_type) for atom_type in topology.atom_types]
            self._pair_tables = {
                "x1": np.array([p.x1 for p in params]),
                "d1": np.array([p.d1_kcal_per_mol for p in params]),
                "excluded_keys": keys(excluded),
                "one_four_keys": keys(topology.one_four_pairs),
            }
        return self._pair_tables

    def _check_cutoff_against_cell(self, system: System) -> None:
        """Refuse a nonbonded cutoff beyond the minimum-image limit.

        The skin does not enter: the neighbor list stores atom pairs, and every force
        evaluation recomputes the minimum-image distance from the current positions. The
        minimum-image distance is a metric on the periodic cell, and ``VerletList`` rebuilds
        the list before any pair left out of it can come within the cutoff (also when the box
        is rescaled), so a pair outside the list is still beyond the cutoff.
        """
        system.cell.check_cutoff(self.cutoff_angstrom, "The UFF cutoff_angstrom")

    def _neighbor_pair_count(self, system: System) -> int:
        """Return the current number of candidate nonbonded pairs."""
        if self._neighbor_list is not None and self._neighbor_list.rebuilds > 0:
            return self._neighbor_list.pair_count
        return system.natoms * (system.natoms - 1) // 2


def build_uff_topology(
    system: System,
    state: State,
    bond_detection_scale: float = 1.2,
    atom_types: list[str] | None = None,
    bonds: list[tuple[int, int]] | None = None,
    bond_orders: dict[tuple[int, int], float] | None = None,
    angles: list[tuple[int, int, int]] | None = None,
    torsions: list[tuple[int, int, int, int]] | None = None,
    inversions: list[tuple[int, int, int, int]] | None = None,
    charges: list[float] | None = None,
) -> UFFTopology:
    """Build atom types, bonds, and angles for the UFF provider."""
    normalized_bonds = (
        [_normalize_pair(atom_i, atom_j) for atom_i, atom_j in detect_bonds(system, state, bond_detection_scale)]
        if bonds is None
        else [_normalize_pair(int(atom_i), int(atom_j)) for atom_i, atom_j in bonds]
    )
    assigned_types = list(atom_types) if atom_types is not None else assign_uff_atom_types(system.symbols, normalized_bonds)
    resolved_angles = (
        generate_angles(system.natoms, normalized_bonds)
        if angles is None
        else [(int(atom_i), int(atom_j), int(atom_k)) for atom_i, atom_j, atom_k in angles]
    )
    resolved_torsions = (
        generate_torsions(system.natoms, normalized_bonds)
        if torsions is None
        else [(int(atom_i), int(atom_j), int(atom_k), int(atom_l)) for atom_i, atom_j, atom_k, atom_l in torsions]
    )
    resolved_inversions = (
        generate_inversions(system.natoms, normalized_bonds)
        if inversions is None
        else [(int(center), int(atom_i), int(atom_j), int(atom_k)) for center, atom_i, atom_j, atom_k in inversions]
    )
    normalized_bond_orders = _normalized_bond_orders(
        system,
        state,
        normalized_bonds,
        assigned_types,
        bond_orders,
    )
    bonded_pairs = frozenset(_normalize_pair(atom_i, atom_j) for atom_i, atom_j in normalized_bonds)
    angle_pairs = frozenset(_normalize_pair(atom_i, atom_k) for atom_i, _atom_j, atom_k in resolved_angles)
    excluded_pairs = frozenset(bonded_pairs | angle_pairs)
    one_four_pairs = frozenset(_normalize_pair(atom_i, atom_l) for atom_i, _atom_j, _atom_k, atom_l in resolved_torsions)
    topology = UFFTopology(
        atom_types=assigned_types,
        bonds=normalized_bonds,
        angles=resolved_angles,
        bond_orders=normalized_bond_orders,
        torsions=resolved_torsions,
        inversions=resolved_inversions,
        charges=None if charges is None else list(charges),
        bonded_pairs=bonded_pairs,
        angle_pairs=angle_pairs,
        excluded_pairs=excluded_pairs,
        one_four_pairs=one_four_pairs,
    )
    validate_uff_topology(system.natoms, topology)
    return topology


def detect_bonds(system: System, state: State, bond_detection_scale: float = 1.2) -> list[tuple[int, int]]:
    """Detect covalent bonds from element radii and current distances."""
    bonds: list[tuple[int, int]] = []
    for atom_i, atom_j in combinations(range(system.natoms), 2):
        symbol_i = system.symbols[atom_i]
        symbol_j = system.symbols[atom_j]
        if symbol_i not in COVALENT_RADII or symbol_j not in COVALENT_RADII:
            raise ValueError(f"UFF has no bond-detection radius for {symbol_i}-{symbol_j}")

        displacement = system.cell.minimum_image_displacement(state.positions[atom_i] - state.positions[atom_j])
        distance = float(np.linalg.norm(displacement))
        threshold = bond_detection_scale * (COVALENT_RADII[symbol_i] + COVALENT_RADII[symbol_j])
        if 0.1 < distance <= threshold:
            bonds.append((atom_i, atom_j))
    return bonds


def assign_uff_atom_types(symbols: list[str], bonds: list[tuple[int, int]]) -> list[str]:
    """Assign UFF atom types from elements and local bond graph features."""
    neighbors = _neighbors_by_atom(len(symbols), bonds)
    degrees = [len(atom_neighbors) for atom_neighbors in neighbors]

    atom_types: list[str] = []
    for atom_index, (symbol, degree) in enumerate(zip(symbols, degrees, strict=True)):
        if symbol == "H":
            atom_types.append("H_")
        elif symbol == "C":
            atom_types.append(_assign_carbon_type(atom_index, symbols, neighbors))
        elif symbol == "N":
            atom_types.append("N_2" if degree <= 2 else "N_3")
        elif symbol == "O":
            atom_types.append("O_2" if degree <= 1 else "O_3")
        elif symbol == "F":
            atom_types.append("F_")
        elif symbol == "P":
            atom_types.append("P_3+3")
        elif symbol == "S":
            atom_types.append("S_3+2")
        elif symbol == "Cl":
            atom_types.append("Cl")
        elif symbol == "Br":
            atom_types.append("Br")
        elif symbol == "I":
            atom_types.append("I_")
        else:
            raise ValueError(f"UFF atom typing is not implemented for element {symbol!r}")
    return atom_types


def generate_angles(natoms: int, bonds: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Generate all unique bonded angles from the bond graph."""
    neighbors = _neighbors_by_atom(natoms, bonds)

    angles: list[tuple[int, int, int]] = []
    for center, center_neighbors in enumerate(neighbors):
        for atom_i, atom_k in combinations(sorted(center_neighbors), 2):
            angles.append((atom_i, center, atom_k))
    return angles


def generate_torsions(natoms: int, bonds: list[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """Generate unique torsions from the bond graph."""
    neighbors = _neighbors_by_atom(natoms, bonds)
    torsions: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for atom_j, atom_k in sorted(_normalize_pair(atom_i, atom_j) for atom_i, atom_j in bonds):
        for atom_i in sorted(neighbors[atom_j] - {atom_k}):
            for atom_l in sorted(neighbors[atom_k] - {atom_j}):
                if len({atom_i, atom_j, atom_k, atom_l}) != 4:
                    continue
                torsion = (atom_i, atom_j, atom_k, atom_l)
                reverse = (atom_l, atom_k, atom_j, atom_i)
                canonical = min(torsion, reverse)
                if canonical in seen:
                    continue
                seen.add(canonical)
                torsions.append(torsion)
    return torsions


def generate_inversions(natoms: int, bonds: list[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """Generate inversion centers as center-neighbor-neighbor-neighbor tuples."""
    neighbors = _neighbors_by_atom(natoms, bonds)
    inversions: list[tuple[int, int, int, int]] = []
    for center, center_neighbors in enumerate(neighbors):
        if len(center_neighbors) != 3:
            continue
        atom_i, atom_j, atom_k = sorted(center_neighbors)
        inversions.append((center, atom_i, atom_j, atom_k))
    return inversions


def validate_uff_topology(natoms: int, topology: UFFTopology) -> None:
    """Validate topology indices, parameters, and derived interaction lists."""
    if len(topology.atom_types) != natoms:
        raise ValueError("UFF atom_types length must match the number of atoms")
    for atom_type in topology.atom_types:
        _params(atom_type)
    if topology.charges is not None and len(topology.charges) != natoms:
        raise ValueError("UFF charges length must match the number of atoms")

    bonds = [_normalize_pair(atom_i, atom_j) for atom_i, atom_j in topology.bonds]
    if len(set(bonds)) != len(bonds):
        raise ValueError("UFF topology contains duplicate bonds")
    bonded_pairs = set(bonds)
    for atom_i, atom_j in bonds:
        _validate_atom_index(atom_i, natoms, "bond")
        _validate_atom_index(atom_j, natoms, "bond")
        if atom_i == atom_j:
            raise ValueError("UFF bond cannot connect an atom to itself")

    expected_bond_orders = set(bonds)
    if set(topology.bond_orders) != expected_bond_orders:
        raise ValueError("UFF bond_orders must contain exactly one value for each bond")
    for pair, order in topology.bond_orders.items():
        if order <= 0:
            raise ValueError(f"UFF bond order for pair {pair} must be positive")

    for atom_i, atom_j, atom_k in topology.angles:
        for atom in (atom_i, atom_j, atom_k):
            _validate_atom_index(atom, natoms, "angle")
        if len({atom_i, atom_j, atom_k}) != 3:
            raise ValueError("UFF angle atoms must be distinct")
        if _normalize_pair(atom_i, atom_j) not in bonded_pairs or _normalize_pair(atom_j, atom_k) not in bonded_pairs:
            raise ValueError("UFF angle atoms must follow two bonded pairs")

    for atom_i, atom_j, atom_k, atom_l in topology.torsions:
        for atom in (atom_i, atom_j, atom_k, atom_l):
            _validate_atom_index(atom, natoms, "torsion")
        if len({atom_i, atom_j, atom_k, atom_l}) != 4:
            raise ValueError("UFF torsion atoms must be distinct")
        if (
            _normalize_pair(atom_i, atom_j) not in bonded_pairs
            or _normalize_pair(atom_j, atom_k) not in bonded_pairs
            or _normalize_pair(atom_k, atom_l) not in bonded_pairs
        ):
            raise ValueError("UFF torsion atoms must follow three bonded pairs")

    for center, atom_i, atom_j, atom_k in topology.inversions:
        for atom in (center, atom_i, atom_j, atom_k):
            _validate_atom_index(atom, natoms, "inversion")
        if len({center, atom_i, atom_j, atom_k}) != 4:
            raise ValueError("UFF inversion atoms must be distinct")
        if any(_normalize_pair(center, atom) not in bonded_pairs for atom in (atom_i, atom_j, atom_k)):
            raise ValueError("UFF inversion neighbors must be bonded to the center atom")


def _neighbors_by_atom(natoms: int, bonds: list[tuple[int, int]]) -> list[set[int]]:
    """Return bonded-neighbor sets for each atom."""
    neighbors = [set() for _ in range(natoms)]
    for atom_i, atom_j in bonds:
        _validate_atom_index(atom_i, natoms, "bond")
        _validate_atom_index(atom_j, natoms, "bond")
        if atom_i == atom_j:
            raise ValueError("UFF bond cannot connect an atom to itself")
        neighbors[atom_i].add(atom_j)
        neighbors[atom_j].add(atom_i)
    return neighbors


def _assign_carbon_type(atom_index: int, symbols: list[str], neighbors: list[set[int]]) -> str:
    """Assign the best currently supported carbon type from graph context."""
    degree = len(neighbors[atom_index])
    if degree == 3:
        return "C_2"
    if degree == 2 and all(symbols[neighbor] in {"C", "N", "O", "S"} for neighbor in neighbors[atom_index]):
        return "C_2"
    return "C_3"


def _normalized_bond_orders(
    system: System,
    state: State,
    bonds: list[tuple[int, int]],
    atom_types: list[str],
    bond_orders: dict[tuple[int, int], float] | None,
) -> dict[tuple[int, int], float]:
    """Return normalized bond-order values, inferring simple orders when absent."""
    if bond_orders is None:
        return _infer_bond_orders(system, state, bonds, atom_types)
    normalized = {_normalize_pair(atom_i, atom_j): float(order) for (atom_i, atom_j), order in bond_orders.items()}
    missing = set(bonds) - set(normalized)
    extra = set(normalized) - set(bonds)
    if missing or extra:
        raise ValueError("UFF bond_orders must contain exactly one value for each bond")
    return normalized


def _infer_bond_orders(
    system: System,
    state: State,
    bonds: list[tuple[int, int]],
    atom_types: list[str],
) -> dict[tuple[int, int], float]:
    """Infer simple bond orders by matching initial distances to UFF rest lengths."""
    inferred: dict[tuple[int, int], float] = {}
    for atom_i, atom_j in bonds:
        params_i = _params(atom_types[atom_i])
        params_j = _params(atom_types[atom_j])
        displacement = system.cell.minimum_image_displacement(state.positions[atom_i] - state.positions[atom_j])
        distance = float(np.linalg.norm(displacement))
        candidates = _bond_order_candidates(atom_types[atom_i], atom_types[atom_j])
        inferred[_normalize_pair(atom_i, atom_j)] = min(
            candidates,
            key=lambda order: abs(distance - _bond_rest_length(params_i, params_j, order)),
        )
    return inferred


def _bond_order_candidates(atom_type_i: str, atom_type_j: str) -> tuple[float, ...]:
    """Return plausible automatic bond-order candidates for the current atom types."""
    hybrid_i = _hybridization(atom_type_i)
    hybrid_j = _hybridization(atom_type_j)
    if "other" in {hybrid_i, hybrid_j}:
        return (1.0,)
    if hybrid_i == "sp" and hybrid_j == "sp":
        return (1.0, 2.0, 3.0)
    if hybrid_i in {"sp", "sp2"} and hybrid_j in {"sp", "sp2"}:
        return (1.0, 1.5, 2.0)
    return (1.0,)


def _normalize_pair(atom_i: int, atom_j: int) -> tuple[int, int]:
    """Return a deterministic unordered atom pair."""
    return (atom_i, atom_j) if atom_i <= atom_j else (atom_j, atom_i)


def _validate_atom_index(atom: int, natoms: int, interaction: str) -> None:
    """Validate an atom index used by a UFF topology interaction."""
    if atom < 0 or atom >= natoms:
        raise ValueError(f"UFF {interaction} atom index {atom} is out of range for {natoms} atoms")


def _params(atom_type: str) -> UFFAtomParameters:
    """Look up UFF parameters for an atom type."""
    return get_uff_parameters(atom_type)


def _bond_rest_length(params_i: UFFAtomParameters, params_j: UFFAtomParameters, bond_order: float) -> float:
    """Return UFF equilibrium bond distance with bond-order and EN corrections."""
    radius_sum = params_i.r1 + params_j.r1
    bond_order_correction = -UFF_BOND_ORDER_SCALE * radius_sum * log(bond_order)
    en_correction = _electronegativity_correction(params_i, params_j)
    return max(radius_sum + bond_order_correction - en_correction, 1.0e-6)


def _electronegativity_correction(params_i: UFFAtomParameters, params_j: UFFAtomParameters) -> float:
    """Return the O'Keeffe-Brese electronegativity bond-length correction."""
    chi_i = params_i.electronegativity
    chi_j = params_j.electronegativity
    if chi_i <= 0.0 or chi_j <= 0.0:
        return 0.0
    denominator = chi_i * params_i.r1 + chi_j * params_j.r1
    if denominator <= 0.0:
        return 0.0
    return params_i.r1 * params_j.r1 * (sqrt(chi_i) - sqrt(chi_j)) ** 2 / denominator


def _bond_force_constant(params_i: UFFAtomParameters, params_j: UFFAtomParameters, r0: float) -> float:
    """Estimate a UFF bond force constant in eV/angstrom^2."""
    k_kcal_per_mol_angstrom2 = 664.12 * params_i.z1 * params_j.z1 / (r0**3)
    return k_kcal_per_mol_angstrom2 * KCAL_PER_MOL_TO_EV


def _angle_force_constant(
    params_i: UFFAtomParameters,
    params_j: UFFAtomParameters,
    params_k: UFFAtomParameters,
    bond_order_ij: float = 1.0,
    bond_order_jk: float = 1.0,
) -> float:
    """Estimate a UFF angle force constant in eV/radian^2."""
    r_ij = _bond_rest_length(params_i, params_j, bond_order_ij)
    r_jk = _bond_rest_length(params_j, params_k, bond_order_jk)
    theta0 = radians(params_j.theta0_degrees)
    r_ik2 = r_ij * r_ij + r_jk * r_jk - 2.0 * r_ij * r_jk * cos(theta0)
    r_ik = sqrt(max(r_ik2, 1.0e-12))
    bracket = 3.0 * r_ij * r_jk * (1.0 - cos(theta0) ** 2) - r_ik2 * cos(theta0)
    k_kcal_per_mol_rad2 = 664.12 * params_i.z1 * params_k.z1 * bracket / (r_ij * r_jk * r_ik**5)
    return max(abs(k_kcal_per_mol_rad2) * KCAL_PER_MOL_TO_EV, 1.0e-6)


def _angle_rad(system: System, positions: np.ndarray, atom_i: int, atom_j: int, atom_k: int) -> float:
    """Return the minimum-image angle in radians for three atoms."""
    vector_ji = system.cell.minimum_image_displacement(positions[atom_i] - positions[atom_j])
    vector_jk = system.cell.minimum_image_displacement(positions[atom_k] - positions[atom_j])
    norm_ji = float(np.linalg.norm(vector_ji))
    norm_jk = float(np.linalg.norm(vector_jk))
    if norm_ji == 0.0 or norm_jk == 0.0:
        raise ValueError("UFF angle has zero atom-atom distance")
    cosine = float(np.dot(vector_ji, vector_jk) / (norm_ji * norm_jk))
    return acos(max(-1.0, min(1.0, cosine)))


def _dihedral_rad(
    system: System,
    positions: np.ndarray,
    torsion: tuple[int, int, int, int],
) -> float:
    """Return a minimum-image dihedral angle in radians."""
    atom_i, atom_j, atom_k, atom_l = torsion
    p_i = positions[atom_j] + system.cell.minimum_image_displacement(positions[atom_i] - positions[atom_j])
    p_j = positions[atom_j]
    p_k = positions[atom_j] + system.cell.minimum_image_displacement(positions[atom_k] - positions[atom_j])
    p_l = p_k + system.cell.minimum_image_displacement(positions[atom_l] - positions[atom_k])
    b0 = p_i - p_j
    b1 = p_k - p_j
    b2 = p_l - p_k
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 == 0.0:
        raise ValueError("UFF torsion has zero central-bond distance")
    b1_unit = b1 / norm_b1
    v = b0 - np.dot(b0, b1_unit) * b1_unit
    w = b2 - np.dot(b2, b1_unit) * b1_unit
    norm_v = float(np.linalg.norm(v))
    norm_w = float(np.linalg.norm(w))
    if norm_v == 0.0 or norm_w == 0.0:
        return 0.0
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_unit, v), w))
    return atan2(y, x)


def _out_of_plane_angle_rad(
    system: System,
    positions: np.ndarray,
    inversion: tuple[int, int, int, int],
) -> float:
    """Return the out-of-plane angle of the center atom from the neighbor plane."""
    center, atom_i, atom_j, atom_k = inversion
    p_center = positions[center]
    vector_ci = system.cell.minimum_image_displacement(positions[atom_i] - p_center)
    vector_cj = system.cell.minimum_image_displacement(positions[atom_j] - p_center)
    vector_ck = system.cell.minimum_image_displacement(positions[atom_k] - p_center)
    normal = np.cross(vector_cj, vector_ck)
    normal_norm = float(np.linalg.norm(normal))
    vector_norm = float(np.linalg.norm(vector_ci))
    if normal_norm == 0.0 or vector_norm == 0.0:
        return 0.0
    sine = float(np.dot(vector_ci, normal) / (vector_norm * normal_norm))
    sine = max(-1.0, min(1.0, sine))
    return asin_safe(sine)


def _dihedral_gradient(
    system: System,
    positions: np.ndarray,
    torsion: tuple[int, int, int, int],
) -> tuple[float, np.ndarray | None]:
    """The dihedral angle of _dihedral_rad and its gradient with respect to the four atoms.

    Uses the standard closed form (Blondel and Karplus, J. Comput. Chem. 17 (1996) 1132): with
    F = r_i - r_j, G = r_j - r_k, H = r_l - r_k, A = F x G and B = H x G,
    dphi/dr_i = -|G|/A^2 A, dphi/dr_l = |G|/B^2 B, and the central atoms take the rest so that
    the gradient sums to zero (translation) and has no torque (rotation). Returns (phi, None)
    when three of the atoms are collinear, where the angle is undefined and the energy uses 0.
    """
    atom_i, atom_j, atom_k, atom_l = torsion
    p_j = positions[atom_j]
    p_i = p_j + system.cell.minimum_image_displacement(positions[atom_i] - p_j)
    p_k = p_j + system.cell.minimum_image_displacement(positions[atom_k] - p_j)
    p_l = p_k + system.cell.minimum_image_displacement(positions[atom_l] - p_k)
    phi = _dihedral_rad(system, positions, torsion)
    f, g, h = p_i - p_j, p_j - p_k, p_l - p_k
    a, b = np.cross(f, g), np.cross(h, g)
    a2, b2 = float(np.dot(a, a)), float(np.dot(b, b))
    g_norm = float(np.linalg.norm(g))
    if g_norm == 0.0 or a2 < 1.0e-20 or b2 < 1.0e-20:
        return phi, None
    grad_i = -g_norm / a2 * a
    grad_l = g_norm / b2 * b
    fg = float(np.dot(f, g)) / (a2 * g_norm)
    hg = float(np.dot(h, g)) / (b2 * g_norm)
    grad_j = -grad_i + fg * a - hg * b
    grad_k = -grad_l - fg * a + hg * b
    return phi, np.array([grad_i, grad_j, grad_k, grad_l])


def _out_of_plane_gradient(
    system: System,
    positions: np.ndarray,
    inversion: tuple[int, int, int, int],
) -> tuple[float, np.ndarray | None]:
    """The out-of-plane angle of _out_of_plane_angle_rad and its gradient (center, i, j, k).

    gamma = asin(s) with s = u.(v x w) / (|u| |v x w|), u, v, w the vectors from the center to
    atoms i, j, k. With a = v x w: ds/du = a/(|u||a|) - s u/|u|^2, ds/da = u/(|u||a|) - s a/|a|^2,
    ds/dv = w x ds/da, ds/dw = ds/da x v, and the center takes minus their sum. Returns
    (gamma, None) where the angle is undefined (gamma = 0 then) or at gamma = +-90 degrees.
    """
    center, atom_i, atom_j, atom_k = inversion
    p_center = positions[center]
    u = system.cell.minimum_image_displacement(positions[atom_i] - p_center)
    v = system.cell.minimum_image_displacement(positions[atom_j] - p_center)
    w = system.cell.minimum_image_displacement(positions[atom_k] - p_center)
    a = np.cross(v, w)
    a_norm, u_norm = float(np.linalg.norm(a)), float(np.linalg.norm(u))
    if a_norm == 0.0 or u_norm == 0.0:
        return 0.0, None
    s = max(-1.0, min(1.0, float(np.dot(u, a)) / (u_norm * a_norm)))
    gamma = asin_safe(s)
    cos_gamma = sqrt(max(1.0 - s * s, 0.0))
    if cos_gamma < 1.0e-8:
        return gamma, None
    ds_du = a / (u_norm * a_norm) - s * u / (u_norm * u_norm)
    ds_da = u / (u_norm * a_norm) - s * a / (a_norm * a_norm)
    ds_dv = np.cross(w, ds_da)
    ds_dw = np.cross(ds_da, v)
    ds = np.array([-(ds_du + ds_dv + ds_dw), ds_du, ds_dv, ds_dw])
    return gamma, ds / cos_gamma


def asin_safe(value: float) -> float:
    """Return asin(value) using atan2 to keep imports minimal and clipping explicit."""
    return atan2(value, sqrt(max(1.0 - value * value, 0.0)))


def _hybridization(atom_type: str) -> str:
    """Return a coarse hybridization label from a UFF atom type."""
    if "_1" in atom_type:
        return "sp"
    if "_2" in atom_type or "_R" in atom_type or atom_type.endswith("R"):
        return "sp2"
    if "_3" in atom_type or "3+" in atom_type:
        return "sp3"
    return "other"


def _sp2_torsion_barrier(params_j: UFFAtomParameters, params_k: UFFAtomParameters, bond_order: float) -> float:
    """Return a UFF-like sp2-sp2 torsion barrier in kcal/mol."""
    barrier = 5.0 * sqrt(max(params_j.vsp2_kcal_per_mol * params_k.vsp2_kcal_per_mol, 0.0)) * (1.0 + 4.18 * log(bond_order))
    return max(barrier, 0.0)
