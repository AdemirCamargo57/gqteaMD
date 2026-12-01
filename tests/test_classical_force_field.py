"""The classical force field: angles, charges, exclusions and 1-4 scaling, type tables."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicAngle, HarmonicBond, LennardJonesType

WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])


def _state(positions):
    positions = np.asarray(positions, dtype=float)
    return State(positions, np.zeros_like(positions), np.zeros_like(positions))


def _numeric_forces(provider, system, state, h=1.0e-6):
    forces = np.zeros_like(state.positions)
    for a in range(system.natoms):
        for axis in range(3):
            plus, minus = state.positions.copy(), state.positions.copy()
            plus[a, axis] += h
            minus[a, axis] -= h
            e_plus = provider.compute(system, state.with_updates(positions=plus)).energy
            e_minus = provider.compute(system, state.with_updates(positions=minus)).energy
            forces[a, axis] = -(e_plus - e_minus) / (2 * h)
    return forces


def _two_waters(shift=(3.1, 0.4, 0.3), cell=20.0, origin=(19.6, 5.0, 5.0)):
    """Two flexible waters, the first straddling the x face of the box, slightly distorted."""
    first = WATER * np.array([1.03, 0.98, 1.0]) + np.array(origin)
    second = WATER @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + np.array(origin) + np.array(shift)
    positions = np.vstack([first, second]) % cell
    symbols = ["O", "H", "H", "O", "H", "H"]
    system = System(symbols, np.array([15.999, 1.008, 1.008] * 2), Cell(cell, cell, cell))
    return system, _state(positions)


def _water_bonds_and_angles():
    bonds = [HarmonicBond(o, o + h, 48.0, 0.9572) for o in (0, 3) for h in (1, 2)]
    angles = [HarmonicAngle(o + 1, o, o + 2, 4.3, np.radians(104.52)) for o in (0, 3)]
    return bonds, angles


def test_angle_forces_match_finite_differences_across_the_box_face():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    result = provider.compute(system, state)
    assert result.metadata["angle_energy"] > 0.0
    assert result.metadata["bond_count"] == 4 and result.metadata["angle_count"] == 2
    np.testing.assert_allclose(result.forces, _numeric_forces(provider, system, state), rtol=1e-6, atol=1e-7)


def test_topology_is_built_on_the_first_force_call():
    system, state = _two_waters()
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.topology is None
    provider.compute(system, state)
    assert provider.topology.bonds == ((0, 1), (0, 2), (3, 4), (3, 5))
    assert provider.topology.angles == ((1, 0, 2), (4, 3, 5))


def test_molecule_bonds_with_explicit_bonds_need_no_force_call():
    bonds, angles = _water_bonds_and_angles()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, bonds, {}, angles=angles)
    assert provider.molecule_bonds() == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_angle_parameters_are_checked():
    with pytest.raises(ValueError, match="Classical angle force constants must be non-negative"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 2, -1.0, 1.0)])
    with pytest.raises(ValueError, match="Classical angle atoms must be distinct"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 0, 1.0, 1.0)])
    with pytest.raises(ValueError, match=r"Classical angle theta0 must be within \(0, 180\] degrees"):
        ClassicalForceProvider(["A"] * 3, [], {}, angles=[HarmonicAngle(0, 1, 2, 1.0, 4.0)])


def test_angle_atom_index_out_of_range_is_raised_on_the_first_force_call():
    system, state = _two_waters()
    provider = ClassicalForceProvider(["OW", "HW", "HW"] * 2, [], {}, angles=[HarmonicAngle(1, 0, 6, 1.0, 1.0)])
    with pytest.raises(ValueError, match="Classical atom index out of range: 6"):
        provider.compute(system, state)
