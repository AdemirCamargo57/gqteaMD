"""Systems whose energies, forces and virials must not change across the classical force-field
work (Stage D1): the classical provider in its old (legacy) form and UFF before and after the
shared-module refactor. tools/make_force_baseline.py records them; test_force_regression.py
compares."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gqteaMD.cli import _build_force_provider
from gqteaMD.config import load_config
from gqteaMD.core.cell import Cell
from gqteaMD.core.masses import masses_for_symbols
from gqteaMD.core.state import State, System
from gqteaMD.forces.classical import ClassicalForceProvider, HarmonicBond, LennardJonesType
from gqteaMD.io.xyz import read_xyz

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
BASELINE = Path(__file__).resolve().parent / "data" / "force_baseline.npz"


def _from_toml(toml: str, cell: tuple[float, float, float] | None = None):
    """Provider, system and state of an example TOML at its input geometry (cell from the file)."""
    config = load_config(EXAMPLES / toml)
    symbols, positions, _comment = read_xyz(EXAMPLES / config["input"]["xyz"])
    cell_config = config["cell"]
    lengths = cell or (float(cell_config["a"]), float(cell_config["b"]), float(cell_config["c"]))
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=Cell(*lengths))
    state = State(positions=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions))
    return _build_force_provider(config, EXAMPLES, symbols), system, state


def _mixed_box(**options):
    """125 atoms of Ar, Kr and an LJ-less type X on a jittered grid in an 18 angstrom box, with
    three bonds (as in tests/test_classical_force_provider.py)."""
    rng = np.random.default_rng(0)
    grid = np.array([[a, b, c] for a in range(5) for b in range(5) for c in range(5)], dtype=float)
    positions = (grid + 0.5) * 3.6 + rng.uniform(-0.3, 0.3, grid.shape)
    types = [("Ar", "Kr", "X")[k % 3] for k in range(len(positions))]
    system = System(types, np.full(len(positions), 39.948), Cell(18.0, 18.0, 18.0))
    state = State(positions, np.zeros_like(positions), np.zeros_like(positions))
    lj = {"Ar": LennardJonesType(0.0104, 3.40), "Kr": LennardJonesType(0.0141, 3.65)}
    bonds = [HarmonicBond(0, 1, 2.0, 3.6), HarmonicBond(5, 6, 2.0, 3.6), HarmonicBond(30, 31, 2.0, 3.6)]
    return ClassicalForceProvider(types, bonds, lj, **options), system, state


def _uff_ethanol():
    """UFF defaults on ethanol (bonds, angles, torsions, inversions detected) in a 20 angstrom box."""
    from gqteaMD.forces.uff import UFFForceProvider

    symbols, positions, _comment = read_xyz(EXAMPLES / "ethanol.xyz")
    system = System(symbols=symbols, masses=np.array(masses_for_symbols(symbols)), cell=Cell(20.0, 20.0, 20.0))
    state = State(positions=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions))
    return UFFForceProvider(cutoff_angstrom=9.0), system, state


CASES = {
    "classical_mixed_cutoff_list": lambda: _mixed_box(cutoff_angstrom=8.5),
    "classical_mixed_cutoff_plain": lambda: _mixed_box(cutoff_angstrom=8.5, use_neighbor_list=False),
    "classical_mixed_tail": lambda: _mixed_box(cutoff_angstrom=8.5, tail_correction=True),
    "classical_mixed_no_cutoff_no_exclusion": lambda: _mixed_box(exclude_bonded=False),
    "classical_water_example": lambda: _from_toml("classical_water.toml"),
    "classical_argon_example": lambda: _from_toml("classical_argon_npt.toml"),
    "uff_ethanol": _uff_ethanol,
    "uff_water_charged_example": lambda: _from_toml("uff_water_charged.toml"),
    "uff_ethene_explicit_example": lambda: _from_toml("uff_ethene_explicit_topology.toml"),
    "uff_water_box_example": lambda: _from_toml("uff_water_box_npt.toml"),
}


def compute(name: str):
    """Energy, forces and virial of one case."""
    provider, system, state = CASES[name]()
    result = provider.compute(system, state)
    return result.energy, result.forces, result.virial
