"""Type tables of the classical force field: wildcard matching for dihedrals and impropers."""

import numpy as np
import pytest

from gqteaMD.forces.classical_types import ClassicalTypeTables, match_torsion

T1 = ((0.1, 3, 0.0),)
T2 = ((0.2, 1, np.pi),)
T3 = ((0.3, 2, np.pi),)


def test_exact_key_matches_in_either_direction_for_dihedrals():
    table = {("HC", "CT", "CT", "OH"): T1}
    assert match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T1
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "improper_types", reverse=False) is None


def test_the_most_specific_key_wins():
    table = {("X", "CT", "CT", "X"): T1, ("HC", "CT", "CT", "X"): T2, ("HC", "CT", "CT", "HC"): T3}
    assert match_torsion(table, ("HC", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T3
    assert match_torsion(table, ("OH", "CT", "CT", "HC"), "dihedral_types", reverse=True) == T2
    assert match_torsion(table, ("OH", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1


def test_a_tie_between_two_keys_is_an_error():
    table = {("HC", "CT", "CT", "X"): T1, ("X", "CT", "CT", "OH"): T2}
    with pytest.raises(ValueError, match="Classical dihedral_types: HC-CT-CT-X and X-CT-CT-OH match HC-CT-CT-OH equally well"):
        match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True)


def test_a_symmetric_key_matching_both_directions_is_not_a_tie():
    table = {("X", "CT", "CT", "X"): T1}
    assert match_torsion(table, ("HC", "CT", "CT", "OH"), "dihedral_types", reverse=True) == T1


def test_no_table_or_no_match_gives_none():
    assert match_torsion(None, ("A", "B", "C", "D"), "dihedral_types", reverse=True) is None
    assert match_torsion({("A", "B", "C", "E"): T1}, ("A", "B", "C", "D"), "dihedral_types", reverse=True) is None


def test_tables_methods():
    tables = ClassicalTypeTables(dihedral_types={("X", "CT", "CT", "X"): T1}, improper_types={("X", "X", "C", "O"): T2})
    assert tables.dihedral("HC", "CT", "CT", "HC") == T1
    assert tables.improper("CT", "N", "C", "O") == T2
    assert tables.improper("O", "N", "C", "CT") is None
    assert ClassicalTypeTables().dihedral("A", "B", "C", "D") is None
    assert tables.missing_dihedrals == "error"


def test_classical_module_still_exports_the_tables():
    from gqteaMD.forces import classical, classical_types

    assert classical.ClassicalTypeTables is classical_types.ClassicalTypeTables
