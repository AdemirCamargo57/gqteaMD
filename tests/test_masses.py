"""Tests for the built-in atomic mass table."""

import pytest

from gqteaMD.core.masses import ATOMIC_MASSES, masses_for_symbols


def test_table_covers_elements_1_to_118_with_positive_masses():
    """Every element up to oganesson has a positive mass."""
    assert len(ATOMIC_MASSES) == 118
    assert all(mass > 0.0 for mass in ATOMIC_MASSES.values())


def test_mass_decreases_with_atomic_number_only_at_known_inversions():
    """Mass grows with Z except at the known inversions, a guard against a misplaced entry.

    Ar/K, Co/Ni and Te/I are the classic ones; the others involve elements whose table
    value is the mass of their longest-lived isotope.
    """
    symbols = list(ATOMIC_MASSES)
    masses = list(ATOMIC_MASSES.values())
    inversions = [
        (symbols[index], symbols[index + 1])
        for index in range(len(masses) - 1)
        if masses[index + 1] < masses[index]
    ]
    assert inversions == [
        ("Ar", "K"), ("Co", "Ni"), ("Te", "I"), ("Th", "Pa"), ("U", "Np"),
        ("Pu", "Am"), ("Cm", "Bk"), ("Sg", "Bh"), ("Bh", "Hs"),
    ]


def test_masses_for_symbols_keeps_order():
    """Masses are returned in the order of the symbols."""
    assert masses_for_symbols(["O", "H", "Se", "Pt"]) == [15.999, 1.00784, 78.971, 195.084]


def test_unknown_symbol_is_a_clear_error():
    """A symbol that is not an element raises a clear error."""
    with pytest.raises(ValueError, match="No built-in atomic mass for element 'Xx'"):
        masses_for_symbols(["Xx"])


def test_table_matches_ase_iupac_2016():
    """The table agrees with ASE's IUPAC 2016 data (hydrogen within its IUPAC interval)."""
    data = pytest.importorskip("ase.data")
    for atomic_number, symbol in enumerate(data.chemical_symbols[1:119], start=1):
        reference = float(data.atomic_masses_iupac2016[atomic_number])
        if symbol == "H":
            assert 1.00784 <= ATOMIC_MASSES[symbol] <= 1.00811
        else:
            assert ATOMIC_MASSES[symbol] == pytest.approx(reference, abs=1.0e-9), symbol
