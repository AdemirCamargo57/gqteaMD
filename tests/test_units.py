import pytest

from gqteaMD.core import units


def test_molar_energy_units():
    """1 eV = 96.485332123 kJ/mol = 23.0605478 kcal/mol (CODATA 2018: e N_A / 1000)."""
    # The kcal constant is the long-standing UFF literal, kept so UFF numbers do not move; it is
    # 2.6e-7 (relative) away from the CODATA value, hence the loose tolerance.
    assert units.KJ_PER_MOL_TO_EV * 96.48533212331 == pytest.approx(1.0, rel=1e-6)
    assert units.KCAL_PER_MOL_TO_EV == pytest.approx(4.184 * units.KJ_PER_MOL_TO_EV, rel=1e-15)


def test_uff_parameters_reexport_the_same_kcal_constant():
    from gqteaMD.forces import uff_parameters

    assert uff_parameters.KCAL_PER_MOL_TO_EV is units.KCAL_PER_MOL_TO_EV
