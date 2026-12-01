"""The classical [force_provider] TOML table: units, type tables, the compatibility rule."""

import numpy as np
import pytest

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.units import KCAL_PER_MOL_TO_EV, KJ_PER_MOL_TO_EV
from gqteaMD.forces.classical_params import build_classical_provider

WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])
SYMBOLS = ["O", "H", "H"] * 2


def _system_state():
    second = WATER @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + [3.1, 0.4, 0.3]
    positions = np.vstack([WATER * [1.03, 0.98, 1.0], second]) + 5.0
    system = System(SYMBOLS, np.array([15.999, 1.008, 1.008] * 2), Cell(20.0, 20.0, 20.0))
    return system, State(positions, np.zeros_like(positions), np.zeros_like(positions))


def _tip3p(unit="kcal/mol", factor=1.0):
    """Flexible TIP3P in the given unit: factor converts kcal/mol values into that unit."""
    return {
        "type": "classical", "energy_unit": unit, "atom_types": {"repeat": ["OW", "HW", "HW"]},
        "detect_bonds": True, "type_charges": {"OW": -0.834, "HW": 0.417},
        "lennard_jones": {"OW": {"epsilon": 0.1521 * factor, "sigma_angstrom": 3.1507}},
        "bond_types": {"OW-HW": {"k": 1106.0 * factor, "r0": 0.9572}},
        "angle_types": {"HW-OW-HW": {"k": 200.0 * factor, "theta0": 104.52}},
    }


def test_energy_units_give_the_same_forces():
    system, state = _system_state()
    results = [
        build_classical_provider(_tip3p("kcal/mol"), SYMBOLS).compute(system, state),
        build_classical_provider(_tip3p("kJ/mol", 4.184), SYMBOLS).compute(system, state),
        build_classical_provider(_tip3p("eV", KCAL_PER_MOL_TO_EV), SYMBOLS).compute(system, state),
    ]
    for other in results[1:]:
        assert other.energy == pytest.approx(results[0].energy, rel=1e-12)
        np.testing.assert_allclose(other.forces, results[0].forces, rtol=1e-11, atol=1e-12)


def test_tip3p_table_reads_to_internal_units():
    provider = build_classical_provider(_tip3p(), SYMBOLS)
    assert provider.atom_types == ["OW", "HW", "HW"] * 2
    assert provider.nonbonded_exclusions == "exclude_12_13"
    assert provider.lj_14_scale == 0.5 and provider.electrostatic_14_scale == 0.5
    k, r0 = provider.type_tables.bond("HW", "OW")
    assert k == pytest.approx(1106.0 * KCAL_PER_MOL_TO_EV) and r0 == 0.9572
    k, theta0 = provider.type_tables.angle("HW", "OW", "HW")
    assert k == pytest.approx(200.0 * KCAL_PER_MOL_TO_EV) and theta0 == pytest.approx(np.radians(104.52))
    assert provider.lennard_jones["OW"].epsilon_ev == pytest.approx(0.1521 * KCAL_PER_MOL_TO_EV)
    assert list(provider.charges) == [-0.834, 0.417, 0.417] * 2
    assert KJ_PER_MOL_TO_EV < KCAL_PER_MOL_TO_EV


def test_a_legacy_table_stays_legacy():
    config = {"type": "classical", "exclude_bonded": False,
              "bonds": [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0, "r0_angstrom": 0.9572}],
              "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}}
    provider = build_classical_provider(config, SYMBOLS)
    assert provider.nonbonded_exclusions is None and provider.exclude_bonded is False
    assert provider.bonds[0].k_ev_per_angstrom2 == 45.0


@pytest.mark.parametrize(
    "change, message",
    [
        ({"energy_unit": "hartree"}, 'Classical energy_unit must be "eV", "kcal/mol" or "kJ/mol"'),
        ({"dihedral_types": {}}, "Classical dihedral_types is not supported yet"),
        ({"exclude_bonded": True}, "Classical exclude_bonded is the old switch"),
        ({"atom_types": {"repeat": ["OW", "HW", "HW", "HW"]}}, "Classical atom_types repeat of 4 types does not divide the 6 atoms"),
        ({"atom_types": {"pattern": ["OW"]}}, r"Classical atom_types must be a list or \{ repeat"),
        ({"charges": [0.0] * 6}, "Classical charges and type_charges cannot both be given"),
        ({"type_charges": {"OW": -0.834}}, "Classical type_charges has no charge for atom type HW"),
        ({"bond_types": {"OW-HW": {"k": 1.0, "k_ev_per_angstrom2": 1.0, "r0": 1.0}}}, "give k or k_ev_per_angstrom2, not both"),
        ({"bond_types": {"OW-HW": {"k": 1.0}}}, 'Classical bond_types."OW-HW" needs k and r0'),
        ({"bond_types": {"OW-HW": {"k": 1.0, "r0": 1.0}, "HW-OW": {"k": 1.0, "r0": 1.0}}}, "Classical bond_types has both"),
        ({"bond_types": {"OW": {"k": 1.0, "r0": 1.0}}}, 'Classical bond_types key "OW" must name two atom types'),
        ({"angle_types": {"HW-OW-HW": {"k": 1.0}}}, 'Classical angle_types."HW-OW-HW" needs k and theta0'),
        ({"lennard_jones": {"OW": {"epsilon": 0.1, "epsilon_ev": 0.1, "sigma_angstrom": 3.0}}}, "give epsilon or epsilon_ev, not both"),
    ],
)
def test_bad_tables_are_refused(change, message):
    config = _tip3p()
    config.update(change)
    with pytest.raises(ValueError, match=message):
        build_classical_provider(config, SYMBOLS)


def test_bond_entries_without_parameters_use_the_type_table():
    config = _tip3p()
    del config["detect_bonds"]
    config["bonds"] = [{"atoms": [0, 1]}, {"atoms": [0, 2]}, {"atoms": [3, 4]}, {"atoms": [3, 5]}]
    system, state = _system_state()
    listed = build_classical_provider(config, SYMBOLS).compute(system, state)
    detected = build_classical_provider(_tip3p(), SYMBOLS).compute(system, state)
    assert listed.energy == pytest.approx(detected.energy, rel=1e-12)


def test_half_given_bond_is_refused():
    config = _tip3p()
    del config["detect_bonds"]
    config["bonds"] = [{"atoms": [0, 1], "k": 1.0}]
    with pytest.raises(ValueError, match="Classical bond 0-1 needs both a force constant and r0, or neither"):
        build_classical_provider(config, SYMBOLS)


def test_nonzero_total_charge_prints_a_note(capsys):
    config = _tip3p()
    config["type_charges"] = {"OW": -0.8, "HW": 0.417}
    build_classical_provider(config, SYMBOLS)
    assert "Note: the classical charges sum to +0.068000 e, not zero" in capsys.readouterr().err


def test_old_keys_stay_in_ev_whatever_the_energy_unit():
    config = _tip3p("kcal/mol")
    del config["detect_bonds"]
    config["bonds"] = [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0, "r0_angstrom": 0.96}]
    config["bond_types"] = {"OW-HW": {"k_ev_per_angstrom2": 40.0, "r0_angstrom": 0.95}}
    config["lennard_jones"] = {"OW": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.15}}
    provider = build_classical_provider(config, SYMBOLS)
    assert provider.bonds[0].k_ev_per_angstrom2 == 45.0 and provider.bonds[0].r0_angstrom == 0.96
    assert provider.type_tables.bond("OW", "HW") == (40.0, 0.95)
    assert provider.lennard_jones["OW"].epsilon_ev == 0.0067


@pytest.mark.parametrize(
    "change, message",
    [
        ({"bonds": [{"atoms": [0, 1], "k": 1.0, "r0": 1.0, "r0_angstrom": 1.0}]}, "give r0 or r0_angstrom, not both"),
        ({"angle_types": {"HW-OW-HW": {"k": 1.0, "theta0": 100.0}, "HW-OW-OW": {"k": 1.0, "theta0": 100.0},
                          "OW-OW-HW": {"k": 1.0, "theta0": 100.0}}}, "Classical angle_types has both"),
        ({"angle_types": {"HW-OW": {"k": 1.0, "theta0": 100.0}}}, 'Classical angle_types key "HW-OW" must name three'),
        ({"charges": [0.0] * 5, "type_charges": None}, "Classical charges length must match the number of atoms"),
        ({"lennard_jones": {"OW": {"sigma_angstrom": 3.0}}}, "Classical lennard_jones.OW needs epsilon or epsilon_ev"),
        ({"lennard_jones": {"OW": {"epsilon": 0.1}}}, "Classical lennard_jones.OW needs sigma_angstrom"),
        ({"atom_types": {"repeat": "OW"}}, r"Classical atom_types must be a list or \{ repeat"),
        ({"bond_types": {"OW-HW": 1.0}}, 'Classical bond_types."OW-HW" must be a table'),
        ({"angle_types": 1.0}, "Classical angle_types must be a table"),
        ({"lennard_jones": {"OW": 1.0}}, "Classical lennard_jones.OW must be a table"),
    ],
)
def test_more_malformed_tables_are_refused(change, message):
    config = _tip3p()
    config.update(change)
    if config.get("type_charges", 0) is None:
        del config["type_charges"]
    with pytest.raises(ValueError, match=message):
        build_classical_provider(config, SYMBOLS)


def test_angle_types_in_both_directions_are_refused_directly():
    config = _tip3p()
    config["angle_types"] = {"HW-OW-NA": {"k": 1.0, "theta0": 100.0}, "NA-OW-HW": {"k": 1.0, "theta0": 100.0}}
    with pytest.raises(ValueError, match="Classical angle_types has both HW-OW-NA and NA-OW-HW"):
        build_classical_provider(config, SYMBOLS)


def test_legacy_exclude_bonded_string_is_parsed():
    config = {"type": "classical", "exclude_bonded": "false"}
    assert build_classical_provider(config, SYMBOLS).exclude_bonded is False


def test_neutral_charges_print_no_note_and_per_atom_charges_pass_through(capsys):
    config = _tip3p()
    del config["type_charges"]
    config["charges"] = [-0.834, 0.417, 0.417, -0.5, 0.25, 0.25]
    provider = build_classical_provider(config, SYMBOLS)
    assert list(provider.charges) == [-0.834, 0.417, 0.417, -0.5, 0.25, 0.25]
    assert "Note:" not in capsys.readouterr().err


@pytest.mark.parametrize("key, value", [("coulomb", "dsf"), ("coulomb", "plain"), ("dsf_alpha_per_angstrom", 0.3)])
def test_coulomb_options_without_charges_are_refused(key, value):
    config = _tip3p()
    del config["type_charges"]
    config[key] = value
    config["cutoff_angstrom"] = 8.0
    with pytest.raises(ValueError, match="Classical coulomb and dsf_alpha_per_angstrom need charges or type_charges"):
        build_classical_provider(config, SYMBOLS)
    config["charges"] = [0.0] * 6  # with charges the same table is fine
    build_classical_provider(config, SYMBOLS)


LEGACY_NOTE = (
    "Note: this classical table has no force-field keys (angle_types, charges, type_charges, nonbonded_exclusions, "
    "lj_14_scale, electrostatic_14_scale), so it runs in the old mode: only bonded pairs are excluded, "
    "with no 1-4 scaling"
)


@pytest.mark.parametrize(
    "extra", [{"bond_types": {"OW-HW": {"k": 1.0, "r0": 1.0}}}, {"detect_bonds": True}, {"energy_unit": "kcal/mol"},
              {"combining_rule": "geometric"}],
)
def test_a_legacy_table_with_new_style_keys_prints_the_old_mode_note(extra, capsys):
    config = {"type": "classical", "lennard_jones": {"OW": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}, **extra}
    build_classical_provider(config, SYMBOLS)
    assert LEGACY_NOTE in capsys.readouterr().err


def test_legacy_tables_with_only_the_old_keys_and_force_field_tables_print_no_note(capsys):
    config = {"type": "classical", "exclude_bonded": False,
              "bonds": [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0, "r0_angstrom": 0.9572}],
              "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}}
    build_classical_provider(config, SYMBOLS)
    build_classical_provider(_tip3p(), SYMBOLS)
    assert "old mode" not in capsys.readouterr().err


def test_lj_cutoff_mode_is_read_in_both_modes():
    config = _tip3p()
    config.update({"cutoff_angstrom": 6.0, "lj_cutoff_mode": "shift"})
    assert build_classical_provider(config, SYMBOLS).lj_cutoff_mode == "shift"
    legacy = {"type": "classical", "cutoff_angstrom": 6.0, "lj_cutoff_mode": "shift",
              "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.1507}}}
    provider = build_classical_provider(legacy, SYMBOLS)
    assert provider.lj_cutoff_mode == "shift" and provider.nonbonded_exclusions is None
