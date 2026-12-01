"""TOML loading and writing (gqteaMD.config)."""

import tomllib
from pathlib import Path

import pytest

from gqteaMD.config import dump_config, load_config

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.toml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_input_survives_writing_and_reading_back(path):
    config = load_config(path)
    assert tomllib.loads(dump_config(config)) == config


def test_tables_arrays_inline_tables_and_special_values_round_trip():
    config = {
        "velocities": [[0.0, 1.0e-8, -2.5], [1, 2, 3]],
        "input": {"xyz": "dir with space/mol.xyz"},
        "dynamics": {"timestep_fs": 0.5, "steps": 10, "thermostat": "bussi", "remove_com_motion": False},
        "force_provider": {
            "type": "classical",
            "route": "# B3LYP/6-31G(d) \"quoted\" back\\slash é",
            "bonds": [{"atoms": [0, 1], "k_ev_per_angstrom2": 45.0}, {"atoms": [0, 2], "r0_angstrom": 0.96}],
            "lennard_jones": {"O": {"epsilon_ev": 0.0067, "sigma_angstrom": 3.15}, "H-1": {"epsilon_ev": 0.0}},
        },
        "constraints": {},
        "odd key": {"inf": float("inf"), "neg": float("-inf")},
    }
    assert tomllib.loads(dump_config(config)) == config


def test_unsupported_values_are_refused():
    with pytest.raises(TypeError, match="Cannot write"):
        dump_config({"a": {"b": object()}})
