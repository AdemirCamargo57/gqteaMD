"""The NPT examples stay runnable (a few steps, in a copy of the example folder)."""

import shutil
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _set_key(lines, key, value):
    """Replace the first line that starts with `key =`; fail if the example no longer has it."""
    for index, line in enumerate(lines):
        if line.startswith(f"{key} ="):
            lines[index] = f"{key} = {value}"
            return
    raise AssertionError(f"the example has no '{key} =' line")


@pytest.mark.parametrize(
    "toml, xyz, log, steps",
    [
        ("classical_argon_npt.toml", "argon_box.xyz", "argon_npt.log", 20),
        ("uff_water_box_npt.toml", "water_box.xyz", "water_box_npt.log", 10),
        ("classical_tip3p_water_box_npt.toml", "water_box_tip3p.xyz", "tip3p_water_box_npt.log", 10),
        ("classical_ethane_opls_npt.toml", "ethane_box.xyz", "ethane_npt.log", 10),
    ],
)
def test_an_npt_example_runs(tmp_path, toml, xyz, log, steps):
    from gqteaMD.cli import run_config_command

    shutil.copy(EXAMPLES / xyz, tmp_path / xyz)
    lines = (EXAMPLES / toml).read_text(encoding="utf-8").splitlines()
    _set_key(lines, "steps", steps)
    _set_key(lines, "log_interval", 10)
    _set_key(lines, "barostat_interval", 5)
    (tmp_path / toml).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_config_command(tmp_path / toml)
    rows = (tmp_path / log).read_text().splitlines()
    header = rows[0].split()
    assert "volume_A3" in header and header[-1] == "conserved_eV"
    volumes = {row.split()[header.index("volume_A3")] for row in rows[1:]}
    assert len(volumes) > 1
