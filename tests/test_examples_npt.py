"""The NPT examples stay runnable (a few steps, in a copy of the example folder)."""

import shutil
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "toml, xyz, log, steps",
    [
        ("classical_argon_npt.toml", "argon_box.xyz", "argon_npt.log", 20),
        ("uff_water_box_npt.toml", "water_box.xyz", "water_box_npt.log", 10),
    ],
)
def test_an_npt_example_runs(tmp_path, toml, xyz, log, steps):
    from gqteaMD.cli import run_config_command

    shutil.copy(EXAMPLES / xyz, tmp_path / xyz)
    text = (EXAMPLES / toml).read_text(encoding="utf-8")
    lines = [f"steps = {steps}" if line.startswith("steps =") else line for line in text.splitlines()]
    lines = [f"log_interval = 10" if line.startswith("log_interval =") else line for line in lines]
    lines = [f"barostat_interval = 5" if line.startswith("barostat_interval =") else line for line in lines]
    (tmp_path / toml).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_config_command(tmp_path / toml)
    rows = (tmp_path / log).read_text().splitlines()
    header = rows[0].split()
    assert "volume_A3" in header and header[-1] == "conserved_eV"
    volumes = {row.split()[header.index("volume_A3")] for row in rows[1:]}
    assert len(volumes) > 1
