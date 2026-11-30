"""The website generators: tools/site/make_manual.py and tools/site/make_figures.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "site"))
import make_figures as mf  # noqa: E402
import make_manual as mm  # noqa: E402


# --- make_manual --------------------------------------------------------------------------

def test_github_anchors_follow_githubs_rule():
    seen: dict[str, int] = {}
    assert mm.github_slug("12. xTB Force Provider", seen) == "12-xtb-force-provider"
    assert mm.github_slug("`[input]`", seen) == "input"
    assert mm.github_slug("On Windows: Use WSL", seen) == "on-windows-use-wsl"
    assert mm.github_slug("On Windows: Use WSL", seen) == "on-windows-use-wsl-1"


def test_links_headings_tables_and_raw_html():
    markdown = (
        "# Title\n\n## 2. Install\n\nSee [the box](#2-install), [a file](docs/development.md) and "
        "[the manual](USER_MANUAL.md#2-install).\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<b>raw</b>\n"
    )
    title, body = mm.body_html(markdown)
    assert title == "Title"
    assert '<h2 id="2-install">2. Install</h2>' in body
    assert 'href="#2-install"' in body
    assert f'href="{mm.REPO_BLOB}docs/development.md"' in body
    assert '<div class="table-scroll">' in body
    assert "&lt;b&gt;raw&lt;/b&gt;" in body


def test_check_mode_reports_a_stale_page(tmp_path, monkeypatch, capsys):
    source = tmp_path / "USER_MANUAL.md"
    source.write_text("# Manual\n\ntext\n", encoding="utf-8")
    monkeypatch.setattr(mm, "SOURCE", source)
    monkeypatch.setattr(mm, "TARGET", tmp_path / "docs" / "manual.html")
    monkeypatch.setattr(mm, "MARKDOWN_COPY", tmp_path / "docs" / "USER_MANUAL.md")
    assert mm.main(["--check"]) == 1
    assert mm.main([]) == 0
    assert mm.main(["--check"]) == 0
    source.write_text("# Manual\n\nchanged\n", encoding="utf-8")
    assert mm.main(["--check"]) == 1
    assert "out of date" in capsys.readouterr().err


# --- make_figures -------------------------------------------------------------------------

def _write_run(folder: Path, steps: int = 8, dt: float = 0.5) -> None:
    """A tiny fake gqteaMD run: two atoms, a log with exactly conserved total energy."""
    frames = []
    log = ["    step          time_fs     potential_eV       kinetic_eV         total_eV    temperature_K            CPU_s"]
    for step in range(steps + 1):
        t = step * dt
        x = 0.74 + 0.01 * np.sin(t)
        frames.append(f"2\nstep={step} time_fs={t:.8f} energy_eV=0.0\nH 0.0 0.0 0.0 0 0 0\nH {x:.6f} 0.0 0.0 0 0 0\n")
        kinetic = 0.05 * np.cos(t) ** 2
        log.append(f"{step:8d} {t:16.8f} {-1.0 + 0.05 - kinetic:16.8f} {kinetic:16.8f} {-0.95:16.8f} {300.0 * np.cos(t) ** 2:16.8f} 0.0")
    (folder / "ethanol_traj.xyz").write_text("".join(frames), encoding="utf-8")
    (folder / "ethanol_md.log").write_text("\n".join(log) + "\n", encoding="utf-8")


def test_trajectory_record_keeps_every_two_fs_and_the_last_frame(tmp_path):
    _write_run(tmp_path, steps=9)
    symbols, times, positions = mf.read_trajectory(tmp_path / "ethanol_traj.xyz")
    record = mf.trajectory_record(symbols, times, positions)
    assert symbols == ["H", "H"]
    assert record["time_fs"] == [0.0, 2.0, 4.0, 4.5]
    assert len(record["positions_angstrom"]) == 4


def test_energy_summary_and_figure(tmp_path):
    _write_run(tmp_path)
    log = mf.read_log(tmp_path / "ethanol_md.log")
    summary = mf.energy_summary(log)
    assert summary["steps"] == 8 and summary["dt_fs"] == 0.5 and summary["duration_fs"] == 4.0
    assert summary["total_range_mev"] == pytest.approx(0.0) and summary["total_drift_mev"] == pytest.approx(0.0)
    svg = mf.energy_svg(log)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'data-steps="8"' in svg and svg.count("<polyline") == 3


def test_splice_needs_both_markers_once():
    page = f"a\n{mf.BEGIN}\nold\n{mf.END}\nb"
    assert mf.splice(page, "<svg/>") == f"a\n{mf.BEGIN}\n<svg/>\n{mf.END}\nb"
    with pytest.raises(ValueError, match="once each"):
        mf.splice("no markers", "<svg/>")


def test_main_writes_both_figures(tmp_path):
    run = tmp_path / "run"
    docs = tmp_path / "docs"
    run.mkdir()
    docs.mkdir()
    _write_run(run)
    (docs / "index.html").write_text(f"<p>{mf.BEGIN}\n{mf.END}</p>\n", encoding="utf-8")
    assert mf.main([str(run), "--docs", str(docs)]) == 0
    assert json.loads((docs / "trajectory.json").read_text(encoding="utf-8"))["symbols"] == ["H", "H"]
    assert "<polyline" in (docs / "index.html").read_text(encoding="utf-8")
