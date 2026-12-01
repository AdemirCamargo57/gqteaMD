"""The project website in docs/: links, manual anchors, scripts, the sample input, the figure
data and its captions, and the generated HTML manual (the generators: tests/test_site_tools.py)."""

import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from gqteaMD.config import load_config
from gqteaMD.io.xyz import read_xyz

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INDEX = DOCS / "index.html"
GUIDE = DOCS / "student-guide.html"
MANUAL = DOCS / "manual.html"
PAGES = ("index.html", "student-guide.html", "manual.html")
SAMPLE_INPUT = ROOT / "examples" / "xtb_ethanol_nve.toml"
SAMPLE_XYZ = ROOT / "examples" / "ethanol.xyz"
NPT_EXAMPLE = ROOT / "examples" / "classical_ethane_opls_npt.toml"
HAND_WRITTEN = ("index.html", "student-guide.html", "style.css", "app.js", "icon.svg", "trajectory.json", ".nojekyll")
SITE_FILES = (*HAND_WRITTEN, "manual.html", "USER_MANUAL.md")
BEGIN = "<!-- energy-svg:begin -->"
END = "<!-- energy-svg:end -->"
FONT_HOSTS = ("https://fonts.googleapis.com", "https://fonts.gstatic.com")

sys.path.insert(0, str(ROOT / "tools" / "site"))
import make_manual  # noqa: E402


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str, str]] = []  # (tag, attribute, value)
        self.ids: set[str] = set()
        self.scripts: list[str | None] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        for name in ("href", "src"):
            if a.get(name):
                self.links.append((tag, name, a[name]))
        if tag == "script":
            self.scripts.append(a.get("src"))


def _parse(name: str) -> _Page:
    page = _Page()
    page.feed((DOCS / name).read_text(encoding="utf-8"))
    return page


def _figure_data() -> dict[str, str]:
    text = INDEX.read_text(encoding="utf-8")
    svg = text[text.index(BEGIN) : text.index(END)]
    return dict(re.findall(r'data-([a-z-]+)="([^"]*)"', svg))


@pytest.fixture(scope="module")
def manual_ids() -> set[str]:
    return _parse("manual.html").ids


def test_every_site_file_exists():
    for name in SITE_FILES:
        assert (DOCS / name).is_file(), name


@pytest.mark.parametrize("name", PAGES)
def test_local_links_exist(name):
    for _tag, _attr, value in _parse(name).links:
        if value.startswith(("http://", "https://", "mailto:", "#")):
            continue
        assert (DOCS / value.split("#")[0]).is_file(), f"{name}: {value}"


@pytest.mark.parametrize("name", PAGES)
def test_fragment_links_have_targets(name):
    page = _parse(name)
    for _tag, _attr, value in page.links:
        if value.startswith("#") and value != "#top":
            assert value[1:] in page.ids, f"{name}: {value}"


@pytest.mark.parametrize("name", ("index.html", "student-guide.html"))
def test_links_to_manual_sections_have_targets(name, manual_ids):
    for _tag, _attr, value in _parse(name).links:
        if value.startswith("manual.html#"):
            assert value.split("#", 1)[1] in manual_ids, f"{name}: {value}"


def test_only_app_js_and_the_fonts_are_loaded():
    page = _parse("index.html")
    assert page.scripts == ["app.js"]
    for tag, _attr, value in page.links:
        if tag == "link" and value.startswith("http"):
            assert value.startswith(FONT_HOSTS), value


@pytest.mark.parametrize("name", ("student-guide.html", "manual.html"))
def test_the_other_pages_load_no_script(name):
    assert _parse(name).scripts == []


@pytest.mark.parametrize("name", PAGES)
def test_the_pages_link_to_the_license_and_the_home_page(name):
    links = {value for _tag, _attr, value in _parse(name).links}
    assert "https://github.com/AdemirCamargo57/gqteaMD/blob/main/LICENSE" in links
    assert name == "index.html" or "index.html" in links


def test_the_license_file_is_mit():
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_the_sample_input_is_the_example_file():
    text = INDEX.read_text(encoding="utf-8")
    shown = html.unescape(re.search(r'input-sample">\s*<pre><code>(.*?)</code></pre>', text, re.S).group(1))
    assert shown == SAMPLE_INPUT.read_text(encoding="utf-8").rstrip("\n")


def test_the_npt_excerpt_is_taken_from_the_ethane_example():
    """Every line of the abridged ethane input on the home page is a line of the example file, and its
    tables appear there in the same order."""
    text = INDEX.read_text(encoding="utf-8")
    shown = html.unescape(re.search(r'input-excerpt">\s*<pre><code>(.*?)</code></pre>', text, re.S).group(1))
    example = NPT_EXAMPLE.read_text(encoding="utf-8").splitlines()
    lines = [line for line in shown.splitlines() if line and not line.startswith("# Abridged from")]
    assert lines
    position = -1
    for line in lines:
        assert line in example, line
        if line.startswith("["):
            assert example.index(line) > position, line
            position = example.index(line)


def test_the_sample_input_is_a_valid_nve_xtb_run():
    config = load_config(SAMPLE_INPUT)
    assert config["force_provider"]["type"] == "xtb"
    assert "thermostat" not in config["dynamics"]
    assert (SAMPLE_INPUT.parent / config["input"]["xyz"]) == SAMPLE_XYZ


def test_the_trajectory_data_starts_at_the_example_geometry():
    data = json.loads((DOCS / "trajectory.json").read_text(encoding="utf-8"))
    symbols, positions, _comment = read_xyz(SAMPLE_XYZ)
    figure = _figure_data()
    assert data["symbols"] == symbols
    assert len(data["time_fs"]) == len(data["positions_angstrom"])
    assert data["time_fs"][0] == 0.0
    assert data["time_fs"][-1] == float(figure["duration-fs"])
    np.testing.assert_allclose(data["positions_angstrom"][0], positions, atol=1.0e-3)


def test_the_energy_figure_matches_the_sample_input():
    config = load_config(SAMPLE_INPUT)["dynamics"]
    figure = _figure_data()
    assert int(figure["steps"]) == config["steps"]
    assert float(figure["dt-fs"]) == config["timestep_fs"]
    assert float(figure["initial-temperature-k"]) == config["temperature_K"]


def test_the_captions_quote_the_figure_numbers():
    text = INDEX.read_text(encoding="utf-8")
    figure = _figure_data()
    energy_caption = text[text.index(END) :].split("</figcaption>")[0]
    for value in (figure["total-range-mev"], figure["total-drift-mev"], figure["kinetic-mean-mev"],
                  figure["mean-temperature-k"], figure["steps"], figure["dt-fs"]):
        assert value in energy_caption, value
    hero = text[text.index('class="hero-figure"') :].split("</figcaption>")[0]
    assert f"averages {figure['mean-temperature-k']} K" in hero
    assert f"velocities drawn at {figure['initial-temperature-k']} K" in hero
    assert f"total energy within {figure['total-range-mev']} meV" in text


def test_the_manual_is_up_to_date_and_its_copy_is_the_markdown():
    assert make_manual.main(["--check"]) == 0
    assert (DOCS / "USER_MANUAL.md").read_bytes() == (ROOT / "USER_MANUAL.md").read_bytes()


def test_no_personal_path_in_the_hand_written_site_files():
    """No path of a developer's machine; the generated manual quotes example paths on purpose."""
    for name in HAND_WRITTEN:
        text = (DOCS / name).read_text(encoding="utf-8")
        for pattern in ("/home/", "/mnt/c/Users", "C:\\Users", "C:/Users", "OneDrive", "AppData"):
            assert pattern not in text, f"{name}: {pattern}"
