#!/usr/bin/env bash
# Clean-install check of a gqteaMD release (docs/development.md, "Making a release").
#
# Usage, in WSL or Linux with gqteamd-dev active, from the repository:
#   tools/release/clean_install_check.sh VERSION [LOCK_FILE]
# Builds the wheel from a clean clone of HEAD, installs it (not editable, --no-deps) into a
# fresh environment created from the lock file, checks the version line, and reruns the
# website's example (examples/xtb_ethanol_nve.toml) from outside the repository: the run must
# reproduce the numbers of the energy figure in docs/index.html. Everything goes under
# ${RELEASE_CHECK_ROOT:-$HOME/release_check}/VERSION. Exit 0 and PASS when every check passes.
set -euo pipefail
trap 'echo "FAIL: set-up step failed at line $LINENO" >&2' ERR

version="${1:?usage: clean_install_check.sh VERSION [LOCK_FILE]}"
repo="$(git rev-parse --show-toplevel)"
lock="${2:-$repo/environment.lock.txt}"
base="${RELEASE_CHECK_ROOT:-$HOME/release_check}/$version"

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# `conda` is a shell function in an interactive shell; a script uses the executable it names
conda="${CONDA_EXE:-conda}"
command -v "$conda" >/dev/null || fail "conda not found: activate gqteamd-dev"

# 1. the version at HEAD and a clean tree
head="$(git -C "$repo" rev-parse HEAD)"
source_version="$(git -C "$repo" show HEAD:pyproject.toml | sed -n 's/^version = "\(.*\)"$/\1/p')"
[ "$source_version" = "$version" ] || fail "VERSION $version differs from pyproject.toml $source_version at HEAD"
[ -z "$(git -C "$repo" status --porcelain)" ] || fail "the working tree of $repo is not clean"
[ -f "$lock" ] || fail "no lock file $lock"
lock="$(realpath "$lock")"
python -c "import setuptools, wheel" 2>/dev/null || fail "setuptools or wheel missing: activate gqteamd-dev"
[ ! -e "$base" ] || fail "$base exists; move it aside first"

# 2. a clean clone of HEAD and the wheel
mkdir -p "$base"
echo "clone $head into $base/src"
git clone --quiet "$repo" "$base/src"
git -C "$base/src" checkout --quiet "$head"
(cd "$base/src" && pip wheel . --no-deps --no-build-isolation --quiet -w "$base/dist")
wheel="$base/dist/gqteamd-$version-py3-none-any.whl"
[ -f "$wheel" ] || fail "the wheel $wheel was not built"
echo "built $wheel"

# 3. a fresh environment from the lock file, and the wheel installed into it
echo "create $base/env from $lock"
"$conda" create --yes --quiet -p "$base/env" --file "$lock" >/dev/null
"$conda" run -p "$base/env" pip install --no-deps --quiet "$wheel"

# 4 and 5. the version line, and the website's run from outside the repository
mkdir -p "$base/project"
cp "$base/src/examples/ethanol.xyz" "$base/src/examples/xtb_ethanol_nve.toml" "$base/project/"
cd "$base/project"
version_line="$("$conda" run -p "$base/env" gqteaMD --version)" || version_line=""
echo "version line: $version_line"
echo "run xtb_ethanol_nve.toml (output: $base/project/run.out)"
run_exit=0
"$conda" run -p "$base/env" gqteaMD run xtb_ethanol_nve.toml > run.out 2>&1 || run_exit=$?

# 6. the verdict
trap - ERR
python - "$version" "$version_line" "$run_exit" "$base" "$base/src/docs/index.html" <<'EOF'
import re
import sys
import zipfile
from pathlib import Path

version, version_line, run_exit, base, index = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
failures = []
if version_line.strip() != f"gqteaMD {version}":
    failures.append(f"version line {version_line!r} is not 'gqteaMD {version}'")
names = zipfile.ZipFile(base / "dist" / f"gqteamd-{version}-py3-none-any.whl").namelist()
if not any(n.endswith("licenses/LICENSE") for n in names):
    failures.append("the wheel carries no LICENSE")
if any(n.startswith(("tests/", "tools/", "docs/")) for n in names):
    failures.append("the wheel carries tests, tools or docs")
if run_exit != 0:
    failures.append(f"the example run exited with {run_exit}")
else:
    rows = [line.split() for line in (base / "project" / "ethanol_md.log").read_text().splitlines()[1:]]
    total = [float(r[4]) for r in rows]
    temperature = [float(r[5]) for r in rows]
    svg = Path(index).read_text(encoding="utf-8")
    figure = dict(re.findall(r'data-([a-z-]+)="([^"]*)"', svg[svg.index("energy-svg:begin"):]))
    measured = {
        "steps": str(len(rows) - 1),
        "total-range-mev": f"{(max(total) - min(total)) * 1000:.1f}",
        "mean-temperature-k": f"{sum(temperature) / len(temperature):.0f}",
    }
    for key, value in measured.items():
        if figure.get(key) != value:
            failures.append(f"{key}: the run gives {value}, the website figure says {figure.get(key)}")
for failure in failures:
    print(f"FAIL: {failure}", file=sys.stderr)
if not failures:
    print(f"PASS: gqteaMD {version} installs from its wheel and the lock file, and reproduces the website's run")
sys.exit(1 if failures else 0)
EOF
