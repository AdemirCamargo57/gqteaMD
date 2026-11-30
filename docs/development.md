# Developer guide

## Where things live
- Source: `C:\gqteaMD\venv\src` = `/mnt/c/gqteaMD/venv/src` in WSL.
- Run everything (tests, `gqteaMD`) **inside WSL (Oracle Linux 9)** or on an Oracle Linux
  workstation or cluster. gqteaMD is Linux-only: `gqteaMD` exits with an error on any other
  platform, and the test suite runs only on Linux.
- The conda environment lives in WSL (`~/miniforge3/envs/gqteamd-dev`), never in the Windows
  folder. The old Windows `venv` was removed; only `src` is left in `C:\gqteaMD\venv`.
- Keep MD runs and large outputs on the Linux disk, for example `~/gqteaMD-runs/`.

## One-time setup (WSL)
```bash
# WSL has Miniforge conda. (micromamba works the same way: replace `conda` by `micromamba`.)
cd /mnt/c/gqteaMD/venv/src
conda env create -f environment.yml
conda activate gqteamd-dev
pip install -e . --no-deps
git config core.autocrlf false
git config core.filemode false
```
`environment.yml` pins Python 3.12 and lists the conda-forge packages: numpy, cclib, ase, the
`xtb` executable, xtb-python and pytest (plus setuptools/wheel for the editable install).
Gaussian 16 is not a conda package; source `g16.profile` (in `~/.bashrc`) so `g16` is on `PATH`.

After changing `version` or the entry point in `pyproject.toml`, run `pip install -e . --no-deps`
again: the installed metadata (and `gqteaMD --version`) keeps the old values until then.

`.gitattributes` keeps every text file LF (`* text=auto eol=lf`), so Windows Git and WSL Git
check out the same bytes.

## Daily workflow
```bash
git switch -c feat/<topic>
python -m pytest              # everything, including the real xTB and Gaussian tests
python -m pytest -rs          # also lists skipped tests and why (e.g. g16 not on PATH)
```
The real-program tests skip themselves when their program is missing: xTB (executable and
xtb-python) comes with the environment, Gaussian only where `g16` is on `PATH`.

## Line endings and the Windows GUI
The Windows input builder (`gqteaMDinputBuilder.py`, in the separate gqteaWinToga repository)
writes the TOML files; they are run here, in Linux. When the TOML schema changes, keep that
builder in sync (see CLAUDE.md).

## Continuous integration
`.github/workflows/ci.yml` runs in an `oraclelinux:9` container. The job `test` installs the
exact environment of `environment.lock.txt` (the tested one) with micromamba, installs gqteaMD,
runs the tests and runs the UFF and xTB examples. Gaussian is licensed software and is not
installed there, so its real-program test is skipped in CI.

**When `environment.yml` changes, export a new lock** in the same branch, or CI keeps testing
the old environment:
```bash
conda env update -n gqteamd-dev -f environment.yml --prune   # or recreate the environment
python -m pytest
conda list -n gqteamd-dev --explicit --md5 > environment.lock.txt
```
The lock lists only conda packages; gqteaMD itself (installed by pip) is not in it.

The nightly job `drift` (also started by hand with "Run workflow") solves `environment.yml`
afresh, writes the package versions as a notice annotation and runs the tests; it reports only
and never fails the workflow. Failures and drift versions are readable without a login as
annotations: `https://api.github.com/repos/AdemirCamargo57/gqteaMD/check-runs/<job id>/annotations`.

## The website
`docs/` is the project website, served by GitHub Pages from `main` /docs
(https://ademircamargo57.github.io/gqteaMD/). `index.html`, `student-guide.html`, `style.css`,
`app.js` and `icon.svg` are written by hand; two parts are generated:

- `manual.html` and its Markdown copy `docs/USER_MANUAL.md`, from `USER_MANUAL.md`. After every
  change of the manual run `python tools/site/make_manual.py` and commit both files;
  `tests/test_site.py` fails while they are stale (`--check` tells without writing).
- `trajectory.json` (the 3D player) and the energy figure in `index.html`, from a real run of
  `examples/xtb_ethanol_nve.toml`:
  ```bash
  mkdir -p ~/gqteaMD-runs/site_ethanol && cp examples/ethanol.xyz examples/xtb_ethanol_nve.toml ~/gqteaMD-runs/site_ethanol/
  (cd ~/gqteaMD-runs/site_ethanol && gqteaMD run xtb_ethanol_nve.toml)
  python tools/site/make_figures.py ~/gqteaMD-runs/site_ethanol --docs docs
  ```
  The figure carries its numbers as data attributes; the test checks that the captions in
  `index.html` quote them, so update the captions when the numbers change.

The numbers in the "How it was checked" cards are measured differences, not test bounds;
re-measure them when the code they describe changes.

## Making a release
1. On a branch `release/X.Y.Z`: set `version` in `pyproject.toml`, write the `CHANGELOG.md`
   entry, update the version on the website (`docs/index.html`, `docs/student-guide.html`) and in
   the install instructions (README, USER_MANUAL), run `python tools/site/make_manual.py` and
   `pip install -e . --no-deps`.
2. The tests pass here (with Gaussian) and in CI on the branch.
3. Merge into `main` and push; CI runs on it.
4. On the merge commit, with `gqteamd-dev` active:
   `tools/release/clean_install_check.sh X.Y.Z` must print PASS. It builds the wheel from a
   clean clone, installs it with `--no-deps` into a fresh environment from
   `environment.lock.txt`, and reruns the website's ethanol example, which must reproduce the
   numbers of the website's energy figure. Output under `~/release_check/X.Y.Z/`.
5. `git tag -a vX.Y.Z -m "gqteaMD X.Y.Z"` on that commit; push the tag.
6. On github.com, create the release from the tag: the CHANGELOG entry as text, and as assets
   only `~/release_check/X.Y.Z/dist/gqteamd-X.Y.Z-py3-none-any.whl` and `environment.lock.txt`.
   The website's download button then points at it by itself (`docs/app.js`). To paste the
   notes, extract the entry from the tag:
   `git show vX.Y.Z:CHANGELOG.md | awk '/^## X.Y.Z/{on=1; next} /^## /{if(on) exit} on'`.
7. On `main`, set `version` to the next development version (for example `0.10.0.dev0` after
   0.9.0), add an empty `## Unreleased` section to the top of `CHANGELOG.md`, run
   `pip install -e . --no-deps`, and commit (`build: start X.Y.Z.dev0 after release ...`).
   Installs from `main` then report a development version and cannot be mistaken for the
   release. The next release starts from step 1 by turning `Unreleased` into its entry.

## Wheel for students
```bash
conda activate gqteamd-dev
pip wheel . --no-deps --no-build-isolation -w dist
```
Students install `environment.lock.txt` and then the wheel with `pip install --no-deps`
(USER_MANUAL.md, section 3).

## Open ideas
Deferred improvements, none of them a known bug:

- A `--traceback` (or `--debug`) flag: `gqteaMD` catches every exception in `cli.main()` and
  prints only `gqteaMD: error: <message>`, which hides the stack trace when debugging.
- Analytic UFF torsion and inversion forces: they are finite differences of the energy today
  (`_add_finite_difference_forces` in `forces/uff.py`), which costs extra energy evaluations
  per step; bonds, angles and the nonbonded terms are analytic.

Settled: the half-box cutoff guard is done (the neighbor-list skin does not count, so the
UFF examples still run), and `UFFForceProvider._angle_energy` is not dead code: the
finite-difference check of the angle forces in `tests/test_uff.py` uses it.
