"""Record tests/data/force_baseline.npz: energies, forces and virials of tests/force_cases.py.

Run once, from the code before the classical force-field work (Stage D1); the regression test
then proves the refactor and the new classical code leave these results unchanged. Do not
re-run it to make a failing regression test pass."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from force_cases import BASELINE, CASES, compute  # noqa: E402


def main() -> None:
    arrays = {}
    for name in CASES:
        energy, forces, virial = compute(name)
        if virial is None:
            raise SystemExit(f"case {name} returned no virial")
        arrays[f"{name}/energy"] = np.array(energy)
        arrays[f"{name}/forces"] = forces
        arrays[f"{name}/virial"] = virial
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BASELINE, **arrays)
    print(f"wrote {BASELINE} ({len(CASES)} cases)")


if __name__ == "__main__":
    main()
