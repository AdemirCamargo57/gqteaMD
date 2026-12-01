"""The classical (legacy form) and UFF results stay what they were before Stage D1, to 1e-12."""

import numpy as np
import pytest

from force_cases import BASELINE, CASES, compute


@pytest.mark.parametrize("name", sorted(CASES))
def test_force_results_match_the_recorded_baseline(name):
    with np.load(BASELINE) as baseline:
        expected_energy = baseline[f"{name}/energy"]
        expected_forces = baseline[f"{name}/forces"]
        expected_virial = baseline[f"{name}/virial"]
    energy, forces, virial = compute(name)
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces, expected_forces, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(virial, expected_virial, rtol=1e-12, atol=1e-12)
