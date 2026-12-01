"""The classical (legacy form) and UFF results stay what they were before Stage D1, to 1e-12."""

import numpy as np
import pytest

from force_cases import BASELINE, CASES, compute


@pytest.mark.parametrize("name", sorted(CASES))
def test_force_results_match_the_recorded_baseline(name):
    baseline = np.load(BASELINE)
    energy, forces, virial = compute(name)
    np.testing.assert_allclose(energy, baseline[f"{name}/energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces, baseline[f"{name}/forces"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(virial, baseline[f"{name}/virial"], rtol=1e-12, atol=1e-12)
