"""Tests for the Gaussian TD-DFT excited-state parser and provider."""

import numpy as np
import pytest

from gqteaMD.core.units import HARTREE_TO_EV
from gqteaMD.nonadiabatic.gaussian_td import GaussianExcitedStateProvider, parse_gaussian_td_output

SYNTHETIC_TD_LOG = """
 Entering Gaussian System
 SCF Done:  E(RB3LYP) =  -76.4089533999     A.U. after   10 cycles

 Excitation energies and oscillator strengths:

 Excited State   1:      Singlet-A      5.0000 eV  247.97 nm  f=0.0100
 Excited State   2:      Singlet-B      7.5000 eV  165.31 nm  f=0.2500

 ***** Axes restored to original set *****
 Center     Atomic                   Forces (Hartrees/Bohr)
 Number     Number              X              Y              Z
 -------------------------------------------------------------------
      1        8           0.000000000    0.000000000    0.010000000
      2        1           0.000000000    0.000000000   -0.005000000
      3        1           0.000000000    0.000000000   -0.005000000
 -------------------------------------------------------------------
"""


def test_parse_td_energies_are_ground_plus_excitations():
    """Parsed energies are the ground energy plus each excitation, in eV."""
    result = parse_gaussian_td_output(SYNTHETIC_TD_LOG)
    ground_ev = -76.4089533999 * HARTREE_TO_EV
    np.testing.assert_allclose(result.energies[0], ground_ev, atol=1e-6)
    np.testing.assert_allclose(result.energies[1] - result.energies[0], 5.0, atol=1e-9)
    np.testing.assert_allclose(result.energies[2] - result.energies[0], 7.5, atol=1e-9)
    assert result.energies.shape == (3,)


def test_parse_td_forces_shape_and_sign():
    """The active-state gradient is parsed into an (natoms, 3) array."""
    result = parse_gaussian_td_output(SYNTHETIC_TD_LOG)
    assert result.forces.shape == (3, 3)
    assert result.forces[0, 2] > 0.0
    assert result.forces[1, 2] < 0.0
    assert result.nac_vectors is None


def test_parse_td_requires_enough_states():
    """Requesting more states than Gaussian reported raises a clear error."""
    with pytest.raises(ValueError, match="states"):
        parse_gaussian_td_output(SYNTHETIC_TD_LOG, total_states=5)


def test_provider_route_requests_td_states_and_root():
    """The TD route requests the excited states and the active root gradient."""
    provider = GaussianExcitedStateProvider(
        route="# B3LYP/6-31G(d)", charge=0, multiplicity=1, workdir="gaussian_steps", n_states=3
    )
    assert provider._td_route(0) == "# B3LYP/6-31G(d) TD(NStates=2)"
    assert provider._td_route(2) == "# B3LYP/6-31G(d) TD(NStates=2,Root=2)"


def test_provider_rejects_single_state():
    """A surface-hopping provider needs at least two electronic states."""
    with pytest.raises(ValueError, match="two electronic states"):
        GaussianExcitedStateProvider(route="# B3LYP", charge=0, multiplicity=1, workdir="x", n_states=1)
