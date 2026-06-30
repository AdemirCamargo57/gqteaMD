"""Tests for the surface-hopping CLI/TOML builders."""

import pytest

from gqteaMD.cli import _build_decoherence, _build_force_provider, _build_surface_hopper
from gqteaMD.nonadiabatic.amplitudes import LocalDiabatizationPropagator, NACVectorPropagator
from gqteaMD.nonadiabatic.decoherence import NoDecoherence, ODCDecoherence, SDMDecoherence
from gqteaMD.nonadiabatic.hopping import SurfaceHopper
from gqteaMD.nonadiabatic.models import TullyModelProvider


def test_build_surface_hopper_defaults_to_local_diabatization():
    """A minimal section builds a local-diabatization hopper with no decoherence."""
    hopper = _build_surface_hopper({"surface_hopping": {"n_states": 2}})
    assert isinstance(hopper, SurfaceHopper)
    assert isinstance(hopper.propagator, LocalDiabatizationPropagator)
    assert isinstance(hopper.decoherence, NoDecoherence)


def test_build_surface_hopper_full_options():
    """All surface-hopping options are wired through from the TOML section."""
    hopper = _build_surface_hopper(
        {
            "surface_hopping": {
                "propagator": "nac_vector",
                "decoherence": "sdm",
                "rescaling": "isotropic",
                "frustrated": "reverse",
                "electronic_substeps": 25,
                "seed": 7,
            }
        }
    )
    assert isinstance(hopper.propagator, NACVectorPropagator)
    assert hopper.propagator.substeps == 25
    assert isinstance(hopper.decoherence, SDMDecoherence)
    assert hopper.rescaling == "isotropic"
    assert hopper.frustrated == "reverse"


def test_build_surface_hopper_absent_or_disabled_returns_none():
    """No section, or an explicitly disabled one, yields no hopper."""
    assert _build_surface_hopper({}) is None
    assert _build_surface_hopper({"surface_hopping": {"enabled": False}}) is None


def test_build_decoherence_variants():
    """The decoherence builder maps names to the right corrections."""
    assert isinstance(_build_decoherence("none"), NoDecoherence)
    assert isinstance(_build_decoherence("sdm"), SDMDecoherence)
    assert isinstance(_build_decoherence("odc"), ODCDecoherence)
    with pytest.raises(ValueError, match="decoherence"):
        _build_decoherence("bogus")


def test_build_unknown_propagator_raises():
    """An unrecognized propagator name is rejected."""
    with pytest.raises(ValueError, match="propagator"):
        _build_surface_hopper({"surface_hopping": {"propagator": "bogus"}})


def test_build_tully_model_force_provider():
    """The force-provider builder constructs the requested Tully model."""
    provider = _build_force_provider({"force_provider": {"type": "tully_model", "model": "tully2"}}, None, ["X"])
    assert isinstance(provider, TullyModelProvider)
    assert provider.model == "tully2"
