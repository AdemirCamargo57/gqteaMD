"""Read the classical ``[force_provider]`` TOML table into a ``ClassicalForceProvider``.

Two kinds of table exist. A *legacy* table uses none of the force-field keys
(``FORCE_FIELD_KEYS``) and builds the provider exactly as before (``nonbonded_exclusions=None``,
the old ``exclude_bonded`` switch). A table that uses any of those keys is in *force-field mode*:
exclusions come from ``nonbonded_exclusions`` (default ``"exclude_12_13"``), the 1-4 scales
default to 0.5, and ``exclude_bonded`` is an error because it would say the same thing twice.

Energies are converted with the constants of core/units.py; angles from degrees to radians.
"""

from __future__ import annotations

import math
import sys

from gqteaMD.config import config_bool
from gqteaMD.core.units import KCAL_PER_MOL_TO_EV, KJ_PER_MOL_TO_EV
from gqteaMD.forces.classical import (
    ClassicalForceProvider,
    ClassicalTypeTables,
    HarmonicBond,
    LennardJonesType,
)

ENERGY_UNITS = {"ev": 1.0, "kcal/mol": KCAL_PER_MOL_TO_EV, "kj/mol": KJ_PER_MOL_TO_EV}
FORCE_FIELD_KEYS = (
    "angle_types",
    "dihedral_types",
    "improper_types",
    "charges",
    "type_charges",
    "nonbonded_exclusions",
    "lj_14_scale",
    "electrostatic_14_scale",
)


def _energy_unit(provider_config: dict) -> float:
    """Return the factor from the table's ``energy_unit`` (default eV) to eV."""
    unit = str(provider_config.get("energy_unit", "eV")).strip().lower()
    if unit not in ENERGY_UNITS:
        raise ValueError('Classical energy_unit must be "eV", "kcal/mol" or "kJ/mol"')
    return ENERGY_UNITS[unit]


def _atom_types(provider_config: dict, symbols: list[str]) -> list[str]:
    """Per-atom type names: the symbols, an explicit list, or a repeated pattern."""
    value = provider_config.get("atom_types", symbols)
    if isinstance(value, dict):
        if set(value) != {"repeat"}:
            raise ValueError("Classical atom_types must be a list or { repeat = [...] }")
        if not isinstance(value["repeat"], (list, tuple)):
            raise ValueError("Classical atom_types must be a list or { repeat = [...] }")
        pattern = [str(name) for name in value["repeat"]]
        n = len(symbols)
        if not pattern or n % len(pattern) != 0:
            raise ValueError(
                f"Classical atom_types repeat of {len(pattern)} types does not divide the {n} atoms"
            )
        return pattern * (n // len(pattern))
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    raise ValueError("Classical atom_types must be a list or { repeat = [...] }")


def _pick(params: dict, new: str, old: str, what: str, scale: float) -> float | None:
    """Read one parameter given as ``new`` (in the file's unit, times ``scale``) or ``old`` (as is)."""
    if new in params and old in params:
        raise ValueError(f"{what}: give {new} or {old}, not both")
    if new in params:
        return float(params[new]) * scale
    if old in params:
        return float(params[old])
    return None


def _bonds(
    provider_config: dict, energy_scale: float
) -> tuple[list[HarmonicBond], list[tuple[int, int]]]:
    """Split ``bonds`` entries into explicit harmonic bonds and parameter-less pairs."""
    bonds: list[HarmonicBond] = []
    pairs: list[tuple[int, int]] = []
    for entry in provider_config.get("bonds", []):
        atoms = entry["atoms"]
        if len(atoms) != 2:
            raise ValueError("Classical bonds must list exactly two atom indices")
        i, j = int(atoms[0]), int(atoms[1])
        what = f"Classical bond {i}-{j}"
        k = _pick(entry, "k", "k_ev_per_angstrom2", what, energy_scale)
        r0 = _pick(entry, "r0", "r0_angstrom", what, 1.0)
        if k is None and r0 is None:
            pairs.append((i, j))
        elif k is None or r0 is None:
            raise ValueError(f"{what} needs both a force constant and r0, or neither (then bond_types)")
        else:
            bonds.append(HarmonicBond(atom_i=i, atom_j=j, k_ev_per_angstrom2=k, r0_angstrom=r0))
    return bonds, pairs


def _table(value: object, name: str) -> dict:
    """Return ``value`` if it is a TOML table, else raise a ValueError naming ``name``."""
    if not isinstance(value, dict):
        raise ValueError(f"Classical {name} must be a table")
    return value


def _type_names(table_name: str, key: str, count: int) -> tuple[str, ...]:
    """Split ``"A-B"`` / ``"A-B-C"`` into atom type names, checking the count."""
    names = tuple(part.strip() for part in key.split("-"))
    if len(names) != count or not all(names):
        word = "two" if count == 2 else "three"
        raise ValueError(
            f'Classical {table_name} key "{key}" must name {word} atom types joined by "-"'
        )
    return names


def _check_not_both_directions(table_name: str, seen: dict, names: tuple[str, ...]) -> None:
    """Refuse a type tuple given in both directions."""
    if names[::-1] in seen and names != names[::-1]:
        raise ValueError(
            f"Classical {table_name} has both {'-'.join(names[::-1])} and {'-'.join(names)}"
        )


def _bond_types(provider_config: dict, energy_scale: float) -> dict[tuple[str, str], tuple[float, float]]:
    """Read ``bond_types."A-B"`` as (k in eV/A^2, r0 in A)."""
    table: dict[tuple[str, str], tuple[float, float]] = {}
    for key, params in _table(provider_config.get("bond_types", {}), "bond_types").items():
        params = _table(params, f'bond_types."{key}"')
        names = _type_names("bond_types", key, 2)
        _check_not_both_directions("bond_types", table, names)
        what = f'Classical bond_types."{key}"'
        k = _pick(params, "k", "k_ev_per_angstrom2", what, energy_scale)
        r0 = _pick(params, "r0", "r0_angstrom", what, 1.0)
        if k is None or r0 is None:
            raise ValueError(f'Classical bond_types."{key}" needs k and r0')
        table[names] = (k, r0)
    return table


def _angle_types(
    provider_config: dict, energy_scale: float
) -> dict[tuple[str, str, str], tuple[float, float]] | None:
    """Read ``angle_types."A-B-C"`` as (k in eV/rad^2, theta0 in rad); None if absent."""
    if "angle_types" not in provider_config:
        return None
    table: dict[tuple[str, str, str], tuple[float, float]] = {}
    for key, params in _table(provider_config["angle_types"], "angle_types").items():
        params = _table(params, f'angle_types."{key}"')
        names = _type_names("angle_types", key, 3)
        _check_not_both_directions("angle_types", table, names)
        if "k" not in params or "theta0" not in params:
            raise ValueError(f'Classical angle_types."{key}" needs k and theta0')
        table[names] = (float(params["k"]) * energy_scale, math.radians(float(params["theta0"])))
    return table


def _lj_types(provider_config: dict, energy_scale: float) -> dict[str, LennardJonesType]:
    """Read ``lennard_jones.<type>`` with epsilon in the file's unit or epsilon_ev."""
    types: dict[str, LennardJonesType] = {}
    for name, params in _table(provider_config.get("lennard_jones", {}), "lennard_jones").items():
        params = _table(params, f"lennard_jones.{name}")
        epsilon = _pick(params, "epsilon", "epsilon_ev", f"Classical lennard_jones.{name}", energy_scale)
        if epsilon is None:
            raise ValueError(f"Classical lennard_jones.{name} needs epsilon or epsilon_ev")
        if "sigma_angstrom" not in params:
            raise ValueError(f"Classical lennard_jones.{name} needs sigma_angstrom")
        types[name] = LennardJonesType(epsilon_ev=epsilon, sigma_angstrom=float(params["sigma_angstrom"]))
    return types


def _charges(provider_config: dict, atom_types: list[str]) -> list[float] | None:
    """Per-atom charges from ``charges`` or ``type_charges``; a note if they do not sum to zero."""
    has_charges = "charges" in provider_config
    has_type_charges = "type_charges" in provider_config
    if has_charges and has_type_charges:
        raise ValueError("Classical charges and type_charges cannot both be given")
    if has_charges:
        charges = [float(q) for q in provider_config["charges"]]
        if len(charges) != len(atom_types):
            raise ValueError("Classical charges length must match the number of atoms")
    elif has_type_charges:
        table = provider_config["type_charges"]
        for atom_type in dict.fromkeys(atom_types):
            if atom_type not in table:
                raise ValueError(f"Classical type_charges has no charge for atom type {atom_type}")
        charges = [float(table[atom_type]) for atom_type in atom_types]
    else:
        return None
    total = sum(charges)
    if abs(total) > 1e-6:
        print(f"Note: the classical charges sum to {total:+.6f} e, not zero", file=sys.stderr)
    return charges


def build_classical_provider(provider_config: dict, symbols: list[str]) -> ClassicalForceProvider:
    """Build the classical provider from a ``[force_provider]`` table and the atom symbols."""
    for key in ("dihedral_types", "improper_types", "missing_dihedrals"):
        if key in provider_config:
            raise ValueError(
                f"Classical {key} is not supported yet: dihedrals and impropers come in a later version"
            )
    energy_scale = _energy_unit(provider_config)
    force_field = any(key in provider_config for key in FORCE_FIELD_KEYS)
    if force_field and "exclude_bonded" in provider_config:
        raise ValueError("Classical exclude_bonded is the old switch: with force-field keys use nonbonded_exclusions")

    if ("coulomb" in provider_config or "dsf_alpha_per_angstrom" in provider_config) and not (
        "charges" in provider_config or "type_charges" in provider_config
    ):
        raise ValueError("Classical coulomb and dsf_alpha_per_angstrom need charges or type_charges")
    if not force_field and any(
        key in provider_config for key in ("bond_types", "detect_bonds", "energy_unit", "combining_rule")
    ):
        print(
            "Note: this classical table has no force-field keys (angle_types, charges, type_charges, "
            "nonbonded_exclusions, lj_14_scale, electrostatic_14_scale), so it runs in the old mode: "
            "only bonded pairs are excluded, with no 1-4 scaling",
            file=sys.stderr,
        )

    atom_types = _atom_types(provider_config, symbols)
    bonds, bond_pairs = _bonds(provider_config, energy_scale)
    bond_types = _bond_types(provider_config, energy_scale)
    angle_types = _angle_types(provider_config, energy_scale)
    cutoff = provider_config.get("cutoff_angstrom")

    kwargs: dict = {}
    if force_field:
        kwargs["nonbonded_exclusions"] = str(provider_config.get("nonbonded_exclusions", "exclude_12_13"))
        kwargs["lj_14_scale"] = float(provider_config.get("lj_14_scale", 0.5))
        kwargs["electrostatic_14_scale"] = float(provider_config.get("electrostatic_14_scale", 0.5))
    else:
        kwargs["nonbonded_exclusions"] = None
        kwargs["exclude_bonded"] = config_bool(provider_config.get("exclude_bonded", True))

    return ClassicalForceProvider(
        atom_types=atom_types,
        bonds=bonds,
        lennard_jones=_lj_types(provider_config, energy_scale),
        cutoff_angstrom=None if cutoff is None else float(cutoff),
        use_neighbor_list=config_bool(provider_config.get("use_neighbor_list", True)),
        neighbor_skin_angstrom=float(provider_config.get("neighbor_skin_angstrom", 2.0)),
        tail_correction=config_bool(provider_config.get("tail_correction", False)),
        lj_cutoff_mode=str(provider_config.get("lj_cutoff_mode", "plain")).strip().lower(),
        charges=_charges(provider_config, atom_types),
        coulomb=str(provider_config.get("coulomb", "plain")),
        dsf_alpha_per_angstrom=float(provider_config.get("dsf_alpha_per_angstrom", 0.2)),
        combining_rule=str(provider_config.get("combining_rule", "lorentz-berthelot")),
        bond_pairs=bond_pairs or None,
        detect_bonds=config_bool(provider_config.get("detect_bonds", False)),
        bond_detection_scale=float(provider_config.get("bond_detection_scale", 1.2)),
        type_tables=ClassicalTypeTables(bond_types=bond_types, angle_types=angle_types),
        **kwargs,
    )
