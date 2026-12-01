"""Bonded parameter tables of the classical force field, by atom type, with X wildcards for torsions."""

from __future__ import annotations

from dataclasses import dataclass, field

WILDCARD = "X"
MISSING_DIHEDRAL_POLICIES = {"error", "zero"}

# Periodic terms (k in eV, n, phase in rad) of one dihedral or improper key.
TorsionTerms = tuple[tuple[float, int, float], ...]
TorsionTable = dict[tuple[str, str, str, str], TorsionTerms]


def _matches(key: tuple[str, ...], names: tuple[str, ...]) -> bool:
    return all(part == WILDCARD or part == name for part, name in zip(key, names))


def match_torsion(
    table: TorsionTable | None,
    names: tuple[str, str, str, str],
    table_name: str,
    reverse: bool,
) -> TorsionTerms | None:
    """The terms of the most specific key matching names (X matches any type), or None."""
    if not table:
        return None
    best: list[tuple[str, ...]] = []
    best_score = -1
    for key in table:
        if not (_matches(key, names) or (reverse and _matches(key, names[::-1]))):
            continue
        score = sum(part != WILDCARD for part in key)
        if score > best_score:
            best, best_score = [key], score
        elif score == best_score:
            best.append(key)
    if not best:
        return None
    if len(best) > 1:
        raise ValueError(
            f"Classical {table_name}: {'-'.join(best[0])} and {'-'.join(best[1])} match "
            f"{'-'.join(names)} equally well"
        )
    return table[best[0]]


@dataclass(frozen=True)
class ClassicalTypeTables:
    """Bonded parameters by atom type.

    ``bond_types`` maps a type pair to (k in eV/A^2, r0 in A); ``angle_types`` maps a type triple
    (center in the middle) to (k in eV/rad^2, theta0 in rad), or is None for no angle term. A key
    may be given in either direction. ``dihedral_types`` maps a type quadruple to periodic terms
    (k in eV, n, phase in rad), or is None for no dihedral term; a key may contain the wildcard
    ``X`` and matches in either direction. ``improper_types`` is the same with the central atom
    third and no reversal. The most specific key wins; a tie is an error. ``missing_dihedrals``
    (``error`` or ``zero``) says what a dihedral without a matching key does.
    """

    bond_types: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    angle_types: dict[tuple[str, str, str], tuple[float, float]] | None = None
    dihedral_types: TorsionTable | None = None
    improper_types: TorsionTable | None = None
    missing_dihedrals: str = "error"

    def bond(self, type_a: str, type_b: str) -> tuple[float, float] | None:
        """The (k, r0) of a bond between two types, or None."""
        return self.bond_types.get((type_a, type_b), self.bond_types.get((type_b, type_a)))

    def angle(self, type_a: str, type_b: str, type_c: str) -> tuple[float, float] | None:
        """The (k, theta0) of an angle a-b-c, b the center, or None."""
        if self.angle_types is None:
            return None
        return self.angle_types.get((type_a, type_b, type_c), self.angle_types.get((type_c, type_b, type_a)))

    def dihedral(self, type_a: str, type_b: str, type_c: str, type_d: str) -> TorsionTerms | None:
        """The periodic terms of a dihedral a-b-c-d (either direction, wildcards), or None."""
        return match_torsion(self.dihedral_types, (type_a, type_b, type_c, type_d), "dihedral_types", reverse=True)

    def improper(self, type_a: str, type_b: str, type_c: str, type_d: str) -> TorsionTerms | None:
        """The periodic terms of an improper (center third, no reversal, wildcards), or None."""
        return match_torsion(self.improper_types, (type_a, type_b, type_c, type_d), "improper_types", reverse=False)
