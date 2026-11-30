"""Orthorhombic cell utilities for periodic molecular dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cell:
    """Orthorhombic simulation cell with lengths in angstrom."""

    a: float
    b: float
    c: float
    periodic: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self) -> None:
        """Validate that all cell lengths are physically meaningful."""
        if self.a <= 0 or self.b <= 0 or self.c <= 0:
            raise ValueError("Cell lengths a, b, and c must be positive")

    @property
    def lengths(self) -> np.ndarray:
        """Return the three orthorhombic side lengths as an array."""
        return np.array([self.a, self.b, self.c], dtype=float)

    @property
    def matrix(self) -> np.ndarray:
        """Return the diagonal cell matrix in angstrom."""
        return np.diag(self.lengths)

    @property
    def volume(self) -> float:
        """Return the cell volume in cubic angstrom."""
        return self.a * self.b * self.c

    def wrap(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return wrapped positions and image shifts for periodic dimensions."""

        wrapped = np.array(positions, dtype=float, copy=True)
        images = np.zeros_like(wrapped, dtype=int)
        lengths = self.lengths

        for axis, is_periodic in enumerate(self.periodic):
            if is_periodic:
                shifts = np.floor(wrapped[:, axis] / lengths[axis]).astype(int)
                wrapped[:, axis] -= shifts * lengths[axis]
                images[:, axis] = shifts

        return wrapped, images

    @property
    def max_minimum_image_cutoff(self) -> float:
        """Largest interaction range the minimum-image convention handles correctly.

        Half the shortest periodic side; infinite when no axis is periodic.
        """
        periodic_lengths = [length for length, is_periodic in zip(self.lengths, self.periodic) if is_periodic]
        return 0.5 * min(periodic_lengths) if periodic_lengths else float("inf")

    def check_cutoff(self, cutoff_angstrom: float | None, description: str) -> None:
        """Raise when a cutoff is too long for the minimum-image convention.

        Beyond half the shortest periodic side, a particle's interactions with more than
        one periodic image fall inside the cutoff, but the minimum-image convention counts
        only the nearest one, so energies and forces would be silently wrong.
        """
        if cutoff_angstrom is None:
            return
        limit = self.max_minimum_image_cutoff
        if cutoff_angstrom > limit:
            raise ValueError(
                f"{description} of {cutoff_angstrom:g} angstrom exceeds half the shortest periodic "
                f"cell length ({limit:g} angstrom, cell {self.a:g} x {self.b:g} x {self.c:g}). The "
                "minimum-image convention would miss interactions with other periodic images. "
                "Use a larger cell or a shorter cutoff."
            )

    def minimum_image_displacement(self, displacement: np.ndarray) -> np.ndarray:
        """Fold displacement vectors through the nearest periodic image."""
        result = np.array(displacement, dtype=float, copy=True)
        lengths = self.lengths

        for axis, is_periodic in enumerate(self.periodic):
            if is_periodic:
                result[..., axis] -= lengths[axis] * np.rint(result[..., axis] / lengths[axis])

        return result
