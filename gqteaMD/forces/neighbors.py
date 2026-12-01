"""Neighbor search: the atom pairs within a radius, and a Verlet list kept between rebuilds."""

from __future__ import annotations

import numpy as np

from gqteaMD.core.cell import Cell

_BLOCK_PAIRS = 1_000_000  # candidate pairs per vectorized row block (peak memory ~100 MB with temporaries)


def minimum_image_pairs(cell: Cell, positions: np.ndarray, radius_angstrom: float) -> tuple[np.ndarray, np.ndarray]:
    """All pairs i < j whose minimum-image distance is at most ``radius_angstrom``.

    A vectorized all-pairs search in blocks of rows. At the box sizes gqteaMD runs (up to a few
    thousand atoms with list radii of 10-14 angstrom) a cell list would have fewer than three
    cells per axis and gain nothing; the search runs only when a Verlet list is rebuilt. Pairs
    come in the order of ``itertools.combinations``.
    """
    positions = np.asarray(positions, dtype=float)
    natoms = positions.shape[0]
    radius2 = float(radius_angstrom) ** 2
    rows_per_block = max(1, _BLOCK_PAIRS // max(natoms, 1))
    columns = np.arange(natoms)
    found_i: list[np.ndarray] = []
    found_j: list[np.ndarray] = []
    for start in range(0, max(natoms - 1, 0), rows_per_block):
        rows = np.arange(start, min(start + rows_per_block, natoms - 1))
        displacement = cell.minimum_image_displacement(positions[rows, None, :] - positions[None, :, :])
        distance2 = np.einsum("abk,abk->ab", displacement, displacement)
        a, b = np.nonzero((columns[None, :] > rows[:, None]) & (distance2 <= radius2))
        found_i.append(rows[a])
        found_j.append(b)
    if not found_i:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    return np.concatenate(found_i).astype(np.intp), np.concatenate(found_j).astype(np.intp)


class VerletList:
    """The pairs within cutoff + skin, rebuilt only when a pair could have come within the cutoff.

    With reference positions r0 and box lengths L0 from the last build, current lengths L,
    s = min(1, min_k L_k / L0_k) and delta_i = mic(r_i - r0_i * L / L0), the list is still complete
    while (cutoff + skin) * s - 2 max_i |delta_i| >= cutoff: a pair left out was farther than
    cutoff + skin, rescaling shrinks that by at most s, and each atom of the pair moved at most
    max |delta| relative to the rescaled box. Without box changes this is the usual criterion,
    no atom moved more than skin / 2. Forces always recompute distances, so extra pairs are harmless.
    """

    def __init__(self, cutoff_angstrom: float, skin_angstrom: float):
        """Store the cutoff and the skin; nothing is built until the first call of ``pairs``."""
        if cutoff_angstrom <= 0.0:
            raise ValueError("Neighbor-list cutoff must be positive")
        if skin_angstrom < 0.0:
            raise ValueError("Neighbor-list skin must be non-negative")
        self.cutoff_angstrom = float(cutoff_angstrom)
        self.skin_angstrom = float(skin_angstrom)
        self.rebuilds = 0
        self._i: np.ndarray | None = None
        self._j: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._reference_lengths: np.ndarray | None = None

    @property
    def list_radius(self) -> float:
        """The search radius of a rebuild: cutoff plus skin."""
        return self.cutoff_angstrom + self.skin_angstrom

    @property
    def pair_count(self) -> int:
        """Number of pairs in the current list (0 before the first build)."""
        return 0 if self._i is None else int(self._i.size)

    def pairs(self, cell: Cell, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the listed pairs (i < j), rebuilding the list first if it may be incomplete."""
        positions = np.asarray(positions, dtype=float)
        if not self._is_complete(cell, positions):
            self._i, self._j = minimum_image_pairs(cell, positions, self.list_radius)
            # callers get these arrays themselves: make writes fail instead of corrupting the list
            self._i.flags.writeable = False
            self._j.flags.writeable = False
            self._reference = positions.copy()
            self._reference_lengths = cell.lengths
            self.rebuilds += 1
        assert self._i is not None and self._j is not None
        return self._i, self._j

    def _is_complete(self, cell: Cell, positions: np.ndarray) -> bool:
        if self._reference is None or self._reference_lengths is None or positions.shape != self._reference.shape:
            return False
        if positions.shape[0] == 0:
            return True
        ratio = cell.lengths / self._reference_lengths
        moved = cell.minimum_image_displacement(positions - self._reference * ratio)
        largest = float(np.max(np.linalg.norm(moved, axis=1)))
        shrink = min(1.0, float(np.min(ratio)))
        return self.list_radius * shrink - 2.0 * largest >= self.cutoff_angstrom
