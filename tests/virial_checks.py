"""The virial from the energy: W_kk = -L_k dU/dL_k with the atoms scaled along axis k."""

from dataclasses import replace

import numpy as np

from gqteaMD.core.cell import Cell


def strain_virial_diagonal(provider, system, state, h=1.0e-6):
    """-dU/d(ln L_k) by central differences, for k = x, y, z (the provider's energy must be smooth there)."""
    diagonal = np.zeros(3)
    for axis in range(3):
        energies = []
        for sign in (1.0, -1.0):
            factor = np.ones(3)
            factor[axis] += sign * h
            cell = Cell(*(system.cell.lengths * factor), periodic=system.cell.periodic)
            strained = state.with_updates(positions=state.positions * factor)
            energies.append(provider.compute(replace(system, cell=cell), strained).energy)
        diagonal[axis] = -(energies[0] - energies[1]) / (2.0 * h)
    return diagonal
