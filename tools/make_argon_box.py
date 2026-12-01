"""Write examples/argon_box.xyz: 256 liquid argon atoms, melted from an fcc lattice with gqteaMD.

A perfect fcc start stays solid at 87-90 K, so the lattice is melted first: 2000 steps of 5 fs at
fixed volume with a Bussi thermostat at 300 K. Run this inside the gqteaMD conda environment."""

from pathlib import Path

import numpy as np

from gqteaMD.core.cell import Cell
from gqteaMD.core.state import State, System
from gqteaMD.core.velocities import initial_velocities
from gqteaMD.forces.classical import ClassicalForceProvider, LennardJonesType
from gqteaMD.integrators.velocity_verlet import VelocityVerletIntegrator
from gqteaMD.simulation.engine import Simulation
from gqteaMD.thermostats.bussi import BussiThermostat

LATTICE_ANGSTROM = 5.770  # 4 atoms per cubic cell: 1.38 g/cm^3
CELLS = 4  # 4 x 4 x 4 cells, 256 atoms, box 23.08 angstrom
MASS_AMU = 39.948


def main() -> None:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    cells = [np.array([i, j, k]) for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)]
    positions = np.array([(cell + b) * LATTICE_ANGSTROM for cell in cells for b in basis])
    box = CELLS * LATTICE_ANGSTROM  # 23.08 angstrom
    n = len(positions)
    system = System(["Ar"] * n, np.full(n, MASS_AMU), Cell(box, box, box))
    provider = ClassicalForceProvider(["Ar"] * n, [], {"Ar": LennardJonesType(0.0104, 3.40)},
                                      cutoff_angstrom=10.0, tail_correction=True)
    velocities = initial_velocities(system, positions, 300.0, seed=1)
    state = State(positions, velocities, np.zeros_like(positions))
    simulation = Simulation(system, state, VelocityVerletIntegrator(5.0), provider,
                            thermostat=BussiThermostat(300.0, 100.0, 5.0, seed=2))
    simulation.run(2000)
    melted = simulation.system.cell.wrap(simulation.state.positions)[0]
    lines = [str(n), f"256 argon atoms, liquid (melted at 300 K), box {box:.2f} angstrom, 1.38 g/cm^3"]
    lines += [f"Ar {x:12.6f} {y:12.6f} {z:12.6f}" for x, y, z in melted]
    target = Path(__file__).resolve().parents[1] / "examples" / "argon_box.xyz"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
