"""Write examples/water_box.xyz (216 clash-free, randomly oriented waters at 0.70 g/cm^3) and
examples/uff_water_box_npt.toml (UFF, DSF Coulomb, H-bond constraints, NPT at 300 K and 1 bar)."""

from pathlib import Path

import numpy as np

SPACING = 3.5  # angstrom between water centers: 0.70 g/cm^3
SIDE = 6  # 6 x 6 x 6 = 216 waters, box 21.0 angstrom
MIN_DISTANCE = 2.0  # angstrom between atoms of different waters
CHARGES = (-0.834, 0.417, 0.417)  # TIP3P

TOML = """# A UFF water box, 216 molecules, NPT at 300 K and 1 bar: C-rescale barostat, Langevin thermostat,
# damped shifted-force Coulomb, H-bond constraints (1 fs steps). The Langevin thermostat shares
# the kinetic energy equally between translation, rotation and vibration; a global thermostat
# (Bussi, Nose-Hoover) can leave translation and rotation hot and internal vibrations cold for
# tens of ps in flexible molecules started from a lattice. It starts at 0.70 g/cm^3.
# UFF is not a water model: the density falls slowly (0.673 g/cm^3 on average over the second half
# of these 5 ps, not at equilibrium; the pressure there is -12 bar with a standard deviation of
# 358 bar). The density it reaches is UFF's, not water's. Made by tools/make_water_box.py.
[input]
xyz = "water_box.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 5000
temperature_K = 300.0
seed = 1
thermostat = "langevin"
thermostat_tau_fs = 100.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 4.5e-5
barostat_interval = 10

[constraints]
h_bonds = true

[force_provider]
type = "uff"
cutoff_angstrom = 8.0
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
charges = [
{charges}
]

[output]
trajectory = "water_box_npt_traj.xyz"
log = "water_box_npt.log"
log_interval = 50

[restart]
interval = 500
"""


TIP3P_SPACING = 3.1  # angstrom: 1.00 g/cm^3
TIP3P_SIDE = 6  # box 18.60 angstrom
TIP3P_MIN_DISTANCE = 1.9

TIP3P_TOML = """# Flexible TIP3P water, 216 molecules, NPT at 300 K and 1 bar: C-rescale barostat, Langevin
# thermostat, damped shifted-force Coulomb, H-bond constraints (1 fs steps), flexible H-O-H angle.
# Parameters: AMBER TIP3P (kcal/mol); AMBER lists K for K (x - x0)^2, gqteaMD uses 1/2 k (x - x0)^2,
# so k = 2 K. The Langevin thermostat shares the kinetic energy equally between translation,
# rotation and vibration (299.9, 298.1 and 300.3 K at a 300 K target); a global thermostat (Bussi,
# Nose-Hoover) can leave translation and rotation hot and internal vibrations cold for tens of ps
# in flexible molecules started from a lattice. It starts at 1.00 g/cm^3 and stays at about
# 1.01 g/cm^3 over 20 ps (1.011 +- 0.007, mean of the second half; real water: 0.997 g/cm^3; the
# pressure there is 12 bar with a standard deviation of 714 bar). The DSF Coulomb was checked against an Ewald
# sum on equilibrated frames: the Coulomb pressures agree within about 50 bar out of about -29,500
# bar. The literature density of rigid TIP3P with Ewald is about 0.98 g/cm^3.
# Made by tools/make_water_box.py.
[input]
xyz = "water_box_tip3p.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 20000
temperature_K = 300.0
seed = 1
thermostat = "langevin"
thermostat_tau_fs = 100.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 4.5e-5
barostat_interval = 10

[constraints]
h_bonds = true

[force_provider]
type = "classical"
energy_unit = "kcal/mol"
atom_types = {{ repeat = ["OW", "HW", "HW"] }}
detect_bonds = true
cutoff_angstrom = 8.5
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
type_charges = {{ OW = -0.834, HW = 0.417 }}

[force_provider.lennard_jones.OW]
epsilon = 0.1521
sigma_angstrom = 3.1507

[force_provider.bond_types."OW-HW"]
k = 1106.0  # 2 x 553.0
r0 = 0.9572

[force_provider.angle_types."HW-OW-HW"]
k = 200.0  # 2 x 100.0
theta0 = 104.52

[output]
trajectory = "tip3p_water_box_npt_traj.xyz"
log = "tip3p_water_box_npt.log"
log_interval = 100

[restart]
interval = 1000
"""


WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])


def place_waters(side: int, spacing: float, min_distance: float, seed: int) -> np.ndarray:
    """Place side^3 randomly oriented waters on a grid; return the wrapped positions (3 per water)."""
    box = side * spacing
    rng = np.random.default_rng(seed)
    placed: list[np.ndarray] = []
    for a in range(side):
        for b in range(side):
            for c in range(side):
                center = (np.array([a, b, c]) + 0.5) * spacing
                for _attempt in range(5000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    molecule = center + (WATER - WATER.mean(axis=0)) @ q.T
                    if not placed:
                        break
                    others = np.concatenate(placed)
                    d = molecule[:, None, :] - others[None, :, :]
                    d -= box * np.rint(d / box)
                    if np.min(np.linalg.norm(d, axis=2)) > min_distance:
                        break
                else:
                    raise RuntimeError("no clash-free orientation found")
                placed.append(molecule)
    return np.concatenate(placed) % box


def write_xyz(path: Path, positions: np.ndarray, box: float, density: str) -> None:
    n = len(positions) // 3
    symbols = ["O", "H", "H"] * n
    lines = [str(len(positions)), f"{n} waters, box {box:.2f} angstrom, {density} g/cm^3"]
    lines += [f"{s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, (x, y, z) in zip(symbols, positions)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    box = SIDE * SPACING
    positions = place_waters(SIDE, SPACING, MIN_DISTANCE, 0)
    n = len(positions) // 3
    write_xyz(root / "examples" / "water_box.xyz", positions, box, "0.70")
    rows = ["  " + ", ".join(f"{q}" for q in CHARGES) + "," for _ in range(n)]
    (root / "examples" / "uff_water_box_npt.toml").write_text(
        TOML.format(box=f"{box:.2f}", charges="\n".join(rows)), encoding="utf-8"
    )
    tip_box = TIP3P_SIDE * TIP3P_SPACING
    write_xyz(
        root / "examples" / "water_box_tip3p.xyz",
        place_waters(TIP3P_SIDE, TIP3P_SPACING, TIP3P_MIN_DISTANCE, 1),
        tip_box,
        "1.00",
    )
    (root / "examples" / "classical_tip3p_water_box_npt.toml").write_text(
        TIP3P_TOML.format(box=f"{tip_box:.2f}"), encoding="utf-8"
    )
    print("wrote the UFF and the TIP3P water boxes and their TOML files in examples/")


if __name__ == "__main__":
    main()
