"""Write examples/water_box.xyz (216 clash-free, randomly oriented waters at 0.70 g/cm^3) and
examples/uff_water_box_npt.toml (UFF, DSF Coulomb, H-bond constraints, NPT at 300 K and 1 bar)."""

from pathlib import Path

import numpy as np

SPACING = 3.5  # angstrom between water centers: 0.70 g/cm^3
SIDE = 6  # 6 x 6 x 6 = 216 waters, box 21.0 angstrom
MIN_DISTANCE = 2.0  # angstrom between atoms of different waters
CHARGES = (-0.834, 0.417, 0.417)  # TIP3P

TOML = """# A UFF water box, 216 molecules, NPT at 300 K and 1 bar: C-rescale barostat, Bussi thermostat,
# damped shifted-force Coulomb, H-bond constraints (1 fs steps). It starts at 0.70 g/cm^3.
# UFF is not a water model: with it this box is above 1 bar at that density (about +280 bar on
# average) and the barostat lets it expand slowly (0.685 g/cm^3 after 10 ps, not yet at
# equilibrium). The density it reaches is UFF's, not water's. Made by tools/make_water_box.py.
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
thermostat = "bussi"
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


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    water = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])
    box = SIDE * SPACING
    rng = np.random.default_rng(0)
    placed: list[np.ndarray] = []
    for a in range(SIDE):
        for b in range(SIDE):
            for c in range(SIDE):
                center = (np.array([a, b, c]) + 0.5) * SPACING
                for _attempt in range(5000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    molecule = center + (water - water.mean(axis=0)) @ q.T
                    if not placed:
                        break
                    others = np.concatenate(placed)
                    d = molecule[:, None, :] - others[None, :, :]
                    d -= box * np.rint(d / box)
                    if np.min(np.linalg.norm(d, axis=2)) > MIN_DISTANCE:
                        break
                else:
                    raise RuntimeError("no clash-free orientation found")
                placed.append(molecule)
    positions = np.concatenate(placed) % box
    symbols = ["O", "H", "H"] * len(placed)
    lines = [str(len(positions)), f"{len(placed)} waters, box {box:.2f} angstrom, 0.70 g/cm^3"]
    lines += [f"{s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, (x, y, z) in zip(symbols, positions)]
    (root / "examples" / "water_box.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = ["  " + ", ".join(f"{q}" for q in CHARGES) + "," for _ in placed]
    (root / "examples" / "uff_water_box_npt.toml").write_text(
        TOML.format(box=f"{box:.2f}", charges="\n".join(rows)), encoding="utf-8"
    )
    print("wrote examples/water_box.xyz and examples/uff_water_box_npt.toml")


if __name__ == "__main__":
    main()
