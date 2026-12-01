"""Write examples/ethane_box.xyz (125 clash-free, randomly oriented ethanes at 0.50 g/cm^3) and
examples/classical_ethane_opls_npt.toml (OPLS-AA, DSF Coulomb, H-bond constraints, NPT at 184 K)."""

from pathlib import Path

import numpy as np

from gqteaMD.core.masses import masses_for_symbols

SIDE = 5  # 5 x 5 x 5 = 125 ethanes
DENSITY = 0.50  # g/cm^3 at the start
AVOGADRO_PER_MOL_1E24 = 0.602214076  # N_A in 1e24 / mol: g/cm^3 -> amu/A^3
MIN_DISTANCE = 2.0  # angstrom between atoms of different ethanes
SYMBOLS = ["C", "C"] + ["H"] * 6
MOLAR_MASS = float(sum(masses_for_symbols(SYMBOLS)))  # g/mol, about 30.069

# Measured on the 30 ps NPT run of the example (last 15 ps).
MEASURED_DENSITY = "0.54"

TOML = """# OPLS-AA ethane, 125 molecules, NPT at 184 K (the normal boiling point) and 1 bar: C-rescale
# barostat, Langevin thermostat, damped shifted-force Coulomb, C-H bonds constrained (1 fs steps),
# flexible angles and the H-C-C-H torsion. Parameters: OPLS-AA (Jorgensen et al., J. Am. Chem.
# Soc. 118, 11225, 1996), kcal/mol; OPLS lists K for K (x - x0)^2, gqteaMD uses 1/2 k (x - x0)^2,
# so k = 2 K; geometric combining rule; 1-4 pairs scaled by 0.5. It starts at 0.50 g/cm^3.
{density_note}# Made by tools/make_ethane_box.py.
[input]
xyz = "ethane_box.xyz"

[cell]
a = {box}
b = {box}
c = {box}

[dynamics]
timestep_fs = 1.0
steps = 30000
temperature_K = 184.0
seed = 1
thermostat = "langevin"
thermostat_tau_fs = 100.0
barostat = "c-rescale"
pressure_bar = 1.0
barostat_tau_fs = 2000.0
barostat_compressibility_per_bar = 2.0e-4
barostat_interval = 10

[constraints]
h_bonds = true

[force_provider]
type = "classical"
energy_unit = "kcal/mol"
atom_types = {{ repeat = ["CT", "CT", "HC", "HC", "HC", "HC", "HC", "HC"] }}
detect_bonds = true
combining_rule = "geometric"
cutoff_angstrom = 10.0
coulomb = "dsf"
dsf_alpha_per_angstrom = 0.2
tail_correction = true
type_charges = {{ CT = -0.18, HC = 0.06 }}
lj_14_scale = 0.5
electrostatic_14_scale = 0.5

[force_provider.lennard_jones.CT]
epsilon = 0.066
sigma_angstrom = 3.5

[force_provider.lennard_jones.HC]
epsilon = 0.030
sigma_angstrom = 2.5

[force_provider.bond_types."CT-CT"]
k = 536.0  # 2 x 268.0
r0 = 1.529

[force_provider.bond_types."CT-HC"]
k = 680.0  # 2 x 340.0
r0 = 1.090

[force_provider.angle_types."HC-CT-HC"]
k = 66.0  # 2 x 33.0
theta0 = 107.8

[force_provider.angle_types."CT-CT-HC"]
k = 75.0  # 2 x 37.5
theta0 = 110.7

[force_provider.dihedral_types."HC-CT-CT-HC"]
opls = [0.0, 0.0, 0.300, 0.0]

[output]
trajectory = "ethane_npt_traj.xyz"
log = "ethane_npt.log"
log_interval = 100

[restart]
interval = 1000
"""

# Staggered ethane (angstrom): C-H 1.090, C-C 1.529, H-C-C 110.7 degrees.
ETHANE = np.array(
    [
        [0.0, 0.0, 0.7645],
        [0.0, 0.0, -0.7645],
        *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), 1.1498] for a in (0, 120, 240)],
        *[[1.01963 * np.cos(np.radians(a)), 1.01963 * np.sin(np.radians(a)), -1.1498] for a in (60, 180, 300)],
    ]
)


def box_length() -> float:
    """Edge of the cubic box (angstrom, two decimals) holding SIDE^3 ethanes at DENSITY."""
    n = SIDE**3
    return round((n * MOLAR_MASS / (DENSITY * AVOGADRO_PER_MOL_1E24)) ** (1.0 / 3.0), 2)


def place_ethanes(side: int, box: float, min_distance: float, seed: int) -> np.ndarray:
    """Place side^3 randomly oriented ethanes on a grid; return the wrapped positions (8 per ethane)."""
    spacing = box / side
    rng = np.random.default_rng(seed)
    placed: list[np.ndarray] = []
    for a in range(side):
        for b in range(side):
            for c in range(side):
                center = (np.array([a, b, c]) + 0.5) * spacing
                for _attempt in range(5000):
                    q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
                    molecule = center + ETHANE @ q.T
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


def write_xyz(path: Path, positions: np.ndarray, box: float) -> None:
    n = len(positions) // 8
    symbols = SYMBOLS * n
    lines = [str(len(positions)), f"{n} ethanes, box {box:.2f} angstrom, {DENSITY:.2f} g/cm^3"]
    lines += [f"{s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, (x, y, z) in zip(symbols, positions)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    box = box_length()
    write_xyz(root / "examples" / "ethane_box.xyz", place_ethanes(SIDE, box, MIN_DISTANCE, 0), box)
    note = (
        "# The Langevin thermostat shares the kinetic energy equally between translation, rotation and\n"
        "# vibration (186, 185 and 185 K at a 184 K target); a global thermostat (Bussi, Nose-Hoover) can\n"
        "# leave translation and rotation hot and internal vibrations cold for tens of ps in flexible\n"
        "# molecules started from a lattice.\n"
        f"# It settles at about {MEASURED_DENSITY} g/cm^3 (0.540 +- 0.008, mean of the last 15 ps of the 30 ps run;\n"
        "# pressure -54 +- 246 bar); the experimental density of liquid ethane at its boiling point is about\n"
        "# 0.54 g/cm^3. The run takes about 70 min on one core.\n"
    )
    (root / "examples" / "classical_ethane_opls_npt.toml").write_text(
        TOML.format(box=f"{box:.2f}", density_note=note), encoding="utf-8"
    )
    print(f"wrote the ethane box ({box:.2f} angstrom) and its TOML file in examples/")


if __name__ == "__main__":
    main()
