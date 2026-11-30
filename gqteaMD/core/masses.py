"""Built-in atomic mass table in unified atomic mass units (amu).

Elements 1-118. Values are the IUPAC 2016 standard atomic weights (abridged
conventional values) as tabulated by ASE (``ase.data.atomic_masses_iupac2016``);
for elements without a standard atomic weight, the mass of the longest-lived
isotope. One deliberate exception: hydrogen keeps gqteaMD's historical value
1.00784 (the lower bound of the IUPAC interval) instead of 1.008, so existing
trajectories are unchanged.
"""

ATOMIC_MASSES = {
    "H": 1.00784,  # 1
    "He": 4.002602,  # 2
    "Li": 6.94,  # 3
    "Be": 9.0121831,  # 4
    "B": 10.81,  # 5
    "C": 12.011,  # 6
    "N": 14.007,  # 7
    "O": 15.999,  # 8
    "F": 18.998403163,  # 9
    "Ne": 20.1797,  # 10
    "Na": 22.98976928,  # 11
    "Mg": 24.305,  # 12
    "Al": 26.9815385,  # 13
    "Si": 28.085,  # 14
    "P": 30.973761998,  # 15
    "S": 32.06,  # 16
    "Cl": 35.45,  # 17
    "Ar": 39.948,  # 18
    "K": 39.0983,  # 19
    "Ca": 40.078,  # 20
    "Sc": 44.955908,  # 21
    "Ti": 47.867,  # 22
    "V": 50.9415,  # 23
    "Cr": 51.9961,  # 24
    "Mn": 54.938044,  # 25
    "Fe": 55.845,  # 26
    "Co": 58.933194,  # 27
    "Ni": 58.6934,  # 28
    "Cu": 63.546,  # 29
    "Zn": 65.38,  # 30
    "Ga": 69.723,  # 31
    "Ge": 72.63,  # 32
    "As": 74.921595,  # 33
    "Se": 78.971,  # 34
    "Br": 79.904,  # 35
    "Kr": 83.798,  # 36
    "Rb": 85.4678,  # 37
    "Sr": 87.62,  # 38
    "Y": 88.90584,  # 39
    "Zr": 91.224,  # 40
    "Nb": 92.90637,  # 41
    "Mo": 95.95,  # 42
    "Tc": 97.90721,  # 43
    "Ru": 101.07,  # 44
    "Rh": 102.9055,  # 45
    "Pd": 106.42,  # 46
    "Ag": 107.8682,  # 47
    "Cd": 112.414,  # 48
    "In": 114.818,  # 49
    "Sn": 118.71,  # 50
    "Sb": 121.76,  # 51
    "Te": 127.6,  # 52
    "I": 126.90447,  # 53
    "Xe": 131.293,  # 54
    "Cs": 132.90545196,  # 55
    "Ba": 137.327,  # 56
    "La": 138.90547,  # 57
    "Ce": 140.116,  # 58
    "Pr": 140.90766,  # 59
    "Nd": 144.242,  # 60
    "Pm": 144.91276,  # 61
    "Sm": 150.36,  # 62
    "Eu": 151.964,  # 63
    "Gd": 157.25,  # 64
    "Tb": 158.92535,  # 65
    "Dy": 162.5,  # 66
    "Ho": 164.93033,  # 67
    "Er": 167.259,  # 68
    "Tm": 168.93422,  # 69
    "Yb": 173.054,  # 70
    "Lu": 174.9668,  # 71
    "Hf": 178.49,  # 72
    "Ta": 180.94788,  # 73
    "W": 183.84,  # 74
    "Re": 186.207,  # 75
    "Os": 190.23,  # 76
    "Ir": 192.217,  # 77
    "Pt": 195.084,  # 78
    "Au": 196.966569,  # 79
    "Hg": 200.592,  # 80
    "Tl": 204.38,  # 81
    "Pb": 207.2,  # 82
    "Bi": 208.9804,  # 83
    "Po": 208.98243,  # 84
    "At": 209.98715,  # 85
    "Rn": 222.01758,  # 86
    "Fr": 223.01974,  # 87
    "Ra": 226.02541,  # 88
    "Ac": 227.02775,  # 89
    "Th": 232.0377,  # 90
    "Pa": 231.03588,  # 91
    "U": 238.02891,  # 92
    "Np": 237.04817,  # 93
    "Pu": 244.06421,  # 94
    "Am": 243.06138,  # 95
    "Cm": 247.07035,  # 96
    "Bk": 247.07031,  # 97
    "Cf": 251.07959,  # 98
    "Es": 252.083,  # 99
    "Fm": 257.09511,  # 100
    "Md": 258.09843,  # 101
    "No": 259.101,  # 102
    "Lr": 262.11,  # 103
    "Rf": 267.122,  # 104
    "Db": 268.126,  # 105
    "Sg": 271.134,  # 106
    "Bh": 270.133,  # 107
    "Hs": 269.1338,  # 108
    "Mt": 278.156,  # 109
    "Ds": 281.165,  # 110
    "Rg": 281.166,  # 111
    "Cn": 285.177,  # 112
    "Nh": 286.182,  # 113
    "Fl": 289.19,  # 114
    "Mc": 289.194,  # 115
    "Lv": 293.204,  # 116
    "Ts": 293.208,  # 117
    "Og": 294.214,  # 118
}


def masses_for_symbols(symbols: list[str]) -> list[float]:
    """Return atomic masses for an ordered list of element symbols."""
    masses = []
    for symbol in symbols:
        try:
            masses.append(ATOMIC_MASSES[symbol])
        except KeyError as exc:
            raise ValueError(f"No built-in atomic mass for element {symbol!r}") from exc
    return masses
