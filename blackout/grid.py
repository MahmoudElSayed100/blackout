"""The simplified network: 12 regions, 23 links, and what each region can produce on request.

The regions are real. The links are NOT RTE's real lines: each one stands for every circuit between two
neighbouring regions. Link limits are derived from regional balances of 2013-2020 (see `data.link_limits`).
Capacities are rounded from the highest values in the same open data.
All powers are in GW, all energies in GWh.
"""

import numpy as np

# code, INSEE code, name, longitude, latitude of the hub, zone (0 north, 1 south)
REGIONS = [
    ("HDF", "32", "Hauts-de-France", 2.75, 50.05, 0),
    ("NOR", "28", "Normandie", 0.10, 49.15, 0),
    ("IDF", "11", "Île-de-France", 2.45, 48.72, 0),
    ("GES", "44", "Grand Est", 5.55, 48.65, 0),
    ("BRE", "53", "Bretagne", -2.90, 48.15, 0),
    ("PDL", "52", "Pays de la Loire", -0.85, 47.45, 0),
    ("CVL", "24", "Centre-Val de Loire", 1.65, 47.40, 0),
    ("BFC", "27", "Bourgogne-Franche-Comté", 4.75, 47.15, 1),
    ("NAQ", "75", "Nouvelle-Aquitaine", 0.15, 45.10, 1),
    ("ARA", "84", "Auvergne-Rhône-Alpes", 4.45, 45.45, 1),
    ("OCC", "76", "Occitanie", 2.10, 43.75, 1),
    ("PAC", "93", "Provence-Alpes-Côte d'Azur", 6.05, 43.85, 1),
]
CODES = [r[0] for r in REGIONS]
N = len(REGIONS)
ZONE = np.array([r[5] for r in REGIONS])

LINKS = [
    ("IDF", "HDF"), ("IDF", "NOR"), ("IDF", "CVL"), ("IDF", "GES"), ("IDF", "BFC"), ("HDF", "NOR"), ("HDF", "GES"),
    ("NOR", "BRE"), ("NOR", "PDL"), ("NOR", "CVL"), ("BRE", "PDL"), ("PDL", "CVL"), ("PDL", "NAQ"), ("CVL", "NAQ"),
    ("CVL", "BFC"), ("CVL", "ARA"), ("GES", "BFC"), ("BFC", "ARA"), ("NAQ", "OCC"), ("NAQ", "ARA"), ("OCC", "ARA"),
    ("OCC", "PAC"), ("ARA", "PAC"),
]  # fmt: skip
L = len(LINKS)
FROM = np.array([CODES.index(a) for a, _ in LINKS])
TO = np.array([CODES.index(b) for _, b in LINKS])
# These links never fail in training, so failures there are new to the agent when it is tested.
UNSEEN_LINKS = [CODES.index(a) * 100 + CODES.index(b) for a, b in [("IDF", "CVL"), ("BRE", "PDL"), ("GES", "BFC"), ("NAQ", "OCC"), ("ARA", "PAC")]]
UNSEEN = np.array([f * 100 + t in UNSEEN_LINKS for f, t in zip(FROM, TO)])


def _distance():
    lon = np.radians([r[3] for r in REGIONS])
    lat = np.radians([r[4] for r in REGIONS])
    a = np.sin((lat[TO] - lat[FROM]) / 2) ** 2 + np.cos(lat[FROM]) * np.cos(lat[TO]) * np.sin((lon[TO] - lon[FROM]) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


# Longer links resist more. Only the ratios matter in a DC power flow.
SUSCEPTANCE = np.round(200 / _distance(), 3)


def _by_region(**gw):
    return np.array([gw.get(c, 0.0) for c in CODES])


GAS = _by_region(HDF=2.6, NOR=1.0, IDF=1.0, GES=2.0, BRE=0.4, PDL=1.6, ARA=0.8, OCC=0.4, NAQ=0.4, PAC=2.2, BFC=0.3)  # all fossil plants
HYDRO = _by_region(ARA=3.0, OCC=1.7, PAC=1.2, NAQ=0.7, BFC=0.2, BRE=0.0)  # reservoirs only
STORAGE = _by_region(ARA=2.3, GES=0.8, OCC=0.6, PAC=0.5)  # pumped storage
IMPORTS = _by_region(HDF=4.0, GES=4.0, NOR=1.0, BFC=1.2, ARA=1.6, PAC=0.8, OCC=1.4, NAQ=1.0)
EXPORTS = 1.2 * IMPORTS
RESERVE = _by_region(HDF=0.5, NOR=0.3, IDF=0.4, GES=0.3, PDL=0.2, BRE=0.2, NAQ=0.2, ARA=0.4, OCC=0.2, PAC=0.3)  # emergency only

LEVERS = ["gas_north", "gas_south", "imports_north", "imports_south", "hydro", "storage"]
K = len(LEVERS)
LEVER_CAP = np.stack([GAS * (ZONE == 0), GAS * (ZONE == 1), IMPORTS * (ZONE == 0), IMPORTS * (ZONE == 1), HYDRO, STORAGE])  # (6, 12)
LEVER_LOW = np.array([0, 0, 0, 0, 0, -1.0])  # storage below zero means filling it
RAMP = np.array([0.12, 0.12, 0.15, 0.15, 0.40, 0.50])  # share of the capacity per half hour

STEP_H = 0.5
STEPS = 48
STORE_GWH = 24.0
STORE_START = 0.6
STORE_EFF = 0.8  # paid when filling
CUT_SHARE = 0.15  # share of a region that a planned cut switches off

TRIP_NOW = 1.4  # above this loading a link trips at once
TRIP_AFTER = 2  # ... or after this many half hours in a row above 100%
LOCK_STEPS = 6  # a tripped link is out for three hours
MAX_ROUNDS = 10

# Money in EUR per MWh, CO2 in tonnes per MWh. Rounded, chosen by us: see docs/MODEL.md.
COST = dict(gas=95.0, imports=115.0, hydro=25.0, reserve=400.0, export=-35.0, dark=10_000.0, stored=80.0)
CO2 = dict(gas=0.45, imports=0.30, reserve=0.70)
CO2_PRICE = 80.0
SWITCH_COST = 20_000.0  # EUR per switching action, so nobody flips links for fun
HOMES_PER_GW = 1_000_000  # 1 MW is about 1,000 homes, a common rule of thumb
