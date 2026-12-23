"""Region outlines, cities and small lights for the map -> web/src/map.json.

    python scripts/make_map.py simplified-regions.geojson

Outlines: IGN Admin Express, Licence Ouverte, through github.com/gregoiredavid/france-geojson, simplified with mapshaper
(-simplify 9% weighted keep-shapes -clean, precision 0.01). City sizes are rounded; the small lights are scattered around
the cities at random and are decoration: one light is not one place.
"""

import json
import sys

import numpy as np

from blackout import grid as g
from blackout.data import ROOT

# name, longitude, latitude, people in the urban area in thousands (rounded)
CITIES = """Paris 2.35 48.86 10800|Lyon 4.84 45.76 2280|Marseille 5.37 43.30 1880|Toulouse 1.44 43.60 1470|Bordeaux -0.58 44.84 1380|Lille 3.06 50.63 1510
Nice 7.27 43.70 620|Nantes -1.55 47.22 1010|Strasbourg 7.75 48.57 860|Rennes -1.68 48.11 760|Grenoble 5.72 45.19 720|Rouen 1.10 49.44 700|Montpellier 3.88 43.61 800|Toulon 5.93 43.12 580
Avignon 4.81 43.95 340|Saint-Etienne 4.39 45.44 500|Tours 0.68 47.39 520|Clermont-Ferrand 3.09 45.78 500|Nancy 6.18 48.69 510|Orleans 1.91 47.90 450|Angers -0.55 47.47 440|Caen -0.37 49.18 470|Metz 6.18 49.12 370|Dijon 5.04 47.32 390
Le-Mans 0.20 48.00 370|Reims 4.03 49.26 320|Perpignan 2.90 42.70 330|Brest -4.49 48.39 370|Bayonne -1.47 43.49 310|Le-Havre 0.11 49.49 340|Limoges 1.26 45.83 300|Mulhouse 7.34 47.75 410|Dunkerque 2.38 51.03 230|Amiens 2.30 49.89 350|Poitiers 0.34 46.58 270|Besancon 6.02 47.24 280
Nimes 4.36 43.84 270|Pau -0.37 43.30 240|Annecy 6.13 45.90 290|Chambery 5.92 45.57 250|Troyes 4.07 48.30 210|Lorient -3.37 47.75 220|Saint-Nazaire -2.21 47.28 215|La-Rochelle -1.15 46.16 210|Valence 4.89 44.93 250|Quimper -4.10 48.00 125|Saint-Brieuc -2.76 48.51 170|Vannes -2.76 47.66 150
Cherbourg -1.62 49.64 150|Calais 1.86 50.95 125|Boulogne 1.61 50.73 130|Lens 2.83 50.43 540|Valenciennes 3.52 50.36 390|Saint-Quentin 3.29 49.85 110|Charleville 4.72 49.77 100|Epinal 6.45 48.17 110|Colmar 7.36 48.08 200|Belfort 6.86 47.64 180|Auxerre 3.57 47.80 90|Nevers 3.16 46.99 100
Bourges 2.40 47.08 140|Chateauroux 1.69 46.81 100|Blois 1.33 47.59 130|Chartres 1.49 48.45 150|Evreux 1.15 49.02 110|Alencon 0.09 48.43 60|Laval -0.77 48.07 120|Cholet -0.88 47.06 110|La-Roche-sur-Yon -1.43 46.67 130|Niort -0.46 46.32 160|Angouleme 0.16 45.65 180|Perigueux 0.72 45.18 110|Agen 0.62 44.20 110
Mont-de-Marsan -0.50 43.89 60|Tarbes 0.07 43.23 120|Albi 2.15 43.93 110|Rodez 2.57 44.35 80|Beziers 3.21 43.34 180|Carcassonne 2.35 43.21 100|Aurillac 2.44 44.93 60|Le-Puy 3.88 45.04 80|Montlucon 2.60 46.34 80|Vichy 3.42 46.13 90|Roanne 4.07 46.03 110|Bourg 5.23 46.20 130|Macon 4.83 46.31 90|Chalon 4.85 46.78 150
Gap 6.08 44.56 60|Digne 6.24 44.09 30|Frejus 6.74 43.43 110|Cannes 7.01 43.55 370|Ales 4.08 44.12 110|Brive 1.53 45.16 110|Montauban 1.35 44.02 120|Saint-Malo -2.01 48.65 90|Chaumont 5.14 48.11 40|Verdun 5.38 49.16 40|Beauvais 2.08 49.43 120|Compiegne 2.83 49.42 110|Creil 2.48 49.26 120|Meaux 2.88 48.96 130|Melun 2.66 48.54 200|Annemasse 6.23 46.19 280"""  # fmt: skip


def inside(rings, x, y):
    hit = False
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                hit = not hit
    return hit


shapes = json.loads(open(sys.argv[1]).read())["features"]
regions = {}
for f in shapes:
    polys = f["geometry"]["coordinates"]
    regions[f["properties"]["code"]] = [r for p in (polys if f["geometry"]["type"] == "MultiPolygon" else [polys]) for r in p]
rings = [regions[r[1]] for r in g.REGIONS]
where = lambda x, y: next((i for i, r in enumerate(rings) if inside(r, x, y)), -1)  # noqa: E731

rng = np.random.default_rng(2)
cities, lights = [], []
for line in CITIES.replace("\n", "|").split("|"):
    name, x, y, people = line.rsplit(" ", 3)
    x, y, people = float(x), float(y), int(people)
    home = where(x, y)
    if home < 0:  # a harbour just outside the simplified coast
        home = min(range(g.N), key=lambda i: min(np.hypot(px - x, py - y) for r in rings[i] for px, py in r))
    cities.append([name.replace("-", " ") if name.startswith("L") else name, x, y, people, home])
    count = int(4 + 2.6 * people**0.5)
    spread = 0.05 + 0.0042 * people**0.5
    for _ in range(count):
        r = abs(rng.normal()) * spread
        a = rng.uniform(0, 2 * np.pi)
        px, py = x + r * np.cos(a) * 1.45, y + r * np.sin(a)
        if (i := where(px, py)) >= 0:
            lights.append([round(px, 3), round(py, 3), i])
for i, r in enumerate(rings):  # villages
    pts = np.array([p for ring in r for p in ring])
    area = (np.ptp(pts[:, 0])) * np.ptp(pts[:, 1])
    for _ in range(int(area * 9)):
        px, py = rng.uniform(pts[:, 0].min(), pts[:, 0].max()), rng.uniform(pts[:, 1].min(), pts[:, 1].max())
        if inside(r, px, py):
            lights.append([round(px, 3), round(py, 3), i])
path = ROOT / "web" / "src" / "map.json"
path.write_text(json.dumps(dict(rings=rings, cities=cities, lights=lights), ensure_ascii=False, separators=(",", ":")) + "\n")
print(len(cities), "cities", len(lights), "lights", path.stat().st_size // 1024, "KB")
