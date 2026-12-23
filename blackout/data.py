"""Turn RTE's open data into the hard days used by the game.

    python -m blackout.data download   # about 60 MB, needs a few minutes
    python -m blackout.data build      # writes data/days.npz and blackout/limits.json

Source: RTE, eco2mix regional and national data, published on ODRE under the Licence Ouverte 2.0 (Etalab).
"""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from . import grid as g

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
API = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
REGIONAL = ["consommation", "thermique", "nucleaire", "eolien", "solaire", "hydraulique", "bioenergies"]
NATIONAL = [
    "consommation", "prevision_j1", "nucleaire", "eolien", "solaire", "bioenergies", "hydraulique", "hydraulique_fil_eau_eclusee",
    "hydraulique_lacs", "ech_physiques",
]  # fmt: skip
WINTER_PEAK, SUMMER_PEAK = 15.0, 6.0  # GW that must come from controllable sources for a day to count as hard
HEADROOM = 1.2  # link limits: 20% above the 99.9th percentile of past flows
SPLIT = {"train": ("2013", "2020"), "val": ("2021", "2021"), "test": ("2022", "2026")}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, select in [("regional", "code_insee_region,date,heure," + ",".join(REGIONAL)), ("national", "date,heure," + ",".join(NATIONAL))]:
        url = f"{API}/eco2mix-{name}-cons-def/exports/parquet?select={select}"
        print("downloading", url)
        urllib.request.urlretrieve(url, RAW / f"{name}.parquet")


def _cube(frame, columns, dates, codes=None):
    """(days, 48, [regions,] columns) in GW. Missing half hours stay NaN."""
    import pandas as pd

    frame = frame[frame.date.astype(str).isin(dates)]
    day = pd.Categorical(frame.date.astype(str), categories=dates).codes
    slot = frame.heure.str[:2].astype(int) * 2 + frame.heure.str[3:5].astype(int) // 30
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float) / 1000
    if codes is None:
        out = np.full((len(dates), 48, len(columns)), np.nan)
        out[day, slot] = values
    else:
        region = pd.Categorical(frame.code_insee_region.astype(str), categories=codes).codes
        out = np.full((len(dates), 48, len(codes), len(columns)), np.nan)
        out[day, slot, region] = values
    return out


def load():
    """Every complete, plausible day: dates and a dict of arrays in GW."""
    import pandas as pd

    national = pd.read_parquet(RAW / "national.parquet", columns=["date", "heure", *NATIONAL])
    national = national[national.heure.str[3:5].isin(["00", "30"]) & national.consommation.notna()]
    regional = pd.read_parquet(RAW / "regional.parquet", columns=["code_insee_region", "date", "heure", *REGIONAL])
    dates = sorted(set(national.date.astype(str)) & set(regional.date.astype(str)))
    n = dict(zip(NATIONAL, np.moveaxis(_cube(national, NATIONAL, dates), -1, 0)))
    r = _cube(regional, REGIONAL, dates, [x[1] for x in g.REGIONS])
    demand = r[..., 0]
    r[..., 1:] = np.nan_to_num(r[..., 1:]).clip(0)  # sources a region does not have are empty

    river = np.clip(n["hydraulique_fil_eau_eclusee"] / n["hydraulique"], 0, 1)
    out = dict(
        demand=demand,
        nuclear=r[..., 2],
        wind=r[..., 3],
        solar=r[..., 4],
        # The regional data does not say which hydro is run-of-river, so every region gets the national share.
        river=r[..., 5] * river[..., None],
        bio=r[..., 6],
    )
    forecast = n["prevision_j1"] / n["consommation"]
    lakes = n["hydraulique_lacs"].clip(0).sum(1) * g.STEP_H
    jump = np.abs(np.diff(demand, axis=1)).max(1) / np.nanmedian(demand, axis=1)
    good = (
        np.isfinite(demand).all((1, 2))
        & np.isfinite(forecast).all(1)
        & np.isfinite(out["river"]).all((1, 2))
        & np.isfinite(lakes)
        & (jump.max(1) < 0.35)  # meter glitches: a region losing a third of its demand in half an hour
        & (demand.min(1) / np.median(demand, axis=1) > 0.4).all(1)
        & (np.abs(demand.sum(2) / n["consommation"] - 1).max(1) < 0.05)
        & (np.abs(forecast - 1).max(1) < 0.15)
    )
    out |= dict(forecast=forecast, lakes=lakes, exchange=n["ech_physiques"], thermal=r[..., 1], all_hydro=r[..., 5])
    print(f"{len(dates)} days, {good.sum()} complete and plausible")
    return np.array(dates)[good], {k: v[good] for k, v in out.items()}


def ptdf():
    """Flow on each link per GW injected in each region (balance taken up by region 0)."""
    a = np.zeros((g.L, g.N))
    a[np.arange(g.L), g.FROM], a[np.arange(g.L), g.TO] = 1, -1
    b = a.T @ (g.SUSCEPTANCE[:, None] * a)
    inverse = np.zeros((g.N, g.N))
    inverse[1:, 1:] = np.linalg.inv(b[1:, 1:])
    return g.SUSCEPTANCE[:, None] * a @ inverse


def link_limits(dates, d):
    """Size each link from the flows that the balances of 2013-2020 would have caused, whole years, not only hard days."""
    past = dates < "2021"
    made = sum(d[k][past] for k in ["nuclear", "wind", "solar", "bio", "thermal", "all_hydro"])
    net = made - d["demand"][past]
    net -= net.sum(2, keepdims=True) * g.IMPORTS / g.IMPORTS.sum()  # the rest crossed a border
    flow = np.abs(net @ ptdf().T).reshape(-1, g.L)
    return np.round(np.maximum(np.quantile(flow, 0.999, axis=0) * HEADROOM, 1.5), 1)


def build():
    dates, d = load()
    limits = link_limits(dates, d)
    (Path(__file__).parent / "limits.json").write_text(json.dumps(dict(zip(["-".join(x) for x in g.LINKS], limits.tolist())), indent=1))
    need = (d["demand"] - d["nuclear"] - d["wind"] - d["solar"] - d["river"] - d["bio"]).sum(2).max(1)
    summer = np.array([x[5:7] in ("06", "07", "08") for x in dates])
    hard = need > np.where(summer, SUMMER_PEAK, WINTER_PEAK)
    keep = {k: np.round(d[k][hard] * 1000).astype(np.int16) for k in ["demand", "nuclear", "wind", "solar", "river", "bio"]}
    keep |= {k: d[k][hard].astype(np.float32) for k in ["lakes", "forecast"]}
    np.savez_compressed(ROOT / "data" / "days.npz", dates=dates[hard], **keep)
    for name, (a, b) in SPLIT.items():
        inside = np.array([a <= x[:4] <= b for x in dates[hard]])
        print(name, inside.sum(), "hard days, of which summer", (inside & summer[hard]).sum())
    print("limits (GW)", dict(zip(["-".join(x) for x in g.LINKS], limits.tolist())))
    print("need of hard days (GW), quantiles", np.quantile(need[hard], [0, 0.25, 0.5, 0.75, 0.95, 1]).round(1))
    print("lake energy (GWh)", np.quantile(d["lakes"][hard], [0, 0.25, 0.5, 0.75, 1]).round(0))
    print("thermal max", dict(zip(g.CODES, np.quantile(d["thermal"], 0.999, axis=(0, 1)).round(1))))


if __name__ == "__main__":
    {"download": download, "build": build}[sys.argv[1]]()
