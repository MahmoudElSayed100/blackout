"""A scenario is one real hard day plus invented trouble: a cold evening, the wind dropping, a failed link, a heatwave.

`make(days, rng)` builds a batch. Everything is an array with the batch first, so thousands of days run side by side.
What the player and the agent can know in advance is kept apart in `ahead`: the forecast of the next 8 hours, which never
contains an event before it was announced or has started.
"""

from dataclasses import dataclass, fields

import numpy as np

from . import grid as g
from .data import ROOT, SPLIT

AHEAD = 16  # forecast horizon in half hours
MAX_EVENTS = 3
KINDS = ["none", "cold", "wind", "link", "heat"]


@dataclass
class Batch:
    day: np.ndarray  # (B,) index into the days file
    demand: np.ndarray  # (B, 48, 12) GW, events included; the same for the next five
    nuclear: np.ndarray
    wind: np.ndarray
    solar: np.ndarray
    river: np.ndarray
    bio: np.ndarray
    derate: np.ndarray  # (B, 48) factor on link limits
    failed: np.ndarray  # (B, 48, L) links down because of an event
    water: np.ndarray  # (B,) GWh in the reservoirs for this day
    ahead: np.ndarray  # (B, 48, 16, 2) forecast of the power needed from controllable sources, north and south
    ahead_net: np.ndarray  # (B, 48, 16, 12) the same by region, only used by the optimiser
    ahead_derate: np.ndarray  # (B, 48, 16)
    start: np.ndarray  # (B, 6) levers at midnight
    kind: np.ndarray  # (B, 3) index into KINDS
    begin: np.ndarray  # (B, 3) first half hour of each event
    end: np.ndarray
    known: np.ndarray  # half hour from which it is announced or visible
    size: np.ndarray
    link: np.ndarray  # (B, 3) link of a "link" event, else -1

    def __len__(self):
        return len(self.day)

    def pick(self, index):
        return Batch(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


class Days:
    def __init__(self, split=None):
        with np.load(ROOT / "data" / "days.npz") as z:
            d = {k: z[k] for k in z.files}
        keep = np.ones(len(d["dates"]), bool)
        if split:
            a, b = SPLIT[split]
            keep = np.array([a <= x[:4] <= b for x in d["dates"]])
        self.dates = d["dates"][keep]
        self.lakes = d["lakes"][keep].astype(float)
        self.forecast = d["forecast"][keep].astype(float)
        self.exo = {k: d[k][keep] / 1000 for k in ["demand", "nuclear", "wind", "solar", "river", "bio"]}

    def __len__(self):
        return len(self.dates)


def _plateau(begin, end, rise):
    """0 outside, 1 inside, with straight edges of `rise` half hours. (B, 48)"""
    t = np.arange(g.STEPS)
    return np.clip(np.minimum((t - begin[..., None] + 1) / rise, (end[..., None] - t) / rise), 0, 1)


def _draw_events(dates, rng, unseen):
    b = len(dates)
    month = np.array([int(x[5:7]) for x in dates])
    summer, winter = (month >= 6) & (month <= 8), (month >= 11) | (month <= 3)
    kind = np.zeros((b, MAX_EVENTS), int)
    begin, end, known = np.zeros((b, 3), int), np.zeros((b, 3), int), np.full((b, 3), 99)
    size, link = np.zeros((b, 3)), np.full((b, 3), -1)

    # slot 0: weather. A cold evening (or morning) in winter, a heatwave in summer.
    cold = winter & (rng.random(b) < 0.65)
    morning = rng.random(b) < 0.25
    at = np.where(morning, rng.integers(12, 15, b), rng.integers(32, 36, b))
    long = np.where(morning, rng.integers(8, 12, b), rng.integers(8, 12, b))
    strength = rng.uniform(0.06, 0.12, b)
    heat = summer & (rng.random(b) < 0.75)
    kind[:, 0] = np.where(cold, 1, np.where(heat, 4, 0))
    begin[:, 0] = np.where(cold, at, np.where(heat, rng.integers(20, 24, b), 0))
    end[:, 0] = np.where(cold, np.minimum(at + long, 47), np.where(heat, rng.integers(40, 45, b), 0))
    known[:, 0] = np.where(cold, begin[:, 0] - 8, np.where(heat, 12, 99))
    size[:, 0] = np.where(cold | heat, strength, 0)

    # slot 1: the wind drops, without warning.
    drop = rng.random(b) < 0.5
    at, long = rng.integers(10, 38, b), rng.integers(8, 17, b)
    kind[:, 1] = np.where(drop, 2, 0)
    begin[:, 1], end[:, 1] = np.where(drop, at, 0), np.where(drop, np.minimum(at + long, 48), 0)
    known[:, 1] = np.where(drop, at, 99)
    size[:, 1] = np.where(drop, rng.uniform(0.55, 0.8, b), 0)

    # slot 2: a link fails, without warning. A day with no other trouble always gets one.
    fail = (rng.random(b) < 0.7) | (kind[:, :2].sum(1) == 0)
    at, long = rng.integers(8, 40, b), rng.integers(10, 21, b)
    pool = np.arange(g.L) if unseen else np.flatnonzero(~g.UNSEEN)
    kind[:, 2] = np.where(fail, 3, 0)
    begin[:, 2], end[:, 2] = np.where(fail, at, 0), np.where(fail, np.minimum(at + long, 48), 0)
    known[:, 2] = np.where(fail, at, 99)
    link[:, 2] = np.where(fail, rng.choice(pool, b), -1)
    return kind, begin, end, known, size, link


def _drift(rng, b, sigma):
    """Forecast error of wind and sun: a slow random walk around 1. RTE's open data has no such forecast, so this is invented."""
    e = np.zeros((b, g.STEPS))
    for t in range(1, g.STEPS):
        e[:, t] = 0.93 * e[:, t - 1] + rng.normal(0, sigma, b)
    return np.clip(1 + e, 0.5, 1.5)


def make(days: Days, index, rng, unseen=False, calm=False, regional=True) -> Batch:
    index = np.asarray(index)
    b = len(index)
    x = {k: v[index].copy() for k, v in days.exo.items()}
    kind, begin, end, known, size, link = _draw_events(days.dates[index], rng, unseen)
    if calm:
        kind[:], known[:], size[:], link[:] = 0, 99, 0, -1

    # What each event multiplies, slot by slot: demand, nuclear, wind, link limits. (B, 3, 48)
    on = np.where(kind[..., None] == 2, _plateau(begin, end, 2), _plateau(begin, end, 4))
    is_ = [(kind == k)[..., None] for k in range(5)]
    s = size[..., None]
    f_demand = 1 + on * s * (is_[1] | is_[4])
    f_nuclear = 1 - on * 0.6 * s * is_[4]  # rivers too warm to cool every reactor
    f_wind = 1 - on * s * is_[2]
    f_limit = 1 - on * 0.15 * is_[4]  # hot lines sag and carry less

    demand0 = x["demand"] * days.forecast[index][..., None]  # RTE's own day-ahead forecast error
    wind0 = x["wind"] * _drift(rng, b, 0.045)[..., None]
    solar0 = x["solar"] * _drift(rng, b, 0.03)[..., None]
    steady = x["river"] + x["bio"]

    # Training needs the forecast by zone only, which is much smaller than by region.
    group = np.eye(g.N) if regional else np.stack([g.ZONE == 0, g.ZONE == 1], 1).astype(float)
    steady_, nuclear_, wind_, solar_, demand_ = (a @ group for a in (steady, x["nuclear"], wind0, solar0, demand0))
    pad = np.minimum(np.arange(g.STEPS)[:, None] + 1 + np.arange(AHEAD), g.STEPS - 1)  # (48, 16)
    net = np.empty((b, g.STEPS, AHEAD, group.shape[1]))
    ahead_derate = np.empty((b, g.STEPS, AHEAD))
    for t in range(g.STEPS):
        seen = (known <= t)[..., None]
        fd, fn, fw, fl = (np.where(seen, f, 1).prod(1)[:, pad[t], None] for f in (f_demand, f_nuclear, f_wind, f_limit))
        p = pad[t]
        net[:, t] = steady_[:, p] + nuclear_[:, p] * fn + wind_[:, p] * fw + solar_[:, p] - demand_[:, p] * fd
        ahead_derate[:, t] = fl[..., 0]

    x["demand"] *= f_demand.prod(1)[..., None]
    x["nuclear"] *= f_nuclear.prod(1)[..., None]
    x["wind"] *= f_wind.prod(1)[..., None]
    failed = np.zeros((b, g.STEPS, g.L), bool)
    t = np.arange(g.STEPS)
    for e in range(MAX_EVENTS):
        hit = (kind[:, e] == 3)[:, None] & (t >= begin[:, e, None]) & (t < end[:, e, None])
        rows, steps = np.nonzero(hit)
        failed[rows, steps, link[rows, e]] = True

    need = (x["demand"] - x["nuclear"] - x["wind"] - x["solar"] - steady)[:, 0].sum(1)
    share = np.clip(need / (g.GAS.sum() + g.IMPORTS.sum()), 0, 1)
    start = np.zeros((b, g.K))
    start[:, :4] = share[:, None]
    zones = np.stack([-net[..., g.ZONE == 0].sum(-1), -net[..., g.ZONE == 1].sum(-1)], -1) if regional else -net
    return Batch(
        day=index, **x, derate=f_limit.prod(1), failed=failed, water=days.lakes[index], ahead=zones, ahead_net=net,
        ahead_derate=ahead_derate, start=start, kind=kind, begin=begin, end=end, known=known, size=size, link=link,
    )  # fmt: skip


def rounded(batch: Batch) -> Batch:
    """The same batch in whole MW, which is how scenarios are stored for the browser. Used so that both sides start from equal numbers."""
    mw = lambda a: np.round(a * 1000) / 1000  # noqa: E731
    out = batch.pick(slice(None))
    for k in ["demand", "nuclear", "wind", "solar", "river", "bio", "ahead", "ahead_net", "water"]:
        setattr(out, k, mw(getattr(out, k)))
    out.ahead = np.round(out.ahead * 200) / 200
    for k in ["derate", "ahead_derate", "start"]:
        setattr(out, k, np.round(getattr(out, k), 4))
    return out
