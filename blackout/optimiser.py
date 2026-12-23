"""Baseline 3: a planner. Every half hour it solves a linear programme over the next 8 hours and applies the first step.

It sees the same forecast as the agent and the player, by region. It knows the exact network equations, which the agent has to
discover. It does not search over switching links, because that would make the problem combinatorial; it can order planned cuts.
"""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from . import grid as g
from . import sim

H = 16
SAFE = 0.95  # plan to keep links under 95%
MARGIN = 3.0  # GW kept in hand because forecasts are wrong; chosen on the validation year
N, L = g.N, g.L
# columns of one half hour: 5 levers, giving, filling (GW, whole fleet), dark, reserve, export, spilled, angle (12 each), overload (23)
W = 7 + 5 * N + L
DARK, RES, EXP, SPILL, ANGLE = (slice(7 + i * N, 7 + (i + 1) * N) for i in range(5))
OVER = slice(7 + 5 * N, W)
STORE_SHARE = g.STORAGE / g.STORAGE.sum()
MWH = 1000 * g.STEP_H


def _prices():
    c = np.zeros(W)
    co2 = lambda k: g.CO2[k] * g.CO2_PRICE  # noqa: E731
    c[0:2] = (g.COST["gas"] + co2("gas")) * g.LEVER_CAP[:2].sum(1)
    c[2:4] = (g.COST["imports"] + co2("imports")) * g.LEVER_CAP[2:4].sum(1)
    c[4] = g.COST["hydro"] * g.HYDRO.sum()
    c[DARK], c[RES], c[EXP] = g.COST["dark"], g.COST["reserve"] + co2("reserve"), g.COST["export"]
    c[OVER] = 3 * g.COST["dark"]  # an overload risks a cascade, which is worse than a cut
    return c * MWH


def _bounds():
    low, high = np.zeros((H, W)), np.ones((H, W))
    high[:, 5], high[:, 6] = g.STORAGE.sum(), g.STORAGE.sum()
    high[:, RES], high[:, EXP], high[:, SPILL], high[:, OVER] = g.RESERVE, g.EXPORTS, np.inf, np.inf
    low[:, ANGLE], high[:, ANGLE] = -np.inf, np.inf
    return low, high


def plan(state, batch, i):
    """Solve for day i of the batch. Returns the lever targets and the regions that should be cut."""
    t = state.t
    live = ~(state.open[i] | (np.maximum(state.lock[i] - 1, 0) > 0) | batch.failed[i, t])
    net, limit = batch.ahead_net[i, t], sim.LIMIT * batch.ahead_derate[i, t][:, None] * SAFE  # (H, 12), (H, 23)
    weight = batch.demand[i, max(t - 1, 0)]
    net = net - MARGIN * weight / weight.sum()
    low, high = _bounds()
    high[:, DARK] = np.maximum(-net, 0) + 5

    incidence = np.zeros((L, N))
    incidence[np.arange(L), g.FROM], incidence[np.arange(L), g.TO] = 1, -1
    lines = (live * g.SUSCEPTANCE)[:, None] * incidence
    node = np.zeros((N, W))
    node[:, :5] = g.LEVER_CAP[:5].T
    node[:, 5], node[:, 6] = STORE_SHARE, -STORE_SHARE
    node[:, DARK], node[:, RES], node[:, EXP], node[:, SPILL] = np.eye(N), np.eye(N), -np.eye(N), -np.eye(N)
    node[:, ANGLE] = -incidence.T @ lines
    flow = np.zeros((2 * L, W))
    flow[:L, ANGLE], flow[L:, ANGLE] = lines, -lines
    flow[:L, OVER] = flow[L:, OVER] = -np.eye(L)

    eye, below = sp.eye_array(H), sp.diags_array([np.ones(H - 1)], offsets=[-1], shape=(H, H))
    # ramps, for the five levers and for storage (giving minus filling)
    pick = np.zeros((6, W))
    pick[np.arange(5), np.arange(5)] = 1
    pick[5, 5], pick[5, 6] = 1 / g.STORAGE.sum(), -1 / g.STORAGE.sum()
    ramp = sp.kron(eye, sp.csr_array(pick)) - sp.kron(below, sp.csr_array(pick))
    now = np.zeros((H, 6))
    now[0] = state.lever[i]
    # energy left in the reservoirs and in the storage, after each half hour
    sums = np.tril(np.ones((H, H)))
    water = np.zeros((1, W))
    water[0, 4] = g.HYDRO.sum() * g.STEP_H
    store = np.zeros((1, W))
    store[0, 5], store[0, 6] = g.STEP_H, -g.STEP_H * g.STORE_EFF

    left = g.STEPS - t
    steps = np.arange(H) < left  # half hours after midnight cost nothing
    price = np.where(steps[:, None], _prices(), 0.0)
    # Energy still stored at the end of the plan is worth something: what it would replace later, or what must be paid back at midnight.
    later = left > H
    worth_store = (150.0 if later else g.COST["stored"]) * 1000
    worth_water = (110.0 if later else 0.0) * 1000
    price[steps, 5] += worth_store * g.STEP_H
    price[steps, 6] -= worth_store * g.STEP_H * g.STORE_EFF
    price[steps, 4] += worth_water * g.HYDRO.sum() * g.STEP_H

    a_ub = sp.vstack([
        sp.kron(eye, sp.csr_array(flow)), ramp, -ramp,
        *(sp.kron(sp.csr_array(a), sp.csr_array(b)) for a, b in [(sums[-1:], water), (sums, store), (-sums, store)]),
    ], format="csr")  # fmt: skip
    b_ub = np.concatenate([
        np.concatenate([limit, limit], 1).ravel(), (now + g.RAMP).ravel(), (g.RAMP - now).ravel(), [state.water[i]],
        np.full(H, state.stored[i]), np.full(H, g.STORE_GWH - state.stored[i]),
    ])  # fmt: skip
    out = linprog(
        price.ravel(), A_ub=a_ub, b_ub=b_ub, A_eq=sp.kron(eye, sp.csr_array(node), format="csr"), b_eq=-net.ravel(),
        bounds=np.stack([low.ravel(), high.ravel()], 1), method="highs",
    )  # fmt: skip
    if out.x is None:
        return state.lever[i], np.zeros(N)
    x = out.x.reshape(H, W)[0]
    return np.append(x[:5], (x[5] - x[6]) / g.STORAGE.sum()), x[DARK]


def optimiser(state, batch):
    b = len(batch)
    target, cut = np.empty((b, g.K)), np.full(b, -1)
    for i in range(b):
        target[i], dark = plan(state, batch, i)
        want = dark > 0.5 * g.CUT_SHARE * batch.demand[i, state.t]
        change = np.flatnonzero(want != state.cut[i])
        if len(change):
            cut[i] = change[np.argmax(dark[change])]
    return target, None, cut
