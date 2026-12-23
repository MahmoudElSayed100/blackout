"""The physics: levers with limited speed, balance in every island, DC power flow, links that overheat and trip.

Works on a whole batch at once. `web/src/sim.ts` is the same code for one day in the browser, and `tests/` holds the two together.
Nothing here is random: a day, a state and an action always give the same next state.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import grid as g

LIMIT = np.array(list(json.loads((Path(__file__).parent / "limits.json").read_text()).values()))
EPS = 1e-9
_A = np.zeros((g.L, g.N))
_A[np.arange(g.L), g.FROM], _A[np.arange(g.L), g.TO] = 1, -1
_LAPLACE = np.einsum("l,li,lj->lij", g.SUSCEPTANCE, _A, _A).reshape(g.L, -1)
_EYE = np.eye(g.N)


@dataclass
class State:
    t: int
    lever: np.ndarray  # (B, 6)
    water: np.ndarray  # (B,) GWh left
    stored: np.ndarray  # (B,) GWh
    open: np.ndarray  # (B, L) switched off by hand
    lock: np.ndarray  # (B, L) half hours until a tripped link can return
    hot: np.ndarray  # (B, L) half hours in a row above 100%
    cut: np.ndarray  # (B, 12) planned cut in force
    load: np.ndarray  # (B, L) signed loading after the last step


@dataclass
class Info:
    """What happened in one half hour. GW unless said otherwise."""

    demand: np.ndarray  # (B, 12)
    dark: np.ndarray  # (B, 12) not supplied, planned cuts included
    planned: np.ndarray  # (B, 12) the planned part
    gas: np.ndarray  # (B, 12)
    imports: np.ndarray
    hydro: np.ndarray
    storage: np.ndarray  # positive when it feeds the grid
    reserve: np.ndarray
    export: np.ndarray
    spilled: np.ndarray  # production turned down because nobody could use it
    fixed: np.ndarray  # nuclear, wind, sun, river and bio before turning down
    flow: np.ndarray  # (B, L)
    load: np.ndarray  # (B, L) flow over limit, signed
    live: np.ndarray  # (B, L)
    tripped: np.ndarray  # (B, L) tripped in this half hour
    rounds: np.ndarray  # (B,) length of the cascade
    cost: np.ndarray  # (B,) EUR, without lost supply
    co2: np.ndarray  # (B,) tonnes
    bill: np.ndarray  # (B,) EUR, everything: this is what all methods minimise


def start(batch) -> State:
    b = len(batch)
    zeros = lambda n, kind=float: np.zeros((b, n), kind)  # noqa: E731
    return State(
        0, batch.start.copy(), batch.water.copy(), np.full(b, g.STORE_GWH * g.STORE_START), zeros(g.L, bool), zeros(g.L, int), zeros(g.L, int),
        zeros(g.N, bool), zeros(g.L),
    )  # fmt: skip


def islands(live):
    """(B, L) -> (B, 12, 12): row i marks the regions of the island whose lowest member is i, empty rows otherwise."""
    reach = (np.einsum("bl,lk->bk", live.astype(float), np.abs(_LAPLACE)).reshape(-1, g.N, g.N) > 0) | (_EYE > 0)
    reach = reach.astype(np.float32)
    for _ in range(4):
        reach = np.minimum(reach @ reach, 1)
    first = reach.argmax(2)
    return (first[:, None, :] == np.arange(g.N)[None, :, None]).astype(float)


def power_flow(live, net):
    """DC power flow. `net` must sum to zero in every island; the first region of each island is its reference."""
    isle = islands(live)
    b = np.einsum("bl,lk->bk", live.astype(float), _LAPLACE).reshape(-1, g.N, g.N)
    reference = isle[:, np.arange(g.N), np.arange(g.N)]  # 1 where a region is the lowest of its island
    angle = np.linalg.solve(b + _EYE * reference[:, :, None], net[..., None])[..., 0]
    return live * g.SUSCEPTANCE * (angle[:, g.FROM] - angle[:, g.TO])


def _balance(isle, demand, fixed, green, controlled, storage):
    """Make production equal consumption in every island. Returns the final share of everything."""
    per = lambda x: np.einsum("bgi,bi->bg", isle, x)  # noqa: E731  sum per island
    back = lambda x: np.einsum("bgi,bg->bi", isle, x)  # noqa: E731  island value to its regions
    ratio = lambda a, b: np.where(b > EPS, a / np.maximum(b, EPS), 0.0)  # noqa: E731

    filling = np.maximum(-storage, 0)
    giving = np.maximum(storage, 0)
    gap = per(demand + filling - fixed - green - controlled - giving)
    # Short of power: stop filling the storage, then the emergency reserve, then homes go dark.
    short = np.maximum(gap, 0)
    stop = np.minimum(short, per(filling))
    filling = filling * (1 - back(ratio(stop, per(filling))))
    short = short - stop
    room = per(np.broadcast_to(g.RESERVE, demand.shape))
    use = np.minimum(short, room)
    reserve = g.RESERVE * back(ratio(use, room))
    dark = demand * back(ratio(short - use, per(demand)))
    # Too much power: export, turn down wind and sun, then everything else.
    extra = np.maximum(-gap, 0)
    room = per(np.broadcast_to(g.EXPORTS, demand.shape))
    sold = np.minimum(extra, room)
    export = g.EXPORTS * back(ratio(sold, room))
    extra = extra - sold
    turn = np.minimum(extra, per(green))
    keep_green = 1 - back(ratio(turn, per(green)))
    extra = extra - turn
    keep = 1 - back(ratio(extra, per(fixed + controlled + giving)))
    return dict(filling=filling, giving=giving * keep, reserve=reserve, dark=dark, export=export, keep=keep, keep_green=keep_green)


def step(state: State, batch, target, toggle=None, cut=None):
    """One half hour. target: (B, 6) lever positions asked for; toggle, cut: (B,) link or region to switch, -1 for none."""
    b, t = len(batch), state.t
    row = np.arange(b)
    none = np.full(b, -1)
    toggle = none if toggle is None else toggle
    cut = none if cut is None else cut

    # Switches. A tripped or failed link does not answer.
    failed = batch.failed[:, t]
    lock = np.maximum(state.lock - 1, 0)
    opened = state.open.copy()
    acts = (toggle >= 0) & (lock[row, toggle] == 0) & ~failed[row, toggle]
    opened[row[acts], toggle[acts]] ^= True
    cuts = state.cut.copy()
    c = cut >= 0
    cuts[row[c], cut[c]] ^= True

    # Levers move at a limited speed, and hydro and storage cannot use energy they do not have.
    target = np.clip(target, g.LEVER_LOW, 1)
    lever = state.lever + np.clip(target - state.lever, -g.RAMP, g.RAMP)
    lever[:, 4] = np.minimum(lever[:, 4], state.water / (g.HYDRO.sum() * g.STEP_H))
    store_cap = g.STORAGE.sum() * g.STEP_H
    lever[:, 5] = np.clip(lever[:, 5], -(g.STORE_GWH - state.stored) / (store_cap * g.STORE_EFF), state.stored / store_cap)

    gas = lever[:, :2] @ g.LEVER_CAP[0:2]
    imports = lever[:, 2:4] @ g.LEVER_CAP[2:4]
    hydro = lever[:, 4:5] * g.HYDRO
    storage = lever[:, 5:6] * g.STORAGE
    demand = batch.demand[:, t]
    planned = demand * cuts * g.CUT_SHARE
    asked = demand - planned
    fixed = batch.nuclear[:, t] + batch.river[:, t] + batch.bio[:, t]
    green = batch.wind[:, t] + batch.solar[:, t]
    limit = LIMIT * batch.derate[:, t, None]

    # Balance, flow, trip, and again until nothing trips.
    live = ~(opened | (lock > 0) | failed)
    tripped = np.zeros((b, g.L), bool)
    rounds = np.zeros(b, int)
    parts, flow = None, np.zeros((b, g.L))
    todo = row
    for turn in range(g.MAX_ROUNDS + 1):
        s = todo
        part = _balance(islands(live[s]), asked[s], fixed[s], green[s], gas[s] + imports[s] + hydro[s], storage[s])
        made = (fixed[s] + gas[s] + imports[s] + hydro[s]) * part["keep"] + green[s] * part["keep_green"] + part["giving"] + part["reserve"]
        part["net"] = made - (asked[s] - part["dark"]) - part["filling"] - part["export"]
        if parts is None:
            parts = part
        else:
            for k, v in part.items():
                parts[k][s] = v
        flow[s] = power_flow(live[s], part["net"])
        load = np.abs(flow[s]) / limit[s]
        trip = live[s] & ((load > g.TRIP_NOW) | ((load > 1) & (state.hot[s] >= g.TRIP_AFTER)))
        again = trip.any(1)
        if turn == g.MAX_ROUNDS or not again.any():
            break
        todo = s[again]
        live[todo] &= ~trip[again]
        tripped[todo] |= trip[again]
        rounds[todo] += 1

    signed = flow / limit
    over = np.abs(signed) > 1
    keep = parts["keep"]
    gas, imports, hydro = gas * keep, imports * keep, hydro * keep
    out = parts["giving"] - parts["filling"]
    dark = parts["dark"] + planned
    stored = state.stored + g.STEP_H * (g.STORE_EFF * parts["filling"].sum(1) - parts["giving"].sum(1))
    stored = np.clip(stored, 0, g.STORE_GWH)

    total = lambda x: x.sum(1) * g.STEP_H * 1000  # noqa: E731  MWh
    c = g.COST
    cost = (
        total(gas) * c["gas"] + total(imports) * c["imports"] + total(hydro) * c["hydro"] + total(parts["reserve"]) * c["reserve"]
        + total(parts["export"]) * c["export"] + acts * g.SWITCH_COST
    )  # fmt: skip
    if t == g.STEPS - 1:  # storage must be paid back if it ends lower than it began
        cost = cost + (g.STORE_GWH * g.STORE_START - stored) * 1000 * c["stored"]
    co2 = total(gas) * g.CO2["gas"] + total(imports) * g.CO2["imports"] + total(parts["reserve"]) * g.CO2["reserve"]
    bill = cost + co2 * g.CO2_PRICE + total(dark) * c["dark"]

    spilled = (1 - keep) * (fixed + lever[:, :5] @ g.LEVER_CAP[:5]) + (1 - parts["keep_green"]) * green
    after = State(
        t + 1, lever, np.maximum(state.water - hydro.sum(1) * g.STEP_H, 0), stored, opened,
        np.where(tripped, g.LOCK_STEPS + 1, lock), np.where(over, state.hot + 1, 0), cuts, signed,
    )  # fmt: skip
    info = Info(
        demand, dark, planned, gas, imports, hydro, out, parts["reserve"], parts["export"],
        spilled,
        fixed + green, flow, signed, live, tripped, rounds, cost, co2, bill,
    )  # fmt: skip
    return after, info


def clone(state: State) -> State:
    return replace(state, **{k: v.copy() for k, v in vars(state).items() if k != "t"})


def play(batch, policy, keep_infos=False):
    """Run whole days. policy(state, batch) -> (target, toggle, cut). Returns totals per day."""
    state = start(batch)
    infos, states, actions = [], [state], []
    for _ in range(g.STEPS):
        action = policy(state, batch)
        state, info = step(state, batch, *action)
        infos.append(info)
        if keep_infos:
            states.append(state)
            actions.append(action)
    add = lambda f: np.sum([f(i) for i in infos], 0)  # noqa: E731
    out = dict(
        dark=add(lambda i: i.dark.sum(1)) * g.STEP_H,  # GWh
        planned=add(lambda i: i.planned.sum(1)) * g.STEP_H,
        worst=np.max([i.dark.sum(1) for i in infos], 0),  # GW
        demand=add(lambda i: i.demand.sum(1)) * g.STEP_H,
        cost=add(lambda i: i.cost), co2=add(lambda i: i.co2), bill=add(lambda i: i.bill),
        trips=add(lambda i: i.tripped.sum(1)), reserve=add(lambda i: i.reserve.sum(1)) * g.STEP_H,
    )  # fmt: skip
    return (out, states, infos, actions) if keep_infos else out
