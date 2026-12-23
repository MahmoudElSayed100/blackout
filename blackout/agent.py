"""The learned agent: what it sees, how it decides, and the safety check around it.

It gets no more information than the player: measurements of the last half hour, the state of levers and links, announced
events, and the forecast. The network is a small multilayer perceptron, run here with numpy and in the browser with plain TypeScript.
"""

import json
from pathlib import Path

import numpy as np

from . import baselines, sim
from . import grid as g
from .scenario import Batch

LOOK = np.array([0, 1, 2, 3, 5, 7, 9, 11, 13, 15])  # half hours of the forecast given to the network
OBS = 3 + g.K + 3 + 2 * len(LOOK) + 1 + g.N + 4 * g.L + g.N + 4


def observe(state, batch: Batch):
    b, t = len(batch), state.t
    p = max(t - 1, 0)  # latest measurement
    left = g.STEPS - t
    day = 2 * np.pi * t / g.STEPS
    clock = np.tile([np.sin(day), np.cos(day), t / g.STEPS], (b, 1))
    even = np.minimum(state.water / (g.HYDRO.sum() * g.STEP_H * left), 2)
    energy = np.stack([state.water / 50, even, state.stored / g.STORE_GWH], 1)
    ahead = batch.ahead[:, t][:, LOOK].reshape(b, -1) / 10  # north, south, north, south, ...
    net = batch.nuclear[:, p] + batch.wind[:, p] + batch.solar[:, p] + batch.river[:, p] + batch.bio[:, p] - batch.demand[:, p]
    out = (state.lock > 1) | batch.failed[:, t]
    seen = batch.known <= t
    active = np.stack([(seen & (batch.kind == k) & (batch.end > t)).any(1) for k in range(1, 5)], 1)
    return np.concatenate([
        clock, state.lever, energy, ahead, batch.ahead_derate[:, t].min(1)[:, None], net / 5, state.load, out, state.open, state.hot.clip(0, 3) / 2,
        state.cut, active,
    ], 1).astype(np.float32)  # fmt: skip


def split(out):
    """Network output -> lever moves (B, 6), scores for links (B, 24) and for planned cuts (B, 13); the last entry is "nothing"."""
    return out[:, : g.K], out[:, g.K : g.K + g.L + 1], out[:, g.K + g.L + 1 :]


def mask_links(state, batch):
    """Links that would answer a switch right now, plus "nothing"."""
    b = len(batch)
    return np.concatenate([(state.lock <= 1) & ~batch.failed[:, state.t], np.ones((b, 1), bool)], 1)


def to_action(state, move, link, cut):
    """Indices from the network to the arguments of sim.step. A move of 1 is the fastest the lever can go up."""
    target = state.lever + g.RAMP * np.clip(move, -1, 1)
    return target, np.where(link == g.L, -1, link), np.where(cut == g.N, -1, cut)


class Agent:
    def __init__(self, weights, name="agent"):
        self.w, self.name = [(np.asarray(w, np.float64), np.asarray(b, np.float64)) for w, b in weights], name

    @classmethod
    def load(cls, path):
        path = Path(path)
        d = json.loads(path.read_text())
        return cls([(np.array(w), np.array(b)) for w, b in d["layers"]], path.stem)

    def forward(self, obs):
        x = obs.astype(np.float64)
        for w, b in self.w[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.w[-1]
        return x @ w + b

    def __call__(self, state, batch):
        move, link, cut = split(self.forward(observe(state, batch)))
        link = np.where(mask_links(state, batch), link, -np.inf)
        return to_action(state, move, link.argmax(1), cut.argmax(1))


def believed(batch, t):
    """The batch as someone at half hour t can know it: the latest measurements, held for one more half hour."""
    p = max(t - 1, 0)
    now = batch.pick(slice(None))
    for k in ["demand", "nuclear", "wind", "solar", "river", "bio", "derate"]:
        a = getattr(batch, k)
        a = a.copy()
        a[:, t] = a[:, p]
        setattr(now, k, a)
    return now


def danger(state, batch, action):
    """Imagine the next half hour with this action and count the links that would trip."""
    _, info = sim.step(state, batch, *action)
    return info.tripped.sum(1)


class Guarded:
    """Safety check. Before an action is applied, imagine it for one half hour. If a link would trip, compare it with
    leaving the switches alone and with the hand-written rule, and take the one with the fewest trips.

    Stricter versions, which also stepped in for overloads or a shortage, did worse on the validation year: they handed
    the grid to the rule too often."""

    def __init__(self, agent):
        self.agent, self.name = agent, agent.name + "+check"
        self.stepped_in = 0

    def __call__(self, state, batch):
        first = self.agent(state, batch)
        view = believed(batch, state.t)
        none = np.full(len(batch), -1)
        options = [first, (first[0], none, none), (baselines.rule(state, batch)[0], none, none)]
        risk = np.stack([danger(state, view, o) for o in options])
        best = np.where(risk[0] == 0, 0, risk.argmin(0))
        self.stepped_in += (best > 0).sum()
        row = np.arange(len(batch))
        return tuple(np.stack([o[i] for o in options])[best, row] for i in range(3))
