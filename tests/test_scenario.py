"""Splits, events, and above all: nobody may see the future."""

import numpy as np

from blackout import agent as A
from blackout import baselines, scenario, sim
from blackout import grid as g
from blackout.data import ROOT
from blackout.pack import BYTES, pack


def test_splits_do_not_overlap():
    train, val, test = (set(scenario.Days(x).dates.tolist()) for x in ["train", "val", "test"])
    assert train and val and test
    assert max(train) < min(val) <= max(val) < min(test)


def make(n=200, seed=1, split="train", **kw):
    days, rng = scenario.Days(split), np.random.default_rng(seed)
    return scenario.make(days, rng.integers(0, len(days), n), rng, **kw)


def test_held_out_links_never_fail_in_training():
    b = make(2000, regional=False)
    links = b.link[b.link >= 0]
    assert not g.UNSEEN[links].any()
    assert set(links) == set(np.flatnonzero(~g.UNSEEN))
    unseen = make(2000, unseen=True, regional=False)
    assert g.UNSEEN[unseen.link[unseen.link >= 0]].any()


def test_forecast_keeps_events_secret_until_known():
    """The forecast before an event is known equals the forecast of the same day without the event."""
    days = scenario.Days("train")
    index = np.arange(120)
    with_, without = (scenario.make(days, index, np.random.default_rng(4), calm=c) for c in (False, True))
    first = with_.known.min(1)
    for i in range(len(index)):
        t = min(first[i], g.STEPS)
        np.testing.assert_allclose(with_.ahead[i, :t], without.ahead[i, :t])
    assert not np.allclose(with_.ahead, without.ahead)


def test_policies_cannot_react_to_the_future():
    """Change everything after half hour 20: observations and orders up to 20 must not move."""
    b = make(40)
    late = b.pick(slice(None))
    for k in ["demand", "nuclear", "wind", "solar", "river", "bio"]:
        a = getattr(b, k).copy()
        a[:, 20:] *= 1.3
        setattr(late, k, a)
    late.failed = b.failed.copy()
    late.failed[:, 21:] = True
    agent = A.Agent.load(ROOT / "models" / "agent.json")
    for policy in [baselines.rule, agent, A.Guarded(agent)]:
        s1, s2 = sim.start(b), sim.start(late)
        for t in range(21):
            a1, a2 = policy(s1, b), policy(s2, late)
            np.testing.assert_allclose(a1[0], a2[0])
            if t < 20:
                s1, s2 = sim.step(s1, b, *a1)[0], sim.step(s2, late, *a2)[0]


def test_observation_size_and_range():
    b = make(50)
    state = sim.start(b)
    for _ in range(g.STEPS):
        obs = A.observe(state, b)
        assert obs.shape == (50, A.OBS) and np.isfinite(obs).all() and np.abs(obs).max() < 20
        state, _ = sim.step(state, b, *baselines.rule(state, b))


def test_agent_never_switches_a_dead_link():
    b = make(200, unseen=True)
    agent = A.Agent.load(ROOT / "models" / "agent.json")
    _, states, _, actions = sim.play(b, agent, keep_infos=True)
    for s, (_, toggle, _) in zip(states, actions):
        used = np.flatnonzero(toggle >= 0)
        assert A.mask_links(s, b)[used, toggle[used]].all()


def test_events_only_change_what_they_should():
    days = scenario.Days("train")
    index = np.arange(200)
    a, b = (scenario.make(days, index, np.random.default_rng(9), calm=c) for c in (False, True))
    has = lambda k: (a.kind == k).any(1)  # noqa: E731
    np.testing.assert_allclose(a.demand[~has(1) & ~has(4)], b.demand[~has(1) & ~has(4)])
    np.testing.assert_allclose(a.wind[~has(2)], b.wind[~has(2)])
    np.testing.assert_allclose(a.nuclear[~has(4)], b.nuclear[~has(4)])
    assert (a.wind <= b.wind + 1e-9).all() and (a.demand >= b.demand - 1e-9).all()


def test_packed_days_have_the_expected_size():
    _, raw = pack(scenario.rounded(make(3)))
    assert all(len(r) == BYTES for r in raw)
