"""Splits, events, and above all: nobody may see the future."""

import numpy as np
from helpers import perfect, truth

from blackout import agent as A
from blackout import baselines, optimiser, scenario, sim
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
    """Change everything from half hour 20 on, and what forecasts say from 20 on: orders up to 20 must not move.

    The order given at t = 20 acts on half hour 20, which nobody has measured yet. So even that one must not move.
    """
    b = make(40)
    late = b.pick(slice(None))
    for k in ["demand", "nuclear", "wind", "solar", "river", "bio", "ahead", "ahead_net", "derate", "ahead_derate"]:
        a = getattr(b, k).copy()
        a[:, 21 if k.startswith("ahead") else 20 :] *= 1.3
        setattr(late, k, a)
    late.failed = b.failed.copy()
    late.failed[:, 21:] = True
    agent = A.Agent.load(ROOT / "models" / "agent.json")
    few = slice(0, 4)  # the planner is slow
    cases = [(p, b, late) for p in [baselines.do_nothing, baselines.all_up, baselines.rule, agent, A.Guarded(agent)]]
    cases += [(p, b.pick(few), late.pick(few)) for p in [optimiser.optimiser, optimiser.by_zone]]
    for policy, now, other in cases:
        s1, s2 = sim.start(now), sim.start(other)
        for t in range(21):
            a1, a2 = policy(s1, now), policy(s2, other)
            for x, y in zip(a1, a2):
                np.testing.assert_allclose(-1 if x is None else x, -1 if y is None else y)
            if t < 20:
                s1, s2 = sim.step(s1, now, *a1)[0], sim.step(s2, other, *a2)[0]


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


def test_forecast_slot_zero_is_the_next_half_hour():
    """`ahead[:, t, h]` speaks of half hour t + 1 + h. Every reader of the forecast relies on this."""
    b = make(200, calm=True)
    need, guess = truth(b), -b.ahead_net
    t = np.arange(8, 32)
    miss = [np.abs(guess[:, t, 0].sum(-1) - need[:, t + shift].sum(-1)).mean() for shift in (0, 1, 2)]
    assert miss[1] < miss[0] and miss[1] < miss[2]


def test_planner_knows_which_half_hour_it_is_planning():
    """With a perfect forecast, slot h of the outlook must be the need and the link limits of half hour t + h."""
    b = perfect(make(30))
    need = truth(b)
    for by_zone in (False, True):
        for i in range(len(b)):
            for t in (0, 1, 13, 30, 46):
                net, derate = optimiser.outlook(b, i, t, by_zone)
                sure = np.arange(1, min(scenario.AHEAD, g.STEPS - t))
                np.testing.assert_allclose(-net[sure].sum(1), need[i, t + sure].sum(1), atol=1e-9)
                np.testing.assert_allclose(derate[sure], b.derate[i, t + sure])
                # now: halfway between the last measurement and the next half hour
                around = need[i, [max(t - 1, 0), min(t + 1, g.STEPS - 1)]].sum(1)
                assert around.min() - 1e-9 <= -net[0].sum() <= around.max() + 1e-9


def test_rule_covers_the_need_that_comes_next():
    """With a perfect forecast and levers fast enough, the rule asks for at least the need of the next half hour."""
    b = perfect(make(30, calm=True))
    state = sim.start(b)
    cap = g.LEVER_CAP.sum(1)
    for t in range(g.STEPS - 1):
        target = baselines.rule(state, b)[0]
        room = (target[:, :4] < 1).any(1)
        assert ((target @ cap)[room] >= truth(b)[room, t + 1].sum(1) - 1e-6).all()
        state, _ = sim.step(state, b, *baselines.rule(state, b))
