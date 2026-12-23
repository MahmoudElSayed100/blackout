"""The physics must hold whatever anyone does, so most tests drive the grid with random orders."""

import numpy as np
import pytest

from blackout import baselines, scenario, sim
from blackout import grid as g
from blackout.data import ptdf


@pytest.fixture(scope="module")
def batch():
    days, rng = scenario.Days("train"), np.random.default_rng(0)
    return scenario.make(days, rng.integers(0, len(days), 64), rng, unseen=True)


def chaos(seed=3):
    rng = np.random.default_rng(seed)

    def policy(state, batch):
        n = len(batch)
        toggle = np.where(rng.random(n) < 0.6, rng.integers(0, g.L, n), -1)
        cut = np.where(rng.random(n) < 0.3, rng.integers(0, g.N, n), -1)
        return rng.uniform(-1, 1.5, (n, g.K)), toggle, cut

    return policy


@pytest.fixture(scope="module", params=["chaos", "rule", "nothing"])
def run(request, batch):
    policy = dict(chaos=chaos(), rule=baselines.rule, nothing=baselines.do_nothing)[request.param]
    return sim.play(batch, policy, keep_infos=True)


def test_power_is_conserved_everywhere(run):
    """Every region, every half hour: production - spill + storage + reserve - export = use + what leaves on the links."""
    _, states, infos, _ = run
    for after, i in zip(states[1:], infos):
        asked = after.lever[:, :5] @ g.LEVER_CAP[:5]  # from the lever positions, not from the reported production
        made = i.fixed + asked - i.spilled + i.storage + i.reserve - i.export
        leaving = np.zeros_like(made)
        for link in range(g.L):
            leaving[:, g.FROM[link]] += i.flow[:, link]
            leaving[:, g.TO[link]] -= i.flow[:, link]
        assert np.abs(made - (i.demand - i.dark) - leaving).max() < 1e-6


def test_nothing_is_negative_and_nobody_loses_more_than_they_use(run):
    _, states, infos, _ = run
    for i in infos:
        for x in [i.gas, i.imports, i.hydro, i.reserve, i.export, i.dark, i.spilled]:
            assert x.min() > -1e-9
        assert (i.dark <= i.demand + 1e-9).all()
        assert (i.reserve <= g.RESERVE + 1e-9).all() and (i.export <= g.EXPORTS + 1e-9).all()
        assert (np.abs(i.flow[~i.live]) == 0).all()
    for s in states:
        assert s.water.min() >= 0
        assert s.stored.min() >= 0 and s.stored.max() <= g.STORE_GWH


def test_water_and_storage_add_up(run, batch):
    _, states, infos, _ = run
    used = sum(i.hydro.sum(1) for i in infos) * g.STEP_H
    np.testing.assert_allclose(states[0].water - used, states[-1].water, atol=1e-6)
    level = states[0].stored.copy()
    for i in infos:
        flow = i.storage.sum(1)
        level += g.STEP_H * np.where(flow > 0, -flow, -flow * g.STORE_EFF)
    np.testing.assert_allclose(level, states[-1].stored, atol=1e-6)


def test_levers_respect_their_speed(run):
    _, states, _, _ = run
    for a, b in zip(states, states[1:]):
        moved = np.abs(b.lever - a.lever)[:, :4]
        assert (moved <= g.RAMP[:4] + 1e-9).all()


def test_overloaded_links_trip(run):
    _, states, infos, _ = run
    for s, i in zip(states, infos):
        capped = i.rounds == g.MAX_ROUNDS
        assert (np.abs(i.load[~capped]) <= g.TRIP_NOW + 1e-9).all()
        still_hot = (np.abs(i.load) > 1) & (s.hot >= g.TRIP_AFTER)
        assert not still_hot[~capped].any()


def test_flow_matches_the_textbook_formula():
    rng = np.random.default_rng(0)
    net = rng.normal(0, 2, (20, g.N))
    net -= net.mean(1, keepdims=True)
    np.testing.assert_allclose(sim.power_flow(np.ones((20, g.L), bool), net), net @ ptdf().T, atol=1e-9)


def test_two_roads_share_by_susceptance():
    """Hand-made case: only a triangle IDF-HDF-NOR is live, 1 GW from HDF to IDF."""
    live = np.zeros((1, g.L), bool)
    names = [(g.CODES[a], g.CODES[b]) for a, b in zip(g.FROM, g.TO)]
    d, n, h = names.index(("IDF", "HDF")), names.index(("IDF", "NOR")), names.index(("HDF", "NOR"))
    live[0, [d, n, h]] = True
    net = np.zeros((1, g.N))
    net[0, g.CODES.index("HDF")], net[0, g.CODES.index("IDF")] = 1, -1
    flow = sim.power_flow(live, net)[0]
    b = g.SUSCEPTANCE
    around = 1 / (1 / b[h] + 1 / b[n])
    assert flow[d] == pytest.approx(-b[d] / (b[d] + around))
    assert flow[h] == pytest.approx(around / (b[d] + around))


def test_a_cut_off_region_lives_on_its_own(batch):
    one = batch.pick(slice(0, 1))
    state = sim.start(one)
    bre = g.CODES.index("BRE")
    state.open[0, (g.FROM == bre) | (g.TO == bre)] = True
    _, info = sim.step(state, one, one.start)
    assert np.abs(info.flow[0, (g.FROM == bre) | (g.TO == bre)]).max() == 0
    own = info.fixed[0, bre] + info.gas[0, bre] + info.imports[0, bre] + info.reserve[0, bre] - info.export[0, bre]
    assert own - info.spilled[0, bre] == pytest.approx(info.demand[0, bre] - info.dark[0, bre], abs=1e-6)


def test_planned_cut_darkens_fifteen_percent(batch):
    state = sim.start(batch)
    region = np.full(len(batch), 2)
    _, info = sim.step(state, batch, batch.start, cut=region)
    np.testing.assert_allclose(info.planned[:, 2], batch.demand[:, 0, 2] * g.CUT_SHARE)


def test_same_input_same_day(batch):
    a, b = sim.play(batch, baselines.rule), sim.play(batch, baselines.rule)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
