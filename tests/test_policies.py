import json

import numpy as np
from helpers import perfect

from blackout import agent as A
from blackout import baselines, scenario, sim
from blackout import optimiser as planner_
from blackout.data import ROOT
from blackout.optimiser import optimiser


def batch(n, seed=2):
    days, rng = scenario.Days("val"), np.random.default_rng(seed)
    return scenario.make(days, rng.integers(0, len(days), n), rng)


def test_each_baseline_is_a_real_step_up():
    b = batch(8)
    nothing, rule, planner = (sim.play(b, p)["bill"].mean() for p in [baselines.do_nothing, baselines.rule, optimiser])
    assert planner < rule < nothing


def test_planner_wastes_nothing_when_the_forecast_is_perfect(monkeypatch):
    """No trouble, no forecast error, no margin: homes stay lit and the expensive reserve is hardly needed.

    A planner that is half an hour out of step burns 9 to 15 GWh of reserve on each of these days, because it supplies the
    next half hour instead of the present one. In step it needs 3 to 5, for bends between two measurements.
    """
    monkeypatch.setattr(planner_, "MARGIN", 0.0)
    days = scenario.Days("val")
    b = perfect(scenario.make(days, np.arange(0, len(days), 7), np.random.default_rng(3), calm=True))
    before = planner_.FAILED["count"]
    r = sim.play(b, optimiser)
    assert planner_.FAILED["count"] == before
    assert r["dark"].max() < 0.01
    assert r["reserve"].max() < 6


def test_safety_check_reduces_imagined_danger():
    b = batch(64)
    agent = A.Agent.load(ROOT / "models" / "agent.json")
    guard, state = A.Guarded(agent), sim.start(b)
    for t in range(40):
        view = A.believed(b, t)
        chosen = guard(state, b)
        assert (A.danger(state, view, chosen) <= A.danger(state, view, agent(state, b)) + 1e-6).all()
        state, _ = sim.step(state, b, *chosen)


def test_published_numbers_match_the_published_days():
    """results.json, the day index and the committed agent must describe the same run."""
    from blackout.evaluate import scenarios

    path = ROOT / "results.json"
    report = json.loads(path.read_text())
    index = json.loads((ROOT / "web" / "public" / "days" / "index.json").read_text())
    days, b = scenarios()
    assert [e["id"] for e in index] == days.dates.tolist()
    agent = A.Agent.load(ROOT / "models" / "agent.json")
    assert (ROOT / "models" / "agent.json").read_text() == (ROOT / "web" / "public" / "agent.json").read_text()
    for name, policy in [("nothing", baselines.do_nothing), ("rule", baselines.rule), ("agent", agent), ("checked", A.Guarded(agent))]:
        r = sim.play(b, policy)
        np.testing.assert_allclose(r["bill"].mean(), report["methods"][name]["bill"], rtol=1e-3)
        np.testing.assert_allclose(r["bill"], [e["results"][name]["bill"] for e in index], rtol=1e-3)
    np.testing.assert_allclose(np.mean([e["results"]["optimiser"]["bill"] for e in index]), report["methods"]["optimiser"]["bill"], rtol=1e-3)
