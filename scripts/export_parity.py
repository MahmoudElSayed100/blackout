"""Save what the Python simulator and policies do on a few days, for web/test/parity.test.ts to repeat in TypeScript."""

import json

import numpy as np

from blackout import agent as A
from blackout import baselines, scenario, sim
from blackout import grid as g
from blackout.data import ROOT
from blackout.pack import pack


def wild(seed):
    """Random levers and many switches: reaches islands, cascades and blackouts that no sensible policy visits."""
    rng = np.random.default_rng(seed)
    aim = rng.uniform(0, 1, (g.STEPS // 8, g.K))

    def policy(state, batch):
        n = len(batch)
        toggle = np.where(rng.random(n) < 0.5, rng.integers(0, g.L, n), -1)
        cut = np.where(rng.random(n) < 0.2, rng.integers(0, g.N, n), -1)
        target = np.tile(aim[state.t // 8], (n, 1))
        target[:, 5] = target[:, 5] * 2 - 1
        return target, toggle, cut

    return policy


def main():
    days, rng = scenario.Days("val"), np.random.default_rng(5)
    batch = scenario.rounded(scenario.make(days, rng.integers(0, len(days), 6), rng, unseen=True))
    weights = ROOT / "models" / "agent.json"
    learned = A.Agent.load(weights)
    out = []
    for name, policy in [("wild", wild(1)), ("nothing", baselines.do_nothing), ("rule", baselines.rule), ("agent", learned), ("checked", A.Guarded(learned))]:
        _, states, infos, actions = sim.play(batch, policy, keep_infos=True)
        for i in range(len(batch)):
            steps = []
            for t in range(g.STEPS):
                target, toggle, cut = actions[t]
                s, f = states[t + 1], infos[t]
                steps.append(dict(
                    target=np.asarray(target)[i].tolist(), toggle=-1 if toggle is None else int(toggle[i]), cut=-1 if cut is None else int(cut[i]),
                    lever=s.lever[i].tolist(), water=float(s.water[i]), stored=float(s.stored[i]), hot=s.hot[i].tolist(), lock=s.lock[i].tolist(),
                    flow=f.flow[i].round(9).tolist(), dark=f.dark[i].round(9).tolist(), spilled=f.spilled[i].round(9).tolist(), rounds=int(f.rounds[i]), bill=float(f.bill[i]), co2=float(f.co2[i]),
                ))  # fmt: skip
            out.append(dict(policy=name, day=i, steps=steps))
    path = ROOT / "web" / "test" / "fixtures"
    path.mkdir(parents=True, exist_ok=True)
    meta, raw = pack(batch)
    (path / "parity.json").write_text(json.dumps(dict(days=meta, runs=out), separators=(",", ":")))
    (path / "parity.bin").write_bytes(b"".join(raw))
    trips = sum(s["rounds"] for r in out for s in r["steps"])
    print(f"{len(out)} runs, {trips} rounds of trips")


if __name__ == "__main__":
    main()
