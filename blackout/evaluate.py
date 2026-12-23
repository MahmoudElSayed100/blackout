"""Score every method on the test days (2022 onwards) and write what the website shows.

    python -m blackout.evaluate            # uses all cores, a few minutes, nearly all of it for the optimiser

One scenario per hard day, drawn once with a fixed seed. The same 287 days are published on the site, so every number here
can be replayed in the browser. Which seed becomes the public agent is decided on the validation year, before this runs.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import agent as A
from . import baselines, scenario, sim
from . import grid as g
from .data import ROOT
from .pack import pack

SEED = 2022
PUBLIC = ["nothing", "rule", "optimiser", "agent", "checked"]  # the methods whose result is stored with each day
FIELDS = ["dark", "worst", "cost", "co2", "bill", "trips", "demand", "planned"]


def scenarios(split="test"):
    days = scenario.Days(split)
    batch = scenario.make(days, np.arange(len(days)), np.random.default_rng(SEED), unseen=True)
    return days, scenario.rounded(batch)


def _optimise(args):
    from . import optimiser

    split, part, parts, name = args
    _, batch = scenarios(split)
    index = np.arange(len(batch))[part::parts]
    before = optimiser.FAILED["count"]
    out = sim.play(batch.pick(index), getattr(optimiser, name))
    return index, {k: out[k] for k in FIELDS}, optimiser.FAILED["count"] - before


def run_optimiser(n, split="test", workers=4, name="optimiser"):
    """Returns the results per day and the number of half hours without a plan."""
    out = {k: np.zeros(n) for k in FIELDS}
    parts, failed = workers * 4, 0
    with ProcessPoolExecutor(workers) as pool:
        for index, part, bad in pool.map(_optimise, [(split, i, parts, name) for i in range(parts)]):
            for k in FIELDS:
                out[k][index] = part[k]
            failed += bad
    return out, failed


def interval(values, weeks, rng, draws=2000):
    """95% interval of the mean. Neighbouring days are alike, so whole weeks are resampled, not single days."""
    names, group = np.unique(weeks, return_inverse=True)
    total, size = np.bincount(group, values), np.bincount(group)
    pick = rng.integers(0, len(names), (draws, len(names)))
    return np.quantile(total[pick].sum(1) / size[pick].sum(1), [0.025, 0.975])


def summary(r, weeks, rng):
    low, high = interval(r["bill"], weeks, rng)
    dlow, dhigh = interval(r["dark"], weeks, rng)
    tail = np.sort(r["dark"])[-max(len(r["dark"]) // 20, 1) :]
    return dict(
        bill=r["bill"].mean(), bill_low=low, bill_high=high, median_bill=np.median(r["bill"]), dark=r["dark"].mean(), dark_low=dlow, dark_high=dhigh,
        clean_days=(r["dark"] < 1e-3).mean(), worst_5_percent=tail.mean(), worst_day=r["dark"].max(), cost=r["cost"].mean(), co2=r["co2"].mean(),
        supplied=1 - r["dark"].sum() / r["demand"].sum(), trips=r["trips"].mean(),
    )  # fmt: skip


def compact(path):
    """Four decimals are enough for the weights, and halve what a visitor downloads. Done before scoring, so the score is of these weights."""
    d = json.loads(path.read_text())
    d["layers"] = [[np.round(w, 4).tolist(), np.round(b, 4).tolist()] for w, b in d["layers"]]
    path.write_text(json.dumps(d, separators=(",", ":")))


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tidy(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(f"{x:.5g}")
    return x.item() if isinstance(x, np.generic) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/main")
    ap.add_argument("--pack-only", action="store_true", help="write the day files without scoring anything")
    args = ap.parse_args()
    days, batch = scenarios()
    public = ROOT / "web" / "public"
    (public / "days").mkdir(parents=True, exist_ok=True)
    meta, raw = pack(batch)
    need = (batch.demand - batch.nuclear - batch.wind - batch.solar - batch.river - batch.bio).sum(2).max(1)
    index = [dict(id=str(d), peak=round(float(p), 1), **m) for d, p, m in zip(days.dates, need, meta)]
    for d, b in zip(days.dates, raw):
        (public / "days" / f"{d}.bin").write_bytes(b)
    if args.pack_only:
        (public / "days" / "index.json").write_text(json.dumps(index, separators=(",", ":")))
        return

    rng = np.random.default_rng(1)
    weeks = np.array([np.datetime64(d, "W").astype(int) for d in days.dates])
    planner, failed_plans = run_optimiser(len(batch))
    zone_planner, failed_zone = run_optimiser(len(batch), name="by_zone")
    results = dict(
        nothing=sim.play(batch, baselines.do_nothing), all_up=sim.play(batch, baselines.all_up), rule=sim.play(batch, baselines.rule),
        optimiser=planner, optimiser_zone=zone_planner,
    )  # fmt: skip
    seeds = []
    for path in sorted((ROOT / args.runs).glob("seed*/agent.json")):
        log = [json.loads(x) for x in (path.parent / "log.jsonl").read_text().splitlines()]
        compact(path)
        guard = A.Guarded(A.Agent.load(path))
        seeds.append(dict(
            seed=int(path.parent.name[4:]), val_bill=min(x["val_bill"] for x in log), agent=sim.play(batch, guard.agent), checked=sim.play(batch, guard),
            stepped_in=guard.stepped_in / len(batch),
        ))  # fmt: skip
    best = min(seeds, key=lambda s: s["val_bill"])
    results |= dict(agent=best["agent"], checked=best["checked"])

    failed = batch.link.max(1)
    has = failed >= 0
    new = has & g.UNSEEN[np.maximum(failed, 0)]
    kinds = {k: (batch.kind == i).any(1) for i, k in enumerate(scenario.KINDS) if i}
    versus = {}
    for other in ["all_up", "rule", "optimiser", "optimiser_zone"]:
        ours, theirs = results["checked"], results[other]
        gap = ours["bill"] - theirs["bill"]
        low, high = interval(gap, weeks, rng)
        versus[other] = dict(
            gap=gap.mean(), low=low, high=high, wins=(gap < 0).mean(),
            less_dark=(ours["dark"] < theirs["dark"] - 1e-3).mean(), more_dark=(ours["dark"] > theirs["dark"] + 1e-3).mean(),
        )  # fmt: skip
    part = lambda mask: dict(days=int(mask.sum()), **{m: dict(bill=r["bill"][mask].mean(), dark=r["dark"][mask].mean()) for m, r in results.items()})  # noqa: E731
    worst = np.argsort(-results["checked"]["dark"])[:5]
    year = np.array([d[:4] for d in days.dates])
    dark = results["checked"]["dark"]
    _, _, _, actions = sim.play(batch, A.Agent.load(ROOT / args.runs / f"seed{best['seed']}" / "agent.json"), keep_infos=True)
    usual = np.setdiff1d(np.arange(len(batch)), worst)
    report = dict(
        test=dict(days=len(batch), first=str(days.dates[0]), last=str(days.dates[-1])),
        methods={m: summary(r, weeks, rng) for m, r in results.items()},
        seeds=[s | {k: summary(s[k], weeks, rng) for k in ["agent", "checked"]} for s in seeds],
        published_seed=best["seed"], versus=versus, five_worst_share=dark[worst].sum() / dark.sum(),
        without_five_worst={m: r["bill"][usual].mean() for m, r in results.items()}, no_plan_found=dict(optimiser=failed_plans, optimiser_zone=failed_zone),
        orders_per_day=dict(links=sum((a[1] >= 0).sum() for a in actions) / len(batch), cuts=sum((a[2] >= 0).sum() for a in actions) / len(batch)),
        parts=dict(link_seen=part(has & ~new), link_new=part(new), no_link=part(~has), **{k: part(v) for k, v in kinds.items() if k != "link"}),
        years={y: part(year == y) for y in np.unique(year)},
        worst=[dict(id=str(days.dates[i]), **{m: results[m]["dark"][i] for m in results}) for i in worst],
    )  # fmt: skip
    for i, entry in enumerate(index):
        entry["results"] = {m: tidy({k: r[k][i] for k in ["dark", "worst", "cost", "co2", "bill"]}) for m, r in results.items() if m in PUBLIC}
    (public / "days" / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    text = json.dumps(tidy(report), indent=1)
    (ROOT / "results.json").write_text(text + "\n")
    (public / "results.json").write_text(text)
    weights = (ROOT / args.runs / f"seed{best['seed']}" / "agent.json").read_text()
    (ROOT / "models" / "agent.json").write_text(weights)
    (public / "agent.json").write_text(weights)
    for m, r in report["methods"].items():
        span = f"[{r['bill_low'] / 1e6:.1f}, {r['bill_high'] / 1e6:.1f}]"
        print(f"{m:14} bill {r['bill'] / 1e6:6.1f} M {span}  dark {r['dark']:.3f} GWh  clean days {r['clean_days']:.0%}  worst 5% {r['worst_5_percent']:.1f}")
    print("against", json.dumps(tidy(versus)))


if __name__ == "__main__":
    main()
