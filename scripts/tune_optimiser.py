"""Choose the planner's safety margin on the validation year. Prints the average bill for a few margins.

An earlier, unpublished scoring used a planner that was half an hour out of step (see docs/MODEL.md). `--first` repeats that one.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from blackout import evaluate, optimiser, sim


def score(job):
    margin, first = job
    _, batch = evaluate.scenarios("val")
    optimiser.MARGIN = margin
    if first:
        optimiser.outlook = lambda batch, i, t, by_zone: (batch.ahead_net[i, t], batch.ahead_derate[i, t])
    r = sim.play(batch, optimiser.optimiser)
    return margin, r["bill"].mean() / 1e6, r["dark"].mean(), optimiser.FAILED["count"]


if __name__ == "__main__":
    margins = [float(x) for x in sys.argv[1:] if x != "--first"] or [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    with ProcessPoolExecutor() as pool:
        for margin, bill, dark, failed in pool.map(score, [(m, "--first" in sys.argv) for m in margins]):
            print(f"margin {margin} GW: bill {bill:.1f} M, dark {dark:.3f} GWh, no plan found {failed} times", flush=True)
