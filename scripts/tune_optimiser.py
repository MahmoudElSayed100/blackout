"""Choose the optimiser's safety margin on the validation year. Prints the average bill for a few margins."""

import sys

from blackout import evaluate, optimiser, sim

margins = [float(x) for x in sys.argv[1:]] or [1.0, 2.0, 3.0, 4.0, 5.0]
_, batch = evaluate.scenarios("val")
for margin in margins:
    optimiser.MARGIN = margin
    r = sim.play(batch, optimiser.optimiser)
    print(f"margin {margin} GW: bill {r['bill'].mean() / 1e6:.1f} M, dark {r['dark'].mean():.3f} GWh", flush=True)
