"""Write the constants of blackout/grid.py for the browser, so the two simulators cannot drift apart."""

import json

from blackout import grid as g
from blackout import sim
from blackout.agent import LOOK, OBS
from blackout.data import ROOT

out = dict(
    regions=[dict(code=c, insee=i, name=n, lon=x, lat=y, zone=z) for c, i, n, x, y, z in g.REGIONS],
    links=[[int(a), int(b)] for a, b in zip(g.FROM, g.TO)], unseen=g.UNSEEN.tolist(), susceptance=g.SUSCEPTANCE.tolist(), limit=sim.LIMIT.tolist(),
    gas=g.GAS.tolist(), hydro=g.HYDRO.tolist(), storage=g.STORAGE.tolist(), imports=g.IMPORTS.tolist(), exports=g.EXPORTS.tolist(), reserve=g.RESERVE.tolist(),
    leverCap=g.LEVER_CAP.tolist(), leverLow=g.LEVER_LOW.tolist(), ramp=g.RAMP.tolist(), stepH=g.STEP_H, steps=g.STEPS, storeGwh=g.STORE_GWH,
    storeStart=g.STORE_START, storeEff=g.STORE_EFF, cutShare=g.CUT_SHARE, tripNow=g.TRIP_NOW, tripAfter=g.TRIP_AFTER, lockSteps=g.LOCK_STEPS,
    maxRounds=g.MAX_ROUNDS, cost=g.COST, co2=g.CO2, co2Price=g.CO2_PRICE, switchCost=g.SWITCH_COST, homesPerGw=g.HOMES_PER_GW,
    look=LOOK.tolist(), obs=OBS, ahead=16,
)  # fmt: skip
path = ROOT / "web" / "src" / "grid.json"
path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
print("wrote", path)
