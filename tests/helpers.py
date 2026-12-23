import numpy as np

from blackout import grid as g
from blackout import scenario


def truth(b):
    """What must come from controllable sources, by region: the number every forecast is trying to guess."""
    return b.demand - b.nuclear - b.wind - b.solar - b.river - b.bio


def perfect(b):
    """The same days with a forecast that is never wrong."""
    b = b.pick(slice(None))
    later = np.minimum(np.arange(g.STEPS)[:, None] + 1 + np.arange(scenario.AHEAD), g.STEPS - 1)
    b.ahead_net = -truth(b)[:, later]
    b.ahead = np.stack([-b.ahead_net[..., g.ZONE == z].sum(-1) for z in (0, 1)], -1)
    b.ahead_derate = b.derate[:, later]
    return b
