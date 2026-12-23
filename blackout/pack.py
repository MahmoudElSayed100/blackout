"""Store scenarios for the browser: 16-bit integers for the curves, a little JSON for the rest."""

import numpy as np

from . import grid as g
from .scenario import KINDS, Batch

AHEAD_UNIT = 0.005  # GW; zone forecasts can exceed 32.767 GW, so they are stored in steps of 5 MW


def pack(batch: Batch):
    """Returns one metadata dict and one bytes object per day. The batch must come from `scenario.rounded`."""
    meta, raw = [], []
    for i in range(len(batch)):
        mw = [np.round(getattr(batch, k)[i] * 1000) for k in ["demand", "nuclear", "wind", "solar", "river", "bio"]]
        parts = [*mw, np.round(batch.derate[i] * 1e4), np.round(batch.ahead_derate[i].min(1) * 1e4), np.round(batch.ahead[i] / AHEAD_UNIT)]
        flat = np.concatenate([p.ravel() for p in parts])
        assert np.abs(flat).max() < 32768
        raw.append(flat.astype("<i2").tobytes())
        events = [
            dict(kind=KINDS[batch.kind[i, e]], begin=int(batch.begin[i, e]), end=int(batch.end[i, e]), known=int(batch.known[i, e]),
                 size=round(float(batch.size[i, e]), 3), link=int(batch.link[i, e]))
            for e in range(batch.kind.shape[1]) if batch.kind[i, e]
        ]  # fmt: skip
        meta.append(dict(water=float(batch.water[i]), start=batch.start[i].tolist(), events=events))
    return meta, raw


BYTES = 2 * (6 * g.STEPS * g.N + 2 * g.STEPS + g.STEPS * 16 * 2)
