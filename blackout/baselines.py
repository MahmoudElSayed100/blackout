"""Simple ways to run the grid without learning: touch nothing, everything to the maximum, or a hand-written rule."""

import numpy as np

from . import grid as g

GAS_N, GAS_S, IMP_N, IMP_S = g.LEVER_CAP[:4].sum(1)


def do_nothing(state, batch):
    """Leave every lever where it stood at midnight."""
    return batch.start, None, None


def all_up(state, batch):
    """Every lever to the maximum, all day: what many players try first."""
    return np.ones((len(batch), g.K)), None, None


def rule(state, batch):
    """What a careful operator might write on one page.

    1. Look three half hours ahead, because gas and imports are slow, and keep a margin of 1 GW.
    2. Keep water and storage for the hours when the next 8 hours need the most.
    3. Fill the storage when the need is low.
    4. Share the rest between gas and imports, north and south, by what each side needs.
    """
    t = state.t
    ahead = batch.ahead[:, t]  # (B, 16, 2)
    total = ahead.sum(2)
    soon = total[:, :3].max(1) + 1.0
    high, low = total.max(1), total.min(1)
    level = (total[:, 0] - low) / np.maximum(high - low, 1.0)  # 0 at the lowest need in sight, 1 at the highest
    left = max(g.STEPS - t, 1)
    even = state.water / (g.HYDRO.sum() * g.STEP_H * left)  # lever that would spread the water evenly
    hydro = np.clip(even * (0.3 + 1.6 * level), 0, 1)
    storage = np.where(level > 0.75, 0.8, np.where((level < 0.25) & (state.stored < 0.95 * g.STORE_GWH), -0.5, 0.0))
    storage = np.where((left <= 8) & (state.stored < g.STORE_GWH * g.STORE_START), np.minimum(storage, 0), storage)
    rest = np.maximum(soon - hydro * g.HYDRO.sum() - storage * g.STORAGE.sum(), 0)
    north = np.clip(ahead[:, :3, 0].mean(1) / np.maximum(ahead[:, :3].mean(1).sum(1), 1.0), 0.3, 0.8)
    want_n, want_s = rest * north, rest * (1 - north)
    lever_n, lever_s = want_n / (GAS_N + IMP_N), want_s / (GAS_S + IMP_S)
    # what one side cannot deliver, the other side does
    spill_n, spill_s = np.maximum(lever_n - 1, 0) * (GAS_N + IMP_N), np.maximum(lever_s - 1, 0) * (GAS_S + IMP_S)
    lever_n, lever_s = lever_n + spill_s / (GAS_N + IMP_N), lever_s + spill_n / (GAS_S + IMP_S)
    target = np.stack([lever_n, lever_s, lever_n, lever_s, hydro, storage], 1)
    return np.clip(target, g.LEVER_LOW, 1), None, None
