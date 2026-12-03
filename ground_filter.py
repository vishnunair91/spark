"""Self-calibrating ground model that removes physically impossible radar returns.

Sits between the scheduler queue and clustering. Learns local ground height per
grid cell from the point stream itself (no terrain truth), then discards returns
below the learned ground (multipath ghosts) or implausibly high above it.
Decisions are per point and fail open: cells without enough evidence never filter.
"""

import logging
import math
from collections import deque

import numpy as np

LOG = logging.getLogger("ground_filter")


class GroundFilter:
    def __init__(self, cell_m=4.0, window_s=10.0, percentile=5.0, margin_m=1.0,
                 max_height_m=12.0, min_samples=15, max_slope_deg=40.0,
                 per_cell_cap=256, refresh_interval_s=0.5, learn_cap_per_batch=64,
                 learn_interval_s=0.1):
        self.cell_m = cell_m
        self.window_s = window_s
        self.percentile = percentile
        self.margin_m = margin_m
        self.max_height_m = max_height_m
        self.min_samples = min_samples
        # Real ground cannot drop faster than the steepest wall between cells.
        self.slope_drop_m = math.tan(math.radians(max_slope_deg)) * cell_m
        self.per_cell_cap = per_cell_cap
        # Performance guards: the robust ground estimate changes slowly, so
        # recomputing percentiles for every touched cell on every 20 Hz batch
        # is waste - refresh per cell at most every refresh_interval_s, and
        # learn at most learn_cap_per_batch samples per cell per batch.
        self.refresh_interval_s = refresh_interval_s
        self.learn_interval_s = learn_interval_s
        self.learn_cap = learn_cap_per_batch
        self._history = {}  # (i, j) -> deque[(t, z)] of recent observations
        self._ground = {}   # (i, j) -> latest robust ground estimate (m)
        self._refreshed = {}  # (i, j) -> time of last estimate refresh
        self._learned = {}    # (i, j) -> time of last history extend
        self._bounds_cache = {}  # (i, j) -> acceptance band, refreshed with the cell
        self.kept = 0
        self.dropped_below = 0
        self.dropped_above = 0
        self._next_report = 1

    def reset(self):
        """Forget the learned ground model (e.g. on scenario switch)."""
        self._history.clear()
        self._ground.clear()
        self._refreshed.clear()
        self._learned.clear()
        self._bounds_cache.clear()

    def apply(self, rows):
        """Filter [t, x, y, z, v, ...] rows; returns the surviving rows as lists.

        Trailing extra columns (e.g. signal_strength_rel) pass through."""
        if not len(rows):
            return rows
        data = np.asarray(rows, dtype=float)
        now = float(data[:, 0].max())
        cell_ij = np.floor(data[:, 1:3] / self.cell_m).astype(np.int64)
        # Group row indices by cell with one sort instead of per-cell scans.
        keys = (cell_ij[:, 0] << 21) + cell_ij[:, 1]
        order = np.argsort(keys, kind="stable")
        boundaries = np.flatnonzero(np.diff(keys[order])) + 1
        keep = np.ones(len(data), dtype=bool)
        for members in np.split(order, boundaries):
            cell = (int(cell_ij[members[0], 0]), int(cell_ij[members[0], 1]))

            # 1. Learn: bulk-extend this cell's history, throttled per cell -
            # 10 sample bursts per second easily sustain the 10 s window.
            if now - self._learned.get(cell, -math.inf) >= self.learn_interval_s:
                history = self._history.get(cell)
                if history is None:
                    history = self._history[cell] = deque(maxlen=self.per_cell_cap)
                sample = members[:self.learn_cap]
                history.extend(zip(data[sample, 0].tolist(), data[sample, 3].tolist()))
                self._learned[cell] = now

            # 2. Refresh the robust ground estimate and the cached acceptance
            # band, throttled per cell. Neighbor-driven band changes lag by at
            # most refresh_interval_s, which the estimate itself also does.
            if now - self._refreshed.get(cell, -math.inf) >= self.refresh_interval_s:
                recent = [z for t, z in self._history.get(cell, ()) if now - t <= self.window_s]
                if len(recent) >= self.min_samples:
                    # Order statistic instead of np.percentile: equally robust
                    # and ~10x cheaper on these small per-cell lists.
                    recent.sort()
                    self._ground[cell] = recent[int(self.percentile / 100 * (len(recent) - 1))]
                else:
                    self._ground.pop(cell, None)
                self._refreshed[cell] = now
                self._bounds_cache[cell] = self._bounds(cell)

            # 3. Clamp points against the effective ground of their cell.
            bounds = self._bounds_cache.get(cell)
            if bounds is None:
                continue  # Fail open: not enough evidence to filter here.
            low, high = bounds
            z = data[members, 3]
            below = z < low
            above = z > high
            keep[members] = ~(below | above)
            self.dropped_below += int(below.sum())
            self.dropped_above += int(above.sum())
        self.kept += int(keep.sum())

        dropped = self.dropped_below + self.dropped_above
        if dropped >= self._next_report:
            LOG.info("Ground filter: dropped %d below-ground and %d overhead returns "
                     "(%d kept)", self.dropped_below, self.dropped_above, self.kept)
            self._next_report = dropped * 2
        if keep.all():
            return rows  # nothing dropped: skip the costly array->list rebuild
        return data[keep].tolist()

    def _bounds(self, cell):
        """Acceptance band [low, high] for a cell, or None to fail open.

        The own estimate is floored by neighbours minus the maximum slope drop, so
        an estimate poisoned by dense below-ground ghosts is pulled back up by
        the surrounding real ground."""
        own = self._ground.get(cell)
        i, j = cell
        neighbors = [self._ground[(i + di, j + dj)]
                     for di in (-1, 0, 1) for dj in (-1, 0, 1)
                     if (di or dj) and (i + di, j + dj) in self._ground]
        anchor = max(neighbors) - self.slope_drop_m if neighbors else None
        if own is not None:
            ground = own if anchor is None else max(own, anchor)
            return ground - self.margin_m, ground + self.max_height_m
        if anchor is not None:
            # Ground here is unknown but bounded by neighbours; only the
            # below-ground check is safe to apply.
            return anchor - self.margin_m, math.inf
        return None
