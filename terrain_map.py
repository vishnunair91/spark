"""Persistent static-structure map built from the radar point stream.

Complements the tracker's division of labor: the tracker owns compact movable
objects; this map owns extended static structure - walls, slopes and bench
edges - accumulated per grid cell over the whole drive.

  input  : filtered point rows [[t, x, y, z, v, ...], ...] via observe()
           (trailing extra columns such as snr pass through untouched)
  output : every publish_interval_s of stream time, a snapshot:
           {"cell_m": float, "cells": [[x_center, y_center, ground_z, category], ...]}
           category: 1 DRIVABLE, 2 SLOPE, 3 WALL, 4 EDGE (bench drop-off),
                     5 OBSTACLE (compact wall island - e.g. a parked machine)

residual() additionally subtracts the learned static surface from a point
batch: returns only the rows the map cannot explain (above the local surface
or in unmapped cells), so downstream clustering sees objects instead of
terrain. Flat cells (drivable/edge) filter against their *ground*, so a
person standing still on the road is never absorbed into the map; steep
cells (slope/wall) filter against their *top*, suppressing bench faces and
berms entirely. Fail-open: before the first snapshot, and in cells with too
few observations, every point passes through.

Cells with too few observations are omitted (unknown). Below-ground multipath
ghosts are expected to be removed upstream by the ground filter; above-ground
phantom walls are a known residual risk inherited by this map.
"""

import logging
import math

import numpy as np

LOG = logging.getLogger("terrain_map")

UNKNOWN, DRIVABLE, SLOPE, WALL, EDGE, OBSTACLE, PIT = 0, 1, 2, 3, 4, 5, 6


class _HeightWindow:
    """Rolling window of a cell's most recent observed heights.

    Numpy-backed so the snapshot's order statistics need no per-cell list
    conversion: that conversion dominated the whole pipeline once snapshots
    were published several times a second (measured with py-spy)."""

    __slots__ = ("values", "size", "head")

    def __init__(self, capacity):
        self.values = np.empty(capacity)
        self.size = 0
        self.head = 0

    def __len__(self):
        return self.size

    def extend(self, samples):
        capacity = len(self.values)
        count = len(samples)
        if count >= capacity:
            self.values[:] = samples[count - capacity:]
            self.size, self.head = capacity, 0
            return
        end = self.head + count
        if end <= capacity:
            self.values[self.head:end] = samples
        else:
            split = capacity - self.head
            self.values[self.head:] = samples[:split]
            self.values[:end - capacity] = samples[split:]
        self.head = end % capacity
        self.size = min(capacity, self.size + count)

    def ground_and_top(self):
        """5th / 95th order statistics of the window (same definition as
        sorting and indexing, without the full sort)."""
        low = int(0.05 * (self.size - 1))
        high = int(0.95 * (self.size - 1))
        ordered = np.partition(self.values[:self.size], (low, high))
        return float(ordered[low]), float(ordered[high])


class TerrainMap:
    def __init__(self, cell_m=4.0, min_samples=20, publish_interval_s=1.0,
                 wall_height_m=2.0, slope_deg=15.0, wall_slope_deg=40.0,
                 edge_drop_m=3.0, per_cell_cap=600, residual_margin_m=0.5,
                 flat_span_m=1.0, obstacle_max_cells=8, residual_doppler_mps=0.6,
                 obstacle_rise_m=1.5, learn_cap_per_batch=64, learn_interval_s=0.1,
                 pit_min_depth_m=1.0, pit_min_neighbors=3, obstacle_snr_ratio=1.8,
                 obstacle_min_samples=150):
        self.cell_m = cell_m
        self.min_samples = min_samples
        self.publish_interval_s = publish_interval_s
        self.wall_height = wall_height_m
        self.tan_slope = math.tan(math.radians(slope_deg))
        self.tan_wall = math.tan(math.radians(wall_slope_deg))
        self.edge_drop = edge_drop_m
        self.per_cell_cap = per_cell_cap
        self.residual_margin = residual_margin_m
        self.flat_span = flat_span_m
        self.obstacle_max_cells = obstacle_max_cells
        self.residual_doppler = residual_doppler_mps
        self.obstacle_rise = obstacle_rise_m
        self.learn_cap = learn_cap_per_batch
        self.learn_interval_s = learn_interval_s
        # Pothole/pit detection: a compact basin whose floor lies clearly below
        # the surrounding ground (a negative obstacle too shallow for EDGE).
        self.pit_min_depth = pit_min_depth_m
        self.pit_min_neighbors = pit_min_neighbors
        self.obstacle_snr_ratio = obstacle_snr_ratio
        # Evidence a WALL cell needs before it may be promoted to OBSTACLE.
        # Thinly sampled distant ground throws up 1-2 cell "walls" (berm and
        # bench-face fragments, angular noise); real machines collect hundreds
        # of returns per cell within a second. Until then the cell stays WALL,
        # so it is still shown and avoided as a hazard.
        self.obstacle_min_samples = obstacle_min_samples
        self._cells = {}  # (i, j) -> _HeightWindow of observed z values
        self._stats = {}  # (i, j) -> (ground, top) of cells with enough samples
        self._dirty = set()  # cells that gained samples since the last snapshot
        self._stats_min_samples = min_samples
        self._snr = {}  # (i, j) -> [sum, count] of signal strength (when present)
        self._rcs = {}  # (i, j) -> [sum, count] of radar cross-section (when present)
        self._guard_floor = {}  # (i, j) -> z below which the Doppler guard is void
        self._surface = {}  # (i, j) -> z threshold above which a point is "unexplained"
        self._learned = {}  # (i, j) -> time of last bucket extend
        self._first_seen = {}  # (i, j) -> time the cell was first observed
        self._last_publish = None
        self.residual_kept = 0
        self.residual_dropped = 0
        self._next_report = 10000

    def reset(self):
        """Forget the learned map (e.g. on scenario switch)."""
        self._cells.clear()
        self._stats.clear()
        self._dirty.clear()
        self._snr.clear()
        self._rcs.clear()
        self._surface.clear()
        self._guard_floor.clear()
        self._learned.clear()
        self._first_seen.clear()
        self._last_publish = None

    def observe(self, rows):
        """Accumulate a point batch; returns a map snapshot when due, else None."""
        if not len(rows):
            return None
        data = np.asarray(rows, dtype=float)
        cell_ij = np.floor(data[:, 1:3] / self.cell_m).astype(np.int64)
        # Group row indices by cell with one sort instead of per-cell scans;
        # learning is capped per cell per batch (heights change slowly, the
        # extra samples add cost, not information).
        keys = (cell_ij[:, 0] << 21) + cell_ij[:, 1]
        order = np.argsort(keys, kind="stable")
        boundaries = np.flatnonzero(np.diff(keys[order])) + 1
        now = float(data[:, 0].max())
        for members in np.split(order, boundaries):
            cell = (int(cell_ij[members[0], 0]), int(cell_ij[members[0], 1]))
            self._first_seen.setdefault(cell, now)  # before the learn throttle
            # Throttled learning: height statistics change slowly, so a capped
            # burst every learn_interval_s per cell carries all the information.
            if now - self._learned.get(cell, -math.inf) < self.learn_interval_s:
                continue
            bucket = self._cells.get(cell)
            if bucket is None:
                bucket = self._cells[cell] = _HeightWindow(self.per_cell_cap)
            sample = members[:self.learn_cap]
            bucket.extend(data[sample, 3])
            self._dirty.add(cell)
            if data.shape[1] >= 6:
                # Reflected-strength statistics: metal machines return far more
                # energy than rock faces, which splits machine from wall below.
                totals = self._snr.get(cell)
                if totals is None:
                    totals = self._snr[cell] = [0.0, 0]
                totals[0] += float(data[sample, 5].sum())
                totals[1] += len(sample)
            if data.shape[1] >= 7:
                # RCS (radar cross-section), when the sensor reports it, is the
                # same strength measurement already compensated for range - the
                # preferred machine-vs-wall discriminator.
                totals = self._rcs.get(cell)
                if totals is None:
                    totals = self._rcs[cell] = [0.0, 0]
                totals[0] += float(data[sample, 6].sum())
                totals[1] += len(sample)
            self._learned[cell] = now
        if self._last_publish is None:
            self._last_publish = now
            return None
        if now - self._last_publish >= self.publish_interval_s:
            self._last_publish = now
            return self.snapshot()
        return None

    def map_age_s(self, x, y, now):
        """Seconds since the cell under (x, y) was first observed.

        0.0 for brand-new frontier cells; None when the map has never seen the
        cell at all. Consumers use this to tell "cluster on terrain the map is
        still learning" (approach-frontier warm-up burst) from "cluster on
        ground the map already understands" (a real unexplained object)."""
        cell = (int(math.floor(x / self.cell_m)), int(math.floor(y / self.cell_m)))
        first = self._first_seen.get(cell)
        return None if first is None else max(0.0, now - first)

    def snapshot(self):
        """Classify every sufficiently observed cell."""
        if self._stats_min_samples != self.min_samples:
            # Live-tuned evidence threshold: every cell's eligibility changes.
            self._stats_min_samples = self.min_samples
            self._stats.clear()
            self._dirty.update(self._cells)
        # Only cells that gained samples since the last snapshot can have new
        # statistics; everything else (terrain out of view) keeps its values.
        for cell in self._dirty:
            bucket = self._cells[cell]
            if len(bucket) >= self.min_samples:
                self._stats[cell] = bucket.ground_and_top()
        self._dirty.clear()
        stats = self._stats

        cells = []
        surface = {}
        categories = {}
        for (i, j), (ground, top) in stats.items():
            max_rise = 0.0
            max_drop = 0.0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if not (di or dj):
                        continue
                    neighbor = stats.get((i + di, j + dj))
                    if neighbor is None:
                        continue
                    difference = neighbor[0] - ground
                    max_rise = max(max_rise, difference)
                    max_drop = max(max_drop, -difference)
            gradient = max(max_rise, max_drop) / self.cell_m
            span = top - ground
            # Span a smooth planar slope at the measured gradient would show
            # inside one cell (1.2 covers the diagonal) plus noise slack. Only
            # span beyond this is vertical structure; otherwise a 30-40 deg
            # loose-ground slope would masquerade as a wall.
            planar_span = gradient * self.cell_m * 1.2 + 0.5
            if max_drop >= self.edge_drop and span <= self.flat_span:
                # Abrupt drop beside a flat lip: a true negative obstacle.
                # Mid-slope cells (large own span) are just more slope.
                category = EDGE
            elif span > max(self.wall_height, planar_span) or gradient > self.tan_wall:
                category = WALL          # Positive obstacle: face / cliff / object.
            elif gradient > self.tan_slope:
                category = SLOPE
            else:
                category = DRIVABLE
            categories[(i, j)] = category

        # Compact WALL islands sitting in well-observed flat ground are objects
        # (parked machines, boulders), not terrain: reclassify as OBSTACLE.
        # Berms and bench faces form long connected chains and stay WALL - and
        # so do fragments bordered by slope or unknown cells, which are far
        # more likely partially observed pit-wall terrain than real objects.
        walls = {cell for cell, category in categories.items() if category == WALL}
        well_observed = lambda cell: len(self._cells[cell]) >= self.obstacle_min_samples
        visited = set()
        for start in walls:
            if start in visited:
                continue
            stack = [start]
            visited.add(start)
            component = []
            while stack:
                current = stack.pop()
                component.append(current)
                # 8-connectivity: terrace rings curve, so face fragments chain
                # diagonally into long WALL arcs instead of fake compact islands.
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if not (di or dj):
                            continue
                        neighbor = (current[0] + di, current[1] + dj)
                        if neighbor in walls and neighbor not in visited:
                            visited.add(neighbor)
                            stack.append(neighbor)
            if len(component) > self.obstacle_max_cells:
                # Too large to be one machine, but a metal machine PARKED
                # AGAINST the wall merges into such chains. Reflectivity splits
                # them: metal returns far more energy per cell than rock.
                # Preferred evidence is RCS (range-compensated by the sensor):
                # cells well above the chain's median cross-section are
                # machines. Without RCS the raw strength is used instead, but
                # against a LOCAL median (within 6 cells), because received
                # power falls with range and a chain-wide comparison would
                # flag every near cell of a long wall.
                rcs_means = {cell: self._rcs[cell][0] / self._rcs[cell][1]
                             for cell in component
                             if self._rcs.get(cell) and self._rcs[cell][1] >= self.min_samples}
                if len(rcs_means) >= 4:
                    median_rcs = float(np.median(list(rcs_means.values())))
                    if median_rcs > 0:
                        for cell, mean in rcs_means.items():
                            if mean >= self.obstacle_snr_ratio * median_rcs and well_observed(cell):
                                categories[cell] = OBSTACLE
                    continue
                means = {cell: self._snr[cell][0] / self._snr[cell][1]
                         for cell in component
                         if self._snr.get(cell) and self._snr[cell][1] >= self.min_samples}
                if len(means) >= 4:
                    cells_with_snr = list(means)
                    for cell, mean in means.items():
                        local = [means[other] for other in cells_with_snr
                                 if other != cell
                                 and max(abs(other[0] - cell[0]),
                                         abs(other[1] - cell[1])) <= 6]
                        if len(local) < 4:
                            continue
                        median_snr = float(np.median(local))
                        if (median_snr > 0 and mean >= self.obstacle_snr_ratio * median_snr
                                and well_observed(cell)):
                            categories[cell] = OBSTACLE
                continue
            drivable_border = 0
            other_border = 0
            border_grounds = []
            members = set(component)
            for cell in component:
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    neighbor = (cell[0] + di, cell[1] + dj)
                    if neighbor in members:
                        continue
                    if categories.get(neighbor) == DRIVABLE:
                        drivable_border += 1
                        border_grounds.append(stats[neighbor][0])
                    else:  # slope, edge, foreign wall or unknown
                        other_border += 1
            if drivable_border <= other_border:
                continue
            # A machine rises above ALL surrounding ground; a bench-face cell
            # between two flat terraces tops out level with the upper terrace.
            island_top = max(stats[cell][1] for cell in component)
            if (island_top > max(border_grounds) + self.obstacle_rise
                    and all(well_observed(cell) for cell in component)):
                for cell in component:
                    categories[cell] = OBSTACLE

        # ---- PIT (pothole) detection ------------------------------------------
        # A pit is a compact basin: lower than the surrounding observed ground
        # in EVERY direction. The all-directions rule is what separates a real
        # pothole from a terrace toe, which is below its uphill side but level
        # with or above its downhill side. A pit is a negative obstacle too
        # shallow for the EDGE rule but still dangerous - a 2-3 m pothole
        # swallows a wheel. Detection is pure geometry from the learned heights,
        # so the calculated depth is published with the cells.
        rim_rise = 0.4 * self.pit_min_depth  # every rim direction must rise this much
        pit_cells = []
        for cell in stats:
            if categories.get(cell) in (WALL, EDGE, OBSTACLE):
                continue  # vertical structure is classified already
            own_ground = stats[cell][0]
            i, j = cell
            direction_rims = []
            all_grounds = []
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rim = None
                for step in (1, 2):
                    neighbor = (i + di * step, j + dj * step)
                    # Only observed, non-vertical terrain is a valid reference.
                    if neighbor in stats and categories.get(neighbor) in (DRIVABLE, SLOPE):
                        ground = stats[neighbor][0]
                        rim = ground if rim is None else max(rim, ground)
                        all_grounds.append(ground)
                if rim is not None:
                    direction_rims.append(rim)
            if len(direction_rims) < 4 or len(all_grounds) < self.pit_min_neighbors:
                continue  # all 4 directions must be OBSERVED: radar occlusion
                # hides the downhill side of a terrace, and 3 rising uphill
                # directions alone would fake a basin there
            if any(rim < own_ground + rim_rise for rim in direction_rims):
                continue  # open on one side: slope or coverage fringe, not a basin
            # Median, not min, for the depth so the pit's own sloped bank cells
            # cannot mask how deep the floor really is.
            if float(np.median(all_grounds)) - own_ground >= self.pit_min_depth:
                pit_cells.append(cell)
        for cell in pit_cells:  # applied after the scan: a frozen reference
            categories[cell] = PIT

        guard_floor = {}
        # Publish-time reference for per-cell age (the HUD tints cells the map
        # has only just met). _last_publish is set by observe() right before
        # snapshot(); direct calls (tests) fall back to the newest first-seen.
        now = self._last_publish
        if now is None and self._first_seen:
            now = max(self._first_seen.values())
        # Reference for "seconds since this cell last received a return": lets
        # a display tell ground the radars are watching now from ground they
        # mapped earlier and are no longer covering.
        latest = self._last_publish
        if latest is None and self._learned:
            latest = max(self._learned.values())
        ages = []
        seen = []
        for (i, j), (ground, top) in stats.items():
            category = categories[(i, j)]
            # Residual threshold: steep terrain clamps against its top so wall/
            # bench faces vanish from the residual; flat cells, PIT floors and
            # OBSTACLE islands clamp against their ground so stationary objects
            # standing on them are never learned away into the map.
            surface[(i, j)] = top if category in (SLOPE, WALL) else ground
            # The Doppler guard is void below this height: nothing real moves
            # below the ground surface, but multipath mirror ghosts (with
            # convincing Doppler) live exactly there.
            guard_floor[(i, j)] = ground - 0.3
            cells.append([round((i + 0.5) * self.cell_m, 1),
                          round((j + 0.5) * self.cell_m, 1),
                          round(ground, 2), category])
            first = self._first_seen.get((i, j))
            ages.append(None if first is None or now is None
                        else round(max(0.0, now - first), 1))
            learned = self._learned.get((i, j))
            seen.append(None if learned is None or latest is None
                        else round(max(0.0, latest - learned), 1))
        self._surface = surface
        self._guard_floor = guard_floor
        # age_s and seen_s are PARALLEL lists (same order as cells): existing
        # consumers that unpack 4-element cell rows keep working untouched.
        return {"cell_m": self.cell_m, "cells": cells, "age_s": ages, "seen_s": seen}

    def residual(self, rows, radar_position=None, radar_velocity=None):
        """Subtract the learned static surface from a point batch.

        input  : rows [[t, x, y, z, v], ...] (same cleaned stream observe() sees)
                 radar_position / radar_velocity (optional): platform state for
                 ego-motion-compensated Doppler. A static point must measure
                 v = -(v_ego . unit(p - radar)); any point whose Doppler
                 deviates from that is moving and is always kept - even inside
                 WALL cells, so a person walking beside a berm is not erased.
        output : the surviving rows - moving points, points above their cell's
                 surface threshold plus margin, or points in unmapped cells.
        Call observe() first so the map keeps learning from the full stream."""
        if not self._surface or not len(rows):
            return rows
        data = np.asarray(rows, dtype=float)
        indices = np.floor(data[:, 1:3] / self.cell_m).astype(np.int64)
        # Unknown cells fall back to -inf: their points always survive.
        thresholds = np.fromiter(
            (self._surface.get((i, j), -math.inf) for i, j in indices),
            dtype=float, count=len(data))
        keep = data[:, 3] > thresholds + self.residual_margin
        if radar_position is not None and radar_velocity is not None:
            velocity = np.asarray(radar_velocity, dtype=float)
            delta = data[:, 1:4] - np.asarray(radar_position, dtype=float)
            distance = np.linalg.norm(delta, axis=1)
            distance[distance == 0] = 1.0
            expected = -(delta @ velocity) / distance
            # Mount offsets make each radar's true LOS velocity deviate from the
            # platform's; the error scales with ego speed, so widen the gate
            # accordingly (tight when parked, conservative when driving).
            gate = self.residual_doppler + 0.25 * float(np.linalg.norm(velocity))
            moving = np.abs(data[:, 4] - expected) > gate
            # The guard only protects physically possible movers: nothing real
            # moves below the ground surface. Multipath mirror ghosts live
            # exactly there - with convincing Doppler - so they get no
            # protection and stay explained away.
            floors = np.fromiter(
                (self._guard_floor.get((i, j), -math.inf) for i, j in indices),
                dtype=float, count=len(data))
            keep |= moving & (data[:, 3] >= floors)
        self.residual_kept += int(keep.sum())
        self.residual_dropped += int((~keep).sum())
        if self.residual_dropped >= self._next_report:
            total = self.residual_kept + self.residual_dropped
            LOG.info("Terrain residual: %d of %d points explained by the static "
                     "map (%.1f%%), %d kept for clustering",
                     self.residual_dropped, total,
                     100.0 * self.residual_dropped / max(total, 1), self.residual_kept)
            self._next_report = self.residual_dropped * 2
        if keep.all():
            return rows  # nothing explained: skip the array->list rebuild
        return data[keep].tolist()
