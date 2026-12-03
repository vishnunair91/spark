"""Dataset logger: taps the live pipeline and writes truth-labeled JSONL samples.

Development-time stage only: it observes the same hook outputs the viewer does
and records (measurement, label) pairs for classifier training. It adds nothing
to the perception path - unhook it and the pipeline is unchanged.

  taps   : clusters (STEP 4), tracks (STEP 5), terrain snapshots (STEP 3b),
           ghost debug rows (STEP 2 on_points with radar_id="ghosts")
  truth  : polls the simulator control API (/scene once per epoch for object
           kind/size, /view-frame for live object positions)
  output : JSONL, one sample per line:
           {"kind": "cluster"|"track"|"map_component", "label": str,
            "object_id": str|None, "features": {...}, "points": [[t,x,y,z,v,snr],...]}

Labels: human, machine, rock, structure, ghost, clutter (clusters/tracks);
map components additionally use terrain (unmatched walls).
The ghost label uses the simulator's debug ghost stream: a sample whose points
mostly coincide with recently seen ghost returns is multipath, not an object.
"""

import json
import logging
import math
import threading
import time
import urllib.request
from collections import deque

LOG = logging.getLogger("dataset_logger")

KIND_TO_LABEL = {
    "worker": "human",
    "haul_truck": "machine",
    "excavator": "machine",
    "rock": "rock",
    "barrier": "structure",
    "building": "structure",
}


def _point_key(t, x, y, z):
    return (round(t, 2), round(x, 1), round(y, 1), round(z, 1))


def cluster_features(cluster, vehicle_position=None):
    """Feature summary of one cluster dict - shared by the dataset logger and
    the runtime classifier so training and inference see identical features.

    vehicle_position enables the range features: raw SNR falls with range, so
    range_m plus the range-normalized gain (SNR * (r/50)^2, a material-gain
    proxy) are what make SNR comparable across the scene. They are None when
    the platform pose is unknown (the model treats missing as NaN)."""
    points = cluster["points"]
    zs = [p[3] for p in points]
    vs = [p[4] for p in points]
    snrs = [p[5] if len(p) > 5 else 0.0 for p in points]
    mean_v = sum(vs) / len(vs)
    mean_snr = cluster.get("mean_snr", 0.0)
    range_m = None
    normalized_gain = None
    if vehicle_position is not None:
        range_m = math.dist(cluster["centroid_m"][:2], vehicle_position[:2])
        normalized_gain = mean_snr * (max(range_m, 1.0) / 50.0) ** 2
    return {
        "count": cluster["count"],
        "centroid_m": cluster["centroid_m"],
        "extent_x_m": max(p[1] for p in points) - min(p[1] for p in points),
        "extent_y_m": max(p[2] for p in points) - min(p[2] for p in points),
        "height_m": max(zs) - min(zs),
        "mean_velocity_mps": cluster["mean_radial_velocity_mps"],
        "velocity_spread_mps": math.sqrt(sum((v - mean_v) ** 2 for v in vs) / len(vs)),
        "mean_snr": mean_snr,
        "max_snr": max(snrs),
        "mean_probability": cluster["mean_probability"],
        "range_m": range_m,
        "normalized_gain": normalized_gain,
    }


class DatasetLogger:
    def __init__(self, path, control_url="http://127.0.0.1:9001",
                 match_gate_m=3.0, ghost_fraction=0.5, ghost_memory_s=5.0,
                 max_points_per_sample=512, poll_interval_s=0.5):
        self.path = path
        self.control_url = control_url
        self.match_gate = match_gate_m
        self.ghost_fraction = ghost_fraction
        self.ghost_memory_s = ghost_memory_s
        self.max_points = max_points_per_sample
        self.poll_interval = poll_interval_s
        self._objects = {}       # id -> {"kind", "size_m"}
        self._snapshots = deque(maxlen=600)  # (sim_time, [{"id", "position_m", ...}])
        self._ghost_keys = set()
        self._ghost_queue = deque()  # (sim_time, key) for expiry
        self._lock = threading.Lock()
        self._file = None
        self._stop = threading.Event()
        self._thread = None
        self.samples_written = 0

    # ------------------------------------------------------------- lifecycle
    def start(self):
        self._file = open(self.path, "a", encoding="utf-8")
        self._thread = threading.Thread(target=self._poll_truth, daemon=True)
        self._thread.start()
        LOG.info("Dataset logger writing to %s", self.path)
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._file is not None:
            self._file.close()
            self._file = None
        LOG.info("Dataset logger stopped after %d samples", self.samples_written)

    # ------------------------------------------------------------ truth feed
    def _poll_truth(self):
        epoch = None
        while not self._stop.wait(self.poll_interval):
            try:
                with urllib.request.urlopen(f"{self.control_url}/view-frame", timeout=2) as resp:
                    frame = json.loads(resp.read())
                if frame.get("frame", {}).get("scenario_epoch") != epoch:
                    with urllib.request.urlopen(f"{self.control_url}/scene", timeout=2) as resp:
                        scene = json.loads(resp.read())
                    epoch = scene.get("scenario_epoch")
                    self.set_scene(scene.get("objects", []))
                platform = frame["frame"].get("platform_pose", {}).get("position_m")
                self.ingest_truth(frame["frame"]["simulation_time_s"], frame["objects"],
                                  platform)
            except OSError:
                continue

    def set_scene(self, object_specs):
        """Register object kind/size metadata (normally from GET /scene)."""
        with self._lock:
            self._objects = {spec["id"]: {"kind": spec.get("kind"),
                                          "size_m": spec.get("size_m", [2, 2, 2])}
                             for spec in object_specs}

    def ingest_truth(self, sim_time, objects, platform_position=None):
        """Record one ground-truth snapshot (normally from GET /view-frame)."""
        with self._lock:
            self._snapshots.append((float(sim_time), objects, platform_position))

    def observe_ghosts(self, sim_time, rows):
        """Remember debug ghost returns so samples made of them can be labeled."""
        with self._lock:
            for row in rows:
                key = _point_key(sim_time, row[0], row[1], row[2])
                self._ghost_keys.add(key)
                self._ghost_queue.append((sim_time, key))
            while self._ghost_queue and sim_time - self._ghost_queue[0][0] > self.ghost_memory_s:
                _, key = self._ghost_queue.popleft()
                self._ghost_keys.discard(key)

    # -------------------------------------------------------------- labeling
    def _nearest_snapshot(self, sim_time):
        with self._lock:
            if not self._snapshots:
                return None
            if sim_time is None:  # most recent truth (static map has no time)
                return self._snapshots[-1]
            return min(self._snapshots, key=lambda s: abs(s[0] - sim_time))

    def _match_object(self, position, sim_time):
        """Nearest truth object within its size-scaled gate, or None."""
        snapshot = self._nearest_snapshot(sim_time)
        if snapshot is None:
            return None, None
        best_id, best_distance = None, math.inf
        with self._lock:
            metadata = dict(self._objects)
        for record in snapshot[1]:
            pos = record["position_m"]
            distance = math.dist(position[:2], pos[:2])
            size = metadata.get(record["id"], {}).get("size_m", [2, 2, 2])
            gate = self.match_gate + max(size[:2]) / 2
            if distance <= gate and distance < best_distance:
                best_id, best_distance = record["id"], distance
        if best_id is None:
            return None, None
        return best_id, best_distance

    def _ghostly(self, points):
        if not points:
            return False
        with self._lock:
            hits = sum(1 for p in points
                       if _point_key(p[0], p[1], p[2], p[3]) in self._ghost_keys)
        return hits / len(points) >= self.ghost_fraction

    def _label_for(self, object_id):
        kind = self._objects.get(object_id, {}).get("kind")
        return KIND_TO_LABEL.get(kind, "structure")

    # --------------------------------------------------------------- logging
    def log_clusters(self, clusters):
        for cluster in clusters:
            if cluster["is_noise"]:
                continue
            points = cluster["points"]
            mid_time = (cluster["time_start_s"] + cluster["time_end_s"]) / 2
            if self._ghostly(points):
                label, object_id, distance = "ghost", None, None
            else:
                object_id, distance = self._match_object(cluster["centroid_m"], mid_time)
                label = self._label_for(object_id) if object_id else "clutter"
            snapshot = self._nearest_snapshot(mid_time)
            platform = snapshot[2] if snapshot else None
            self._write({
                "kind": "cluster", "label": label, "object_id": object_id,
                "match_distance_m": distance, "time_s": mid_time,
                "features": cluster_features(cluster, platform),
                "points": self._subsample(points),
            })

    def log_tracks(self, tracks):
        for track in tracks:
            object_id, distance = self._match_object(track["position_m"], track["time_s"])
            label = self._label_for(object_id) if object_id else "clutter"
            self._write({
                "kind": "track", "label": label, "object_id": object_id,
                "match_distance_m": distance, "time_s": track["time_s"],
                "features": {key: track[key] for key in
                             ("track_id", "position_m", "velocity_mps", "speed_mps",
                              "hits", "misses", "age_windows", "coasting",
                              "ghost_suspect", "count")},
            })

    def log_terrain(self, snapshot):
        """Label connected WALL(3)/OBSTACLE(5) components of a map snapshot."""
        cell = snapshot["cell_m"]
        grid = {}
        for x, y, z, category in snapshot["cells"]:
            if category in (3, 5):
                grid[(round(x / cell - 0.5), round(y / cell - 0.5))] = (x, y, z, category)
        seen = set()
        for start in grid:
            if start in seen:
                continue
            stack, component = [start], []
            seen.add(start)
            while stack:
                current = stack.pop()
                component.append(grid[current])
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        neighbor = (current[0] + di, current[1] + dj)
                        if neighbor in grid and neighbor not in seen:
                            seen.add(neighbor)
                            stack.append(neighbor)
            xs = [c[0] for c in component]
            ys = [c[1] for c in component]
            center = (sum(xs) / len(xs), sum(ys) / len(ys))
            object_id, distance = self._match_object(center, None)
            label = self._label_for(object_id) if object_id else "terrain"
            self._write({
                "kind": "map_component", "label": label, "object_id": object_id,
                "match_distance_m": distance,
                "features": {"category": component[0][3], "cell_count": len(component),
                             "extent_x_m": max(xs) - min(xs) + cell,
                             "extent_y_m": max(ys) - min(ys) + cell,
                             "center_m": center,
                             "mean_ground_z_m": sum(c[2] for c in component) / len(component)},
                "cells": [[c[0], c[1], c[2]] for c in component],
            })

    # ---------------------------------------------------------------- helpers

    def _subsample(self, points):
        if len(points) <= self.max_points:
            return points
        step = len(points) / self.max_points
        return [points[int(i * step)] for i in range(self.max_points)]

    def _write(self, sample):
        if self._file is None:
            return
        self._file.write(json.dumps(sample) + "\n")
        self.samples_written += 1
        if self.samples_written % 500 == 0:
            self._file.flush()
            LOG.info("Dataset logger: %d samples", self.samples_written)
