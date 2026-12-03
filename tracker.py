"""Multi-object tracker: GNN association + Kalman filtering + M-of-N confirmation.

Consumes the clustering stage's window output and maintains persistent object
tracks across windows:

  input  (per window): list of cluster dicts
      {"label", "is_noise", "count", "time_start_s", "time_end_s",
       "centroid_m": [x, y, z], "mean_radial_velocity_mps", "mean_snr",
       "points": [[t,x,y,z,v,snr],...]}
  output (per window): list of track dicts
      {"track_id": int, "position_m": [x, y, z], "velocity_mps": [vx, vy],
       "speed_mps": float, "hits": int, "misses": int, "age_windows": int,
       "confirmed": bool, "coasting": bool, "ghost_suspect": bool,
       "count": int, "time_s": float,
       "micro_doppler": {...}|None, "gait_confirmed": bool}

Algorithms: constant-velocity Kalman filter per track, Mahalanobis-gated global
nearest neighbour association solved with the Hungarian algorithm, and M-of-N
track confirmation. Flickering clutter and mirrored multipath ghosts fail the
persistence and Doppler-consistency tests instead of becoming objects.
A micro-Doppler gait analysis runs on each confirmed track's point history:
swinging limbs modulate per-point Doppler at the limb cadence, which no rigid
machine can imitate (see micro_doppler.py).
"""

import logging
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

import micro_doppler

LOG = logging.getLogger("tracker")

GATE_CHI2_3DOF_99 = 11.34  # Mahalanobis^2 gate for a 3D position innovation.


class Track:
    def __init__(self, track_id, measurement, meas_std):
        x, y, z = measurement["centroid_m"]
        # State [x, y, z, vx, vy]; velocity starts unknown (large covariance).
        self.state = np.array([x, y, z, 0.0, 0.0])
        self.covariance = np.diag([meas_std**2, meas_std**2, meas_std**2, 9.0, 9.0])
        self.track_id = track_id
        self.hits = 1
        self.misses = 0
        self.age = 1
        self.confirmed = False
        self.ghost_evidence = 0
        self.last_time = measurement["time_s"]
        self.last_count = measurement["count"]
        self.points_history = deque(maxlen=16)  # (window_time, [t, v] array) for micro-Doppler.
        self.points_history.append(
            (measurement["time_s"], micro_doppler.doppler_slice(measurement["points"])))

    @property
    def ghost_suspect(self):
        return self.ghost_evidence >= 2

    def to_dict(self, coasting):
        gait = micro_doppler.analyze(self.points_history)
        return {
            "track_id": self.track_id,
            "position_m": [float(v) for v in self.state[:3]],
            "velocity_mps": [float(self.state[3]), float(self.state[4])],
            "speed_mps": float(np.hypot(self.state[3], self.state[4])),
            "hits": self.hits, "misses": self.misses, "age_windows": self.age,
            "confirmed": self.confirmed, "coasting": coasting,
            "ghost_suspect": self.ghost_suspect,
            "count": self.last_count, "time_s": self.last_time,
            "micro_doppler": gait,
            "gait_confirmed": bool(gait and gait["human_like"]),
        }


class Tracker:
    def __init__(self, meas_std_m=0.5, accel_std_mps2=1.0, merge_radius_m=1.5,
                 confirm_hits=3, confirm_window=4, max_misses=3,
                 doppler_tolerance_mps=1.5, min_cluster_points=5,
                 max_extent_m=15.0, min_density_per_m2=0.5):
        self.meas_std = meas_std_m
        self.accel_std = accel_std_mps2
        self.merge_radius = merge_radius_m
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.max_misses = max_misses
        self.doppler_tolerance = doppler_tolerance_mps
        self.min_cluster_points = min_cluster_points
        # Objects are compact and dense; terrain fragments are huge and sparse
        # (measured: objects <=2 m at 6-73 pts/m^2, terrain 17-36 m at 0.02).
        # Only object-like clusters become track measurements.
        self.max_extent = max_extent_m
        self.min_density = min_density_per_m2
        self.tracks = []
        self._next_id = 1
        self._last_time = None
        self._measurement_matrix = np.zeros((3, 5))
        self._measurement_matrix[:3, :3] = np.eye(3)

    def reset(self):
        """Drop all tracks (e.g. on scenario switch)."""
        self.tracks = []
        self._last_time = None

    # ------------------------------------------------------------------ input
    def _measurements(self, clusters):
        """Merge co-located clusters into object measurements.

        HDBSCAN splits one articulated object (torso/limbs) into co-located
        velocity clusters; single-linkage on horizontal centroid distance
        reunites them while keeping every raw point for micro-Doppler."""
        candidates = []
        for cluster in clusters:
            if cluster["is_noise"] or cluster["count"] < self.min_cluster_points:
                continue
            if not self._object_like(cluster):
                continue
            candidates.append(cluster)
        groups = []
        for cluster in candidates:
            cx, cy = cluster["centroid_m"][0], cluster["centroid_m"][1]
            merged_into = None
            for group in groups:
                if any(np.hypot(cx - other["centroid_m"][0], cy - other["centroid_m"][1])
                       <= self.merge_radius for other in group):
                    if merged_into is None:
                        group.append(cluster)
                        merged_into = group
                    else:  # Cluster links two groups: merge them.
                        merged_into.extend(group)
                        group.clear()
            if merged_into is None:
                groups.append([cluster])
        measurements = []
        for group in groups:
            if not group:
                continue
            counts = np.array([c["count"] for c in group], dtype=float)
            centroids = np.array([c["centroid_m"] for c in group], dtype=float)
            velocity = np.array([c["mean_radial_velocity_mps"] for c in group])
            time_mid = float(np.mean([(c["time_start_s"] + c["time_end_s"]) / 2 for c in group]))
            points = [p for c in group for p in c["points"]]
            measurements.append({
                "centroid_m": (centroids * counts[:, None]).sum(axis=0) / counts.sum(),
                "radial_velocity_mps": float((velocity * counts).sum() / counts.sum()),
                "count": int(counts.sum()),
                "time_s": time_mid,
                "points": points,
            })
        return measurements

    def _object_like(self, cluster):
        """Compactness gate: extended sparse structure (terrain, walls) is not an
        object and must not spawn tracks - its arbitrary re-fragmentation between
        windows would otherwise masquerade as motion."""
        points = np.asarray(cluster["points"], dtype=float)
        extent_x = points[:, 1].max() - points[:, 1].min()
        extent_y = points[:, 2].max() - points[:, 2].min()
        if max(extent_x, extent_y) > self.max_extent:
            return False
        density = cluster["count"] / max(1.0, extent_x * extent_y)
        return density >= self.min_density

    # ------------------------------------------------------------- kalman math
    def _predict(self, track, dt):
        transition = np.eye(5)
        transition[0, 3] = dt
        transition[1, 4] = dt
        q = self.accel_std**2
        noise = np.zeros((5, 5))
        for pos, vel in ((0, 3), (1, 4)):
            noise[pos, pos] = q * dt**4 / 4
            noise[pos, vel] = noise[vel, pos] = q * dt**3 / 2
            noise[vel, vel] = q * dt**2
        noise[2, 2] = (0.2 * dt)**2  # z drifts slowly (terrain following).
        track.state = transition @ track.state
        track.covariance = transition @ track.covariance @ transition.T + noise

    def _innovation(self, track, measurement):
        residual = np.asarray(measurement["centroid_m"]) - track.state[:3]
        s_matrix = (self._measurement_matrix @ track.covariance @ self._measurement_matrix.T
                    + np.eye(3) * self.meas_std**2)
        return residual, s_matrix

    def _update_track(self, track, measurement):
        residual, s_matrix = self._innovation(track, measurement)
        gain = track.covariance @ self._measurement_matrix.T @ np.linalg.inv(s_matrix)
        track.state = track.state + gain @ residual
        track.covariance = (np.eye(5) - gain @ self._measurement_matrix) @ track.covariance
        track.last_time = measurement["time_s"]
        track.last_count = measurement["count"]
        track.points_history.append(
            (measurement["time_s"], micro_doppler.doppler_slice(measurement["points"])))

    # ------------------------------------------------------------------ update
    def update(self, clusters, vehicle_position=None):
        """Advance the tracker by one clustering window; returns track dicts."""
        measurements = self._measurements(clusters)
        time_now = measurements[0]["time_s"] if measurements else None
        dt = None
        if time_now is not None and self._last_time is not None:
            dt = max(1e-3, time_now - self._last_time)
        if time_now is not None:
            self._last_time = time_now

        if dt is not None:
            for track in self.tracks:
                self._predict(track, dt)

        # Gated cost matrix (Mahalanobis^2), Hungarian assignment.
        unmatched_measurements = set(range(len(measurements)))
        matched = {}
        if self.tracks and measurements:
            large = 1e6
            cost = np.full((len(self.tracks), len(measurements)), large)
            for i, track in enumerate(self.tracks):
                for j, measurement in enumerate(measurements):
                    residual, s_matrix = self._innovation(track, measurement)
                    distance = residual @ np.linalg.inv(s_matrix) @ residual
                    if distance <= GATE_CHI2_3DOF_99:
                        cost[i, j] = distance
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < large:
                    matched[i] = j
                    unmatched_measurements.discard(j)

        survivors = []
        results = []
        for i, track in enumerate(self.tracks):
            track.age += 1
            if i in matched:
                measurement = measurements[matched[i]]
                self._check_doppler(track, measurement, vehicle_position)
                self._update_track(track, measurement)
                track.hits += 1
                track.misses = 0
                if track.hits >= self.confirm_hits:
                    track.confirmed = True
                coasting = False
            else:
                track.misses += 1
                coasting = True
            # Lifecycle: drop stale tentatives and long-coasting tracks.
            if not track.confirmed and track.age > self.confirm_window:
                continue
            if track.misses > self.max_misses:
                continue
            survivors.append(track)
            if track.confirmed:
                results.append(track.to_dict(coasting))

        for j in unmatched_measurements:
            survivors.append(Track(self._next_id, measurements[j], self.meas_std))
            self._next_id += 1
        self.tracks = survivors
        return results

    def _check_doppler(self, track, measurement, vehicle_position):
        """Mirrored multipath ghosts report Doppler that contradicts their own
        apparent motion; accumulate evidence instead of judging one window."""
        if vehicle_position is None or track.hits < 1:
            return
        line_of_sight = np.asarray(measurement["centroid_m"]) - np.asarray(vehicle_position)
        norm = np.linalg.norm(line_of_sight)
        if norm < 1.0:
            return
        line_of_sight = line_of_sight / norm
        expected = track.state[3] * line_of_sight[0] + track.state[4] * line_of_sight[1]
        mismatch = abs(measurement["radial_velocity_mps"] - expected)
        if mismatch > self.doppler_tolerance and track.age > 1:
            track.ghost_evidence = min(track.ghost_evidence + 1, 4)
        else:
            track.ghost_evidence = max(track.ghost_evidence - 1, 0)
