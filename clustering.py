import logging
import queue

import hdbscan
import numpy as np
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger("clustering")


class clustering:
    """Parses scheduler queue items of the form {time: [x_m, y_m, z_m, velocity_mps]}
    and clusters the detections with HDBSCAN over sliding time windows."""

    def __init__(self, window_s=1.0, min_cluster_size=5, min_samples=None,
                 use_velocity=True, allow_single_cluster=True, cluster_selection_epsilon=0.0,
                 max_points=10000, max_cluster_size=0):
        self.window_s = window_s
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.use_velocity = use_velocity
        self.allow_single_cluster = allow_single_cluster
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.max_points = max_points
        # Caps how many points one cluster may absorb (0 = unlimited). Prevents
        # the degenerate "whole window collapses into one mega cluster" windows
        # on uniform terrain, which hide every object inside the merged blob.
        self.max_cluster_size = max_cluster_size
        self._buffer = []  # rows of [time, x, y, z, velocity]
        self._window_start = None

    def reset(self):
        """Discard the current window buffer (e.g. on scenario switch)."""
        self._buffer = []
        self._window_start = None

    @staticmethod
    def parse(item):
        """Convert a queue item into [time, x, y, z, v, snr] rows.

        Accepts {time: [x, y, z, v]} (single coordinate) and
        {time: [[x, y, z, v, snr], ...]} (a whole frame batch). The trailing
        signal_strength_rel is optional and defaults to 0.0 when absent."""
        rows = []
        for simulation_time, value in item.items():
            batch = value if value and isinstance(value[0], (list, tuple)) else [value]
            for coordinate in batch:
                try:
                    x, y, z, velocity = (float(v) for v in coordinate[:4])
                    snr = float(coordinate[4]) if len(coordinate) > 4 else 0.0
                    rows.append([float(simulation_time), x, y, z, velocity, snr])
                except (TypeError, ValueError, IndexError):
                    LOG.warning("Skipping malformed coordinate %r at time %r", coordinate, simulation_time)
        return rows

    def add(self, item):
        """Add one queue item to the current window.

        Returns the clusters of any completed window, otherwise an empty list."""
        return self._add_rows(self.parse(item))

    def _add_rows(self, rows):
        clusters = []
        if len(rows) and rows[0][0] == rows[-1][0]:
            # Fast path: a frame batch shares one timestamp, so the window
            # boundary needs checking once, not per row.
            simulation_time = rows[0][0]
            if self._window_start is None:
                self._window_start = simulation_time
            elif simulation_time - self._window_start >= self.window_s:
                clusters.extend(self.flush())
                self._window_start = simulation_time
            self._buffer.extend(rows)
            return clusters
        for row in rows:
            simulation_time = row[0]
            if self._window_start is None:
                self._window_start = simulation_time
            elif simulation_time - self._window_start >= self.window_s:
                clusters.extend(self.flush())
                self._window_start = simulation_time
            self._buffer.append(row)
        return clusters

    def flush(self):
        """Cluster all buffered detections and reset the window."""
        if not self._buffer:
            return []
        rows = np.asarray(self._buffer, dtype=float)
        self._buffer = []
        self._window_start = None
        if len(rows) > self.max_points:
            # Uniform subsample keeps HDBSCAN runtime bounded on dense windows.
            keep = np.random.default_rng().choice(len(rows), self.max_points, replace=False)
            rows = rows[keep]
        return self._cluster(rows)

    def _cluster(self, rows):
        # Clustering features stay geometric (x, y, z, v); signal_strength_rel
        # rides along in the rows for downstream consumers (classifier, SNR
        # stats) without influencing cluster membership.
        features = rows[:, 1:5] if self.use_velocity else rows[:, 1:4]
        if len(rows) < self.min_cluster_size:
            labels = np.full(len(rows), -1)
            probabilities = np.zeros(len(rows))
        else:
            scaled = StandardScaler().fit_transform(features)
            clusterer = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size,
                                        min_samples=self.min_samples,
                                        allow_single_cluster=self.allow_single_cluster,
                                        cluster_selection_epsilon=self.cluster_selection_epsilon,
                                        max_cluster_size=self.max_cluster_size)
            labels = clusterer.fit_predict(scaled)
            probabilities = clusterer.probabilities_

        clusters = []
        for label in sorted(set(labels)):
            mask = labels == label
            points = rows[mask]
            clusters.append({
                "label": int(label),
                "is_noise": bool(label == -1),
                "count": int(mask.sum()),
                "time_start_s": float(points[:, 0].min()),
                "time_end_s": float(points[:, 0].max()),
                "centroid_m": points[:, 1:4].mean(axis=0).tolist(),
                "mean_radial_velocity_mps": float(points[:, 4].mean()),
                "mean_snr": float(points[:, 5].mean()) if points.shape[1] > 5 else 0.0,
                "mean_probability": float(probabilities[mask].mean()),
                "points": points.tolist(),
            })
        return clusters

    def run(self, coordinate_queue, stop_event, timeout=0.5, on_clusters=None,
            on_points=None, point_filter=None):
        """Consume queue items until stop_event is set, reporting clusters per window.

        on_points, if given, receives the parsed [time, x, y, z, v, snr] rows of
        every item.
        point_filter, if given, maps parsed rows -> surviving rows before clustering
        (e.g. a ground filter removing physically impossible returns)."""
        on_clusters = on_clusters or self._log_clusters
        while not stop_event.is_set():
            try:
                item = coordinate_queue.get(timeout=timeout)
            except queue.Empty:
                continue
            try:
                rows = self.parse(item)
                if point_filter is not None and rows:
                    rows = point_filter(rows)
                if on_points and rows:
                    on_points(rows)
                clusters = self._add_rows(rows)
            finally:
                coordinate_queue.task_done()
            if clusters:
                on_clusters(clusters)
        remaining = self.flush()
        if remaining:
            on_clusters(remaining)

    @staticmethod
    def _log_clusters(clusters):
        # DEBUG: ~20 lines per window at INFO measurably slowed the live loop.
        if not LOG.isEnabledFor(logging.DEBUG):
            return
        for cluster in clusters:
            if cluster["is_noise"]:
                LOG.debug("Noise: %d detections between %.3fs and %.3fs",
                          cluster["count"], cluster["time_start_s"], cluster["time_end_s"])
            else:
                LOG.debug("Cluster %d: %d detections, centroid=(%.2f, %.2f, %.2f) m, "
                          "velocity=%.2f m/s, probability=%.2f",
                          cluster["label"], cluster["count"], *cluster["centroid_m"],
                          cluster["mean_radial_velocity_mps"], cluster["mean_probability"])
