"""Runtime object classifier: labels clusters with a model trained offline.

Sits after clustering (STEP 5b): consumes the same cluster dicts the tracker
sees and attaches "class" / "class_confidence" to every non-noise cluster.
Purely additive - it never drops or moves anything, so unhooking it leaves
the pipeline unchanged.

  input  : cluster dicts (see scheduler PIPELINE ASSEMBLY for the schema)
  output : the same list; non-noise clusters gain
           "class": str (human/machine/rock/structure/ghost/clutter)
           "class_confidence": float (0..1)

Train the model with train_classifier.py; features must stay in sync, which
is why both sides share dataset_logger.cluster_features / feature_vector.
"""

import logging

from dataset_logger import cluster_features

LOG = logging.getLogger("object_classifier")

FEATURE_NAMES = [
    "count", "extent_x_m", "extent_y_m", "footprint_m2", "aspect_ratio",
    "density_per_m2", "height_m", "abs_velocity_mps", "velocity_spread_mps",
    "mean_snr", "max_snr", "mean_probability", "range_m", "normalized_gain",
]


def feature_vector(features):
    """Flatten a cluster feature dict (logger schema) into the model's vector.

    Missing range features become NaN; HistGradientBoosting handles NaN
    natively, so poses are optional at both training and inference time."""
    nan = float("nan")
    extent_x = max(features["extent_x_m"], 0.1)
    extent_y = max(features["extent_y_m"], 0.1)
    footprint = extent_x * extent_y
    return [
        features["count"],
        features["extent_x_m"],
        features["extent_y_m"],
        footprint,
        max(extent_x, extent_y) / min(extent_x, extent_y),
        features["count"] / footprint,
        features["height_m"],
        abs(features["mean_velocity_mps"]),
        features["velocity_spread_mps"],
        features["mean_snr"],
        features["max_snr"],
        features["mean_probability"],
        features.get("range_m") if features.get("range_m") is not None else nan,
        features.get("normalized_gain") if features.get("normalized_gain") is not None else nan,
    ]


class ObjectClassifier:
    def __init__(self, model_path):
        import joblib
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.classes = list(self.model.classes_)
        if bundle.get("feature_names") != FEATURE_NAMES:
            raise ValueError("Model features do not match this code; retrain "
                             "with train_classifier.py")
        LOG.info("Loaded classifier (%s) from %s", "/".join(self.classes), model_path)

    def classify(self, clusters, vehicle_position=None):
        """Attach class/class_confidence/class_probs to non-noise clusters."""
        real = [c for c in clusters if not c["is_noise"]]
        if not real:
            return clusters
        vectors = [feature_vector(cluster_features(c, vehicle_position)) for c in real]
        probabilities = self.model.predict_proba(vectors)
        for cluster, row in zip(real, probabilities):
            best = int(row.argmax())
            cluster["class"] = self.classes[best]
            cluster["class_confidence"] = round(float(row[best]), 3)
            cluster["class_probs"] = {label: round(float(p), 4)
                                      for label, p in zip(self.classes, row)}
        return clusters


def blend_probabilities(classes_a, row_a, weight_a, classes_b, row_b):
    """Soft vote across two models with possibly different class orders.

    Returns {label: probability} = weight_a * a + (1 - weight_a) * b; labels
    known to only one model keep that model's (weighted) share."""
    blended = {}
    for label, p in zip(classes_a, row_a):
        blended[label] = blended.get(label, 0.0) + weight_a * float(p)
    for label, p in zip(classes_b, row_b):
        blended[label] = blended.get(label, 0.0) + (1.0 - weight_a) * float(p)
    return blended


class HybridObjectClassifier:
    """Soft-voting ensemble of the two backends.

    The GBDT sees aggregate features plus range context (strong clutter/ghost
    rejection); PointNet++ sees raw per-point geometry and Doppler (strong
    human recall). Their per-window probabilities are complementary evidence,
    so the blend P = w * pointnet + (1 - w) * gbdt combines both before
    temporal fusion even starts. pointnet_weight is live-tunable."""

    def __init__(self, gbdt_path="models/cluster_classifier.joblib",
                 pointnet_path="models/pointnet.pt", pointnet_weight=0.5):
        import pointnet_classifier as pnc
        self._pnc = pnc
        self.gbdt = ObjectClassifier(gbdt_path)
        self.pointnet = pnc.PointNetObjectClassifier(pointnet_path)
        self.pointnet_weight = pointnet_weight
        LOG.info("Hybrid classifier: %.0f%% PointNet++ + %.0f%% GBDT",
                 pointnet_weight * 100, (1 - pointnet_weight) * 100)

    def classify(self, clusters, vehicle_position=None):
        real = [c for c in clusters if not c["is_noise"]]
        if not real:
            return clusters
        import numpy as np
        vectors = [feature_vector(cluster_features(c, vehicle_position)) for c in real]
        gbdt_probs = self.gbdt.model.predict_proba(vectors)
        batch = np.stack([self._pnc.cluster_to_tensor(c["points"], c["centroid_m"],
                                                      self.pointnet._rng) for c in real])
        torch = self.pointnet._torch
        with torch.no_grad():
            pn_probs = torch.softmax(self.pointnet.model(torch.from_numpy(batch)),
                                     dim=-1).numpy()
        weight = min(max(self.pointnet_weight, 0.0), 1.0)
        for cluster, pn_row, gb_row in zip(real, pn_probs, gbdt_probs):
            blended = blend_probabilities(self.pointnet.classes, pn_row, weight,
                                          self.gbdt.classes, gb_row)
            best = max(blended, key=blended.get)
            cluster["class"] = best
            cluster["class_confidence"] = round(blended[best], 3)
            cluster["class_probs"] = {label: round(p, 4) for label, p in blended.items()}
        return clusters


class TrackLabelAggregator:
    """Temporal label fusion: one window's cluster prediction is noisy, but a
    track sees the same object every window, so averaging the predicted class
    probabilities over the track's lifetime gives a far more stable label.
    Micro-Doppler gait confirmation (tracker output) adds independent physical
    evidence: a gait-confirmed window reinforces "human" like a unit-confidence
    prediction would, scaled by gait_weight.

    Alarm policy: every track also gains a "significant" flag - the display/
    alert layer's noise filter. Detection sensitivity is untouched (everything
    is still tracked); a track is significant when it moves, walks, or holds a
    confident non-clutter/ghost label for several consecutive windows. The
    rest - terrain fragments the classifier already called clutter/ghost -
    stay available but are demoted by consumers.

      input : tracks (tracker output) + the same window's classified clusters
      output: tracks gain "class" / "class_confidence" / "significant"
              (aggregated, in place)
    """

    SUPPRESSED_CLASSES = ("clutter", "ghost")

    def __init__(self, match_radius_m=4.0, decay=0.9, gait_weight=0.75,
                 pointnet_weight=0.5, min_significant_confidence=0.5,
                 significant_windows=3, moving_speed_mps=0.7):
        self.match_radius = match_radius_m
        self.decay = decay  # older windows fade so label changes can win
        self.gait_weight = gait_weight
        # Not used here: the scheduler mirrors this onto the hybrid classifier
        # every window, which keeps the ensemble weight live-tunable through
        # the single "classifier" tuning stage.
        self.pointnet_weight = pointnet_weight
        self.min_significant_confidence = min_significant_confidence
        self.significant_windows = significant_windows
        self.moving_speed = moving_speed_mps
        self._scores = {}   # track_id -> {label: score}
        self._solid_windows = {}  # track_id -> consecutive confident-label windows

    def update(self, tracks, clusters):
        classified = [c for c in clusters if c.get("class_probs")]
        for track in tracks:
            track_id = track["track_id"]
            scores = self._scores.setdefault(track_id, {})
            nearest, nearest_distance = None, self.match_radius
            tx, ty = track["position_m"][:2]
            for cluster in classified:
                cx, cy = cluster["centroid_m"][:2]
                distance = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
                if distance <= nearest_distance:
                    nearest, nearest_distance = cluster, distance
            for label in scores:
                scores[label] *= self.decay
            if nearest is not None:
                for label, p in nearest["class_probs"].items():
                    scores[label] = scores.get(label, 0.0) + p
            if track.get("gait_confirmed"):
                scores["human"] = scores.get("human", 0.0) + self.gait_weight
            if scores:
                best = max(scores, key=scores.get)
                total = sum(scores.values())
                track["class"] = best
                track["class_confidence"] = round(scores[best] / total, 3)
            # ---- significance (alarm policy, not detection policy) --------
            solid = (track.get("class") not in self.SUPPRESSED_CLASSES
                     and track.get("class") is not None
                     and track.get("class_confidence", 0.0)
                     >= self.min_significant_confidence)
            self._solid_windows[track_id] = \
                self._solid_windows.get(track_id, 0) + 1 if solid else 0
            track["significant"] = bool(
                track.get("gait_confirmed")
                or track.get("speed_mps", 0.0) >= self.moving_speed
                or self._solid_windows[track_id] >= self.significant_windows)
        # Forget tracks the tracker dropped.
        alive = {track["track_id"] for track in tracks}
        for track_id in [t for t in self._scores if t not in alive]:
            del self._scores[track_id]
        for track_id in [t for t in self._solid_windows if t not in alive]:
            del self._solid_windows[track_id]
        return tracks
