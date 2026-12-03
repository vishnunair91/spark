"""PointNet++ cluster classifier: deep learning directly on radar points.

Where the HistGradientBoosting backend sees 14 aggregate features, this model
consumes the cluster's raw point set - each point as (dx, dy, dz, v, snr),
centered on the cluster centroid - and learns shape, Doppler structure and
reflectivity jointly. Architecture is a compact PointNet++ (single-scale
grouping) sized for sparse radar clusters (5..512 points):

  SA1: farthest-point-sample 16 centroids, group radius 1.2 m (<=16 pts),
       per-group PointNet MLP 5+3 -> 32 -> 64, max-pool
  SA2: group ALL (global), MLP 64+3 -> 128 -> 256, max-pool
  head: 256 -> 128 -> dropout -> classes

Train with train_pointnet.py (same JSONL dataset as train_classifier.py);
at runtime scheduler.py --classifier models/pointnet.pt selects this backend
(falling back to the GBDT bundle if torch or the model file is unavailable).
"""

import logging

import numpy as np

LOG = logging.getLogger("pointnet_classifier")

MAX_POINTS = 128          # clusters are subsampled/padded to this count
POINT_FEATURES = 5        # dx, dy, dz, v, snr


def cluster_to_tensor(points, centroid, rng=None):
    """Cluster rows [t,x,y,z,v,snr,...] -> fixed (MAX_POINTS, 5) float32 array.

    Coordinates are centered on the cluster centroid so the network sees
    shape, not absolute position. Sparse clusters are padded by resampling
    existing points (PointNet max-pooling is invariant to duplicates)."""
    data = np.asarray(points, dtype=np.float32)
    xyz = data[:, 1:4] - np.asarray(centroid, dtype=np.float32)
    v = data[:, 4:5]
    snr = data[:, 5:6] if data.shape[1] > 5 else np.zeros_like(v)
    features = np.hstack([xyz, v, snr])
    n = len(features)
    if n >= MAX_POINTS:
        chosen = (rng or np.random.default_rng(0)).choice(n, MAX_POINTS, replace=False)
    else:
        chosen = np.concatenate([np.arange(n),
                                 (rng or np.random.default_rng(0)).choice(
                                     n, MAX_POINTS - n, replace=True)])
    return features[chosen]


def build_model(num_classes):
    """Compact PointNet++ (SSG). Imported lazily so torch stays optional."""
    import torch
    from torch import nn

    class SetAbstraction(nn.Module):
        """Farthest-point sampling + radius grouping + mini-PointNet."""

        def __init__(self, n_centroids, radius, n_neighbors, in_channels, out_channels):
            super().__init__()
            self.n_centroids = n_centroids
            self.radius = radius
            self.n_neighbors = n_neighbors
            hidden = out_channels // 2
            self.mlp = nn.Sequential(
                nn.Conv2d(in_channels + 3, hidden, 1), nn.BatchNorm2d(hidden), nn.ReLU(),
                nn.Conv2d(hidden, out_channels, 1), nn.BatchNorm2d(out_channels), nn.ReLU(),
            )

        @staticmethod
        def farthest_point_sample(xyz, n_samples):
            batch, n, _ = xyz.shape
            chosen = torch.zeros(batch, n_samples, dtype=torch.long, device=xyz.device)
            distance = torch.full((batch, n), 1e10, device=xyz.device)
            farthest = torch.zeros(batch, dtype=torch.long, device=xyz.device)
            batch_range = torch.arange(batch, device=xyz.device)
            for i in range(n_samples):
                chosen[:, i] = farthest
                center = xyz[batch_range, farthest].unsqueeze(1)
                dist = torch.sum((xyz - center) ** 2, -1)
                distance = torch.minimum(distance, dist)
                farthest = torch.max(distance, -1).indices
            return chosen

        def forward(self, xyz, features):
            batch, n, _ = xyz.shape
            idx = self.farthest_point_sample(xyz, self.n_centroids)
            batch_range = torch.arange(batch, device=xyz.device).unsqueeze(-1)
            centers = xyz[batch_range, idx]                     # (B, S, 3)
            # Radius grouping: nearest n_neighbors, masked to the radius ball.
            dists = torch.cdist(centers, xyz)                   # (B, S, N)
            group = dists.topk(self.n_neighbors, largest=False).indices
            grouped_xyz = xyz[batch_range.unsqueeze(-1), group] - centers.unsqueeze(2)
            outside = dists.gather(2, group) > self.radius
            grouped_feat = features[batch_range.unsqueeze(-1), group]
            grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
            grouped = grouped.masked_fill(outside.unsqueeze(-1), 0.0)
            out = self.mlp(grouped.permute(0, 3, 1, 2))         # (B, C, S, K)
            return centers, out.max(dim=-1).values.permute(0, 2, 1)

    class PointNet2(nn.Module):
        def __init__(self):
            super().__init__()
            self.sa1 = SetAbstraction(16, 1.2, 16, POINT_FEATURES - 3, 64)
            self.global_mlp = nn.Sequential(
                nn.Conv1d(64 + 3, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )

        def forward(self, points):                 # points: (B, MAX_POINTS, 5)
            xyz = points[..., :3]
            centers, features = self.sa1(xyz, points[..., 3:])
            merged = torch.cat([centers, features], dim=-1)     # (B, S, 3+64)
            out = self.global_mlp(merged.permute(0, 2, 1))      # (B, 256, S)
            return self.head(out.max(dim=-1).values)

    return PointNet2()


class PointNetObjectClassifier:
    """Runtime backend with the same classify() interface as ObjectClassifier."""

    def __init__(self, model_path):
        import torch
        self._torch = torch
        bundle = torch.load(model_path, map_location="cpu", weights_only=True)
        self.classes = list(bundle["classes"])
        self.model = build_model(len(self.classes))
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval()
        self._rng = np.random.default_rng(0)
        LOG.info("Loaded PointNet++ classifier (%s) from %s",
                 "/".join(self.classes), model_path)

    def classify(self, clusters, vehicle_position=None):
        real = [c for c in clusters if not c["is_noise"]]
        if not real:
            return clusters
        batch = np.stack([cluster_to_tensor(c["points"], c["centroid_m"], self._rng)
                          for c in real])
        with self._torch.no_grad():
            logits = self.model(self._torch.from_numpy(batch))
            probabilities = self._torch.softmax(logits, dim=-1).numpy()
        for cluster, row in zip(real, probabilities):
            best = int(row.argmax())
            cluster["class"] = self.classes[best]
            cluster["class_confidence"] = round(float(row[best]), 3)
            cluster["class_probs"] = {label: round(float(p), 4)
                                      for label, p in zip(self.classes, row)}
        return clusters
