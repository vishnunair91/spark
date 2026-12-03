"""Train the PointNet++ cluster classifier from logged datasets.

    python train_pointnet.py datasets\\collection\\*.jsonl [--out models/pointnet.pt]

Same JSONL input and grouped-split methodology as train_classifier.py, but
the model consumes raw cluster points (see pointnet_classifier.py) instead
of aggregate features.
"""

import argparse
import glob as globlib
import json
import pathlib
from collections import Counter

import numpy as np

from pointnet_classifier import MAX_POINTS, build_model, cluster_to_tensor
from train_classifier import half_sizes_for, stratified_group_split


def load_points(paths, half_sizes, rng):
    tensors, labels, groups = [], [], []
    relabeled = 0
    for path in paths:
        for line in open(path, encoding="utf-8"):
            sample = json.loads(line)
            if sample["kind"] != "cluster" or not sample.get("points"):
                continue
            label = sample["label"]
            if (half_sizes and sample.get("object_id")
                    and sample.get("match_distance_m") is not None
                    and sample["match_distance_m"] >
                    half_sizes.get(sample["object_id"], 1.0) + 1.0):
                label = "clutter"
                relabeled += 1
            features = sample["features"]
            tensors.append(cluster_to_tensor(sample["points"],
                                             features["centroid_m"], rng))
            labels.append(label)
            if sample.get("object_id") and label != "clutter":
                group = sample["object_id"]
            else:
                cx, cy, _ = features["centroid_m"]
                group = f"bg_{round(cx / 20)}_{round(cy / 20)}"
            groups.append(group)
    if relabeled:
        print(f"relabeled {relabeled} out-of-footprint object matches as clutter")
    return np.stack(tensors), np.asarray(labels), np.asarray(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", help="JSONL dataset files or globs")
    parser.add_argument("--out", default="models/pointnet.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from sklearn.metrics import classification_report, confusion_matrix

    paths = sorted({p for pattern in args.data for p in globlib.glob(pattern)})
    if not paths:
        raise SystemExit("no dataset files matched")
    rng = np.random.default_rng(args.seed)
    tensors, labels, groups = load_points(paths, half_sizes_for(paths), rng)
    print(f"{len(tensors)} cluster samples from {len(paths)} files:",
          dict(Counter(labels)))

    train_idx, test_idx = stratified_group_split(labels, groups,
                                                 args.test_fraction, args.seed)
    classes = sorted(set(labels[train_idx]))
    class_to_index = {c: i for i, c in enumerate(classes)}
    keep_train = np.asarray([i for i in train_idx if labels[i] in class_to_index])
    keep_test = np.asarray([i for i in test_idx if labels[i] in class_to_index])
    y_train = np.asarray([class_to_index[labels[i]] for i in keep_train])
    y_test = np.asarray([class_to_index[labels[i]] for i in keep_test])
    x_train = torch.from_numpy(tensors[keep_train])
    x_test = torch.from_numpy(tensors[keep_test])

    torch.manual_seed(args.seed)
    model = build_model(len(classes))
    # Balanced class weights: clutter dominates raw counts by an order of
    # magnitude; unweighted training would just predict clutter.
    counts = np.bincount(y_train, minlength=len(classes))
    weights = torch.tensor(len(y_train) / (len(classes) * np.maximum(counts, 1)),
                           dtype=torch.float32)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    y_train_t = torch.from_numpy(y_train)
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(x_train))
        total_loss = 0.0
        for start in range(0, len(x_train), args.batch):
            batch_idx = permutation[start:start + args.batch]
            optimizer.zero_grad()
            loss = criterion(model(x_train[batch_idx]), y_train_t[batch_idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(batch_idx)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                accuracy = float((model(x_test).argmax(-1).numpy() == y_test).mean()) \
                    if len(y_test) else float("nan")
            print(f"epoch {epoch + 1:3d}  loss {total_loss / len(x_train):.4f}  "
                  f"held-out acc {accuracy:.3f}")

    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(-1).numpy()
    print("\nHeld-out evaluation (per-class grouped split):")
    print(classification_report(y_test, predictions, target_names=classes,
                                labels=range(len(classes)), zero_division=0))
    print(confusion_matrix(y_test, predictions, labels=range(len(classes))))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Plain python types only: the runtime loads with weights_only=True.
    torch.save({"classes": [str(c) for c in classes],
                "state_dict": model.state_dict(),
                "max_points": int(MAX_POINTS)}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
