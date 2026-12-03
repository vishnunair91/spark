"""Train the baseline cluster classifier from logged datasets.

    python train_classifier.py datasets\\run_*.jsonl [--out models\\cluster_classifier.joblib]

Reads cluster samples from dataset_logger JSONL files, trains a gradient
boosted tree on the shared feature vector (object_classifier.FEATURE_NAMES)
and reports a held-out confusion matrix. The split is GROUPED by source
object / area so near-duplicate windows of the same thing never straddle the
train/test boundary (a random split would look dishonestly good).
"""

import argparse
import glob
import json
import pathlib
from collections import Counter, defaultdict

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from object_classifier import FEATURE_NAMES, feature_vector


def object_half_sizes(scenarios_dir="scenarios"):
    """id -> horizontal half-size from the scenario definitions."""
    sizes = {}
    for path in glob.glob(str(pathlib.Path(scenarios_dir) / "*.json")):
        try:
            scene = json.load(open(path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for spec in scene.get("objects", []):
            size = spec.get("size_m", [2, 2, 2])
            sizes[spec["id"]] = max(size[0], size[1]) / 2
    return sizes


def load(paths, half_sizes=None):
    vectors, labels, groups = [], [], []
    relabeled = 0
    for path in paths:
        for line in open(path, encoding="utf-8"):
            sample = json.loads(line)
            if sample["kind"] != "cluster":
                continue
            features = sample["features"]
            label = sample["label"]
            # The logger's match gate (3 m + half size) is generous enough to
            # pull nearby terrain fragments onto an object's label. Keep the
            # object label only when the centroid is inside the footprint
            # (+1 m); beyond that it is background that happens to be close.
            if (half_sizes and sample.get("object_id")
                    and sample.get("match_distance_m") is not None
                    and sample["match_distance_m"] >
                    half_sizes.get(sample["object_id"], 1.0) + 1.0):
                label = "clutter"
                relabeled += 1
            vectors.append(feature_vector(features))
            labels.append(label)
            # Group key: the truth object, or the ~20 m area for background,
            # so the same physical thing stays on one side of the split.
            if sample.get("object_id") and label != "clutter":
                group = sample["object_id"]
            else:
                cx, cy, _ = features["centroid_m"]
                group = f"bg_{round(cx / 20)}_{round(cy / 20)}"
            groups.append(group)
    if relabeled:
        print(f"relabeled {relabeled} out-of-footprint object matches as clutter")
    return np.asarray(vectors), np.asarray(labels), np.asarray(groups)


def stratified_group_split(labels, groups, test_fraction, seed, min_support=40):
    """Hold out ~test_fraction of GROUPS within every class.

    GroupShuffleSplit alone can land all of a small class's groups on one
    side (zero test support); holding out at least one group per class keeps
    every evaluable class in both splits. Classes with fewer samples than
    min_support are dropped entirely (too few to learn or evaluate)."""
    rng = np.random.default_rng(seed)
    label_counts = Counter(labels)
    dropped = {label for label, count in label_counts.items() if count < min_support}
    if dropped:
        print(f"dropping classes with <{min_support} samples: {sorted(dropped)}")
    group_label = {}
    group_members = defaultdict(list)
    for index, (label, group) in enumerate(zip(labels, groups)):
        if label in dropped:
            continue
        group_members[group].append(index)
        group_label.setdefault(group, label)  # groups are single-labeled in practice
    test_groups = set()
    by_label = defaultdict(list)
    for group, label in group_label.items():
        by_label[label].append(group)
    for label, label_groups in by_label.items():
        label_groups = sorted(label_groups)
        rng.shuffle(label_groups)
        hold_out = max(1, round(len(label_groups) * test_fraction)) if len(label_groups) > 1 else 0
        test_groups.update(label_groups[:hold_out])
        if hold_out == 0:
            print(f"warning: class {label!r} has a single group; it stays in training "
                  "(no honest test support)")
    train_idx, test_idx = [], []
    for group, members in group_members.items():
        (test_idx if group in test_groups else train_idx).extend(members)
    return np.asarray(train_idx), np.asarray(test_idx)


def half_sizes_for(paths):
    """Object footprints from the main scenarios dir PLUS any scenarios/
    directory sitting next to the dataset files (collect_dataset.py keeps the
    generated variant specs there)."""
    sizes = object_half_sizes()
    for parent in {str(pathlib.Path(p).parent / "scenarios") for p in paths}:
        sizes.update(object_half_sizes(parent))
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", help="JSONL dataset files or globs")
    parser.add_argument("--out", default="models/cluster_classifier.joblib")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = sorted({p for pattern in args.data for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit("No dataset files matched")
    vectors, labels, groups = load(paths, half_sizes_for(paths))
    print(f"{len(vectors)} cluster samples from {len(paths)} file(s), "
          f"{len(set(groups))} groups")
    for label in sorted(set(labels)):
        print(f"  {label:>10}: {int((labels == label).sum())}")

    train_idx, test_idx = stratified_group_split(labels, groups,
                                                 args.test_fraction, args.seed)

    model = HistGradientBoostingClassifier(class_weight="balanced",
                                           random_state=args.seed)
    model.fit(vectors[train_idx], labels[train_idx])

    predictions = model.predict(vectors[test_idx])
    print("\nHeld-out evaluation (per-class grouped split):")
    print(classification_report(labels[test_idx], predictions, zero_division=0))
    classes = sorted(set(labels[test_idx]) | set(predictions))
    matrix = confusion_matrix(labels[test_idx], predictions, labels=classes)
    width = max(len(c) for c in classes) + 1
    print("confusion matrix (rows=truth, cols=predicted):")
    print(" " * width + "".join(f"{c:>10}" for c in classes))
    for name, row in zip(classes, matrix):
        print(f"{name:>{width}}" + "".join(f"{v:>10}" for v in row))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES,
                 "datasets": paths}, out)
    print(f"\nmodel saved to {out}")


if __name__ == "__main__":
    main()
