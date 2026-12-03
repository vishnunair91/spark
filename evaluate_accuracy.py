"""Measure clustering detection accuracy against simulator ground truth.

Listens to the cluster stream (viz_server SSE) while polling the simulator's
truth endpoint, then reports per-object detection rate and centroid error.

Run a baseline, degrade a radar via /radar-tuning, run again, and compare:
    python evaluate_accuracy.py --duration 60 --label healthy
    python evaluate_accuracy.py --duration 60 --label front_top_dead
"""

import argparse
import json
import math
import threading
import urllib.request


def truth_poller(control_url, snapshots, stop, interval=0.5):
    while not stop.wait(interval):
        try:
            with urllib.request.urlopen(f"{control_url}/view-frame", timeout=2) as resp:
                data = json.loads(resp.read())
        except OSError:
            continue
        if data:
            snapshots.append((data["frame"]["simulation_time_s"], data["objects"]))
            del snapshots[:-600]


def nearest_truth(snapshots, sim_time):
    return min(snapshots, key=lambda s: abs(s[0] - sim_time), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60.0, help="Seconds to observe")
    parser.add_argument("--gate", type=float, default=2.5, help="Match radius in metres")
    parser.add_argument("--control", default="http://127.0.0.1:9001")
    parser.add_argument("--viewer", default="http://127.0.0.1:9002")
    parser.add_argument("--label", default="run", help="Name printed with the results")
    args = parser.parse_args()

    snapshots = []
    stop = threading.Event()
    threading.Thread(target=truth_poller, args=(args.control, snapshots, stop), daemon=True).start()

    stats = {}  # object id -> {"windows": n, "detected": n, "errors": [m, ...]}
    windows = 0
    cluster_counts = []
    deadline = threading.Event()
    threading.Timer(args.duration, deadline.set).start()

    print(f"[{args.label}] observing for {args.duration:.0f}s ...")
    with urllib.request.urlopen(f"{args.viewer}/events", timeout=10) as stream:
        for raw in stream:
            if deadline.is_set():
                break
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            try:
                message = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if message.get("type") != "clusters" or not snapshots:
                continue

            clusters = [c for c in message["clusters"] if not c["is_noise"]]
            mid_time = (message["clusters"][0]["time_start_s"] + message["clusters"][0]["time_end_s"]) / 2
            truth = nearest_truth(snapshots, mid_time)
            if truth is None or abs(truth[0] - mid_time) > 2.0:
                continue  # No truth snapshot close enough to this window.
            windows += 1
            cluster_counts.append(len(clusters))

            for obj in truth[1]:
                ox, oy = obj["position_m"][0], obj["position_m"][1]
                entry = stats.setdefault(obj["id"], {"windows": 0, "detected": 0, "errors": []})
                entry["windows"] += 1
                best = None
                for cluster in clusters:
                    cx, cy = cluster["centroid_m"][0], cluster["centroid_m"][1]
                    distance = math.hypot(cx - ox, cy - oy)
                    if distance <= args.gate and (best is None or distance < best):
                        best = distance
                if best is not None:
                    entry["detected"] += 1
                    entry["errors"].append(best)

    stop.set()
    print(f"\n=== {args.label}: {windows} windows, "
          f"avg {sum(cluster_counts) / max(1, len(cluster_counts)):.1f} clusters/window ===")
    print(f"{'object':<18} {'det rate':>9} {'mean err':>9} {'windows':>8}")
    for obj_id in sorted(stats):
        entry = stats[obj_id]
        rate = entry["detected"] / entry["windows"] if entry["windows"] else 0.0
        error = sum(entry["errors"]) / len(entry["errors"]) if entry["errors"] else float("nan")
        print(f"{obj_id:<18} {rate:>8.0%} {error:>8.2f}m {entry['windows']:>8}")


if __name__ == "__main__":
    main()
