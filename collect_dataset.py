"""Dataset collection: headless simulator runs that produce labeled samples.

Generates randomized scenario variants (walkers with different gaits, moving
and parked machines, rocks, structures, optional multipath mirrors for ghost
samples), runs the REAL two-process pipeline on each (radar_simulator.py +
scheduler.py --log-dataset), auto-drives the truck through the scene, and
collects the truth-labeled JSONL that dataset_logger writes.

The output feeds both classifier backends:
  train_classifier.py  (HistGradientBoosting on aggregate features)
  train_pointnet.py    (PointNet++ on the raw per-cluster points)

Usage:
  python collect_dataset.py --variants 10 --duration 70 --out datasets/collection
"""

import argparse
import http.client
import json
import math
import random
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

PYTHON = sys.executable


def make_variant(index, rng):
    """One randomized flat-site scenario with a balanced object mix."""
    objects = []

    def spot(min_x=15, max_x=165, min_y=-45, max_y=45, clear=8.0):
        for _ in range(60):
            x = rng.uniform(min_x, max_x)
            y = rng.uniform(min_y, max_y)
            if abs(y) < 9:  # keep the driving lane clear
                continue
            if all(math.hypot(x - o["position_m"][0], y - o["position_m"][1]) > clear
                   for o in objects):
                return x, y
        raise RuntimeError("no free spot")

    # Walkers: the gait variety micro-Doppler + classifiers must generalize over.
    for n in range(rng.randint(2, 4)):
        x, y = spot()
        speed = rng.uniform(0.8, 1.7)
        heading = rng.uniform(0, 2 * math.pi)
        objects.append({
            "id": f"worker_{n}", "kind": "worker",
            "position_m": [round(x, 1), round(y, 1), 0.9],
            "size_m": [0.6, 0.6, 1.8], "reflector_count": 120,
            "velocity_mps": [round(speed * math.cos(heading), 2),
                             round(speed * math.sin(heading), 2), 0],
            "walk": {"stride_hz": round(rng.uniform(1.0, 2.0), 2),
                     "swing_deg": rng.randint(20, 40),
                     "travel_distance_m": rng.randint(6, 14)},
        })
    # One machine drives the lane, the rest park offside.
    objects.append({
        "id": "moving_truck", "kind": "haul_truck",
        "position_m": [rng.uniform(30, 60), rng.choice([-5, 5]), 3.5],
        "size_m": [11, 6, 7], "reflector_count": 260,
        "velocity_mps": [round(rng.uniform(3, 6), 1), 0, 0],
    })
    for n in range(rng.randint(1, 2)):
        x, y = spot()
        objects.append({
            "id": f"parked_truck_{n}", "kind": "haul_truck",
            "position_m": [round(x, 1), round(y, 1), 3.5],
            "size_m": [11, 6, 7], "reflector_count": 260,
            "velocity_mps": [0, 0, 0],
        })
    for n in range(rng.randint(1, 2)):
        x, y = spot()
        objects.append({
            "id": f"excavator_{n}", "kind": "excavator",
            "position_m": [round(x, 1), round(y, 1), 3.0],
            "size_m": [9, 5, 6], "reflector_count": 220,
            "velocity_mps": [0, 0, 0],
        })
    for n in range(rng.randint(2, 4)):
        x, y = spot(clear=5.0)
        s = rng.uniform(1.5, 4.0)
        objects.append({
            "id": f"rock_{n}", "kind": "rock",
            "position_m": [round(x, 1), round(y, 1), round(s / 2, 1)],
            "size_m": [round(s, 1), round(s * rng.uniform(0.6, 1.0), 1),
                       round(s * rng.uniform(0.5, 0.9), 1)],
            "reflector_count": 60,
            "velocity_mps": [0, 0, 0],
        })
    for n in range(rng.randint(1, 2)):
        x, y = spot(clear=12.0)
        objects.append({
            "id": f"structure_{n}", "kind": rng.choice(["building", "barrier"]),
            "position_m": [round(x, 1), round(y, 1), 2.0],
            "size_m": [rng.randint(4, 14), rng.randint(2, 8), 4],
            "reflector_count": 160,
            "velocity_mps": [0, 0, 0],
        })

    scenario = {
        "name": f"collect_{index:02d}",
        "seed": rng.randint(1, 10**6),
        "duration_s": 600,
        "radar": {
            "position_m": [0, 0, 4], "yaw_deg": 0, "frame_rate_hz": 20,
            "max_range_m": 150, "horizontal_fov_deg": 120, "vertical_fov_deg": 80,
            "detection_probability": 0.9,
            "return_model": {
                "reference_range_m": 50, "threshold_rel": 0.02,
                "material_strengths": {"hard": 1.0, "mud": 0.25, "rock": 1.3,
                                       "human": 0.55, "metal": 3.0},
            },
            "sensors": [
                {"radar_id": "radar_front_top", "offset_m": [0, 0, 0],
                 "yaw_deg": 0, "pitch_deg": 0, "vertical_fov_deg": 60},
                {"radar_id": "radar_left", "offset_m": [-1, 2.5, -1],
                 "yaw_deg": 90, "pitch_deg": 0},
                {"radar_id": "radar_right", "offset_m": [-1, -2.5, -1],
                 "yaw_deg": -90, "pitch_deg": 0},
            ],
        },
        "ground": {
            "height_m": 0, "x_min_m": -20, "x_max_m": 200,
            "y_min_m": -70, "y_max_m": 70, "spacing_m": 5,
            "road": {"centerline_m": [[-10, 0], [90, 0], [190, 0]], "width_m": 16,
                     "wall_height_m": 2, "wall_thickness_m": 2, "sample_spacing_m": 2.5,
                     "surface_segments": ["hard", "hard"]},
        },
        "objects": objects,
    }
    # Half the variants add a reflective wall mirror: multipath ghosts give the
    # classifiers real "ghost" training samples.
    if index % 2 == 1:
        scenario["multipath"] = {
            "ghost_probability": 0.35, "reflectivity": 0.5,
            "elevation_jitter_scale": 3.0,
            "mirrors": [{"kind": "vertical", "start_xy_m": [20, 9],
                         "end_xy_m": [150, 9], "max_distance_m": 40}],
        }
    return scenario


def wait_port(port, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def drive(duration_s):
    """Waypointless sweep: forward with a slow steering sine, reversing at the
    field end, so every sensor sees every object kind from varied aspects."""
    conn = http.client.HTTPConnection("127.0.0.1", 9001, timeout=3)
    conn.request("GET", "/scene")
    epoch = json.loads(conn.getresponse().read())["scenario_epoch"]
    start = time.time()
    while time.time() - start < duration_s:
        t = time.time() - start
        conn.request("POST", "/truck-control", body=json.dumps({
            "forward": 0.7, "turn": round(0.5 * math.sin(t / 4.0), 3),
            "scenario_epoch": epoch,
        }), headers={"Content-Type": "application/json"})
        conn.getresponse().read()
        time.sleep(0.1)
    conn.close()


def run_variant(scenario, out_path, duration_s, scenarios_dir):
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    spec_path = scenarios_dir / f"{scenario['name']}.json"
    spec_path.write_text(json.dumps(scenario, indent=2), encoding="utf-8")
    sim = subprocess.Popen([PYTHON, "radar_simulator.py", "--scenarios-dir",
                            str(scenarios_dir), "--scenario", scenario["name"]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pipe = None
    try:
        if not wait_port(9001):
            raise RuntimeError("simulator did not come up")
        pipe = subprocess.Popen([PYTHON, "scheduler.py", "--connect",
                                 "--log-dataset", str(out_path)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_port(9002):
            raise RuntimeError("pipeline did not come up")
        time.sleep(3)  # let the stream and truth polling settle
        drive(duration_s)
    finally:
        for proc in (pipe, sim):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", type=int, default=10)
    parser.add_argument("--duration", type=float, default=70.0,
                        help="Drive time per variant (seconds, realtime)")
    parser.add_argument("--out", default="datasets/collection")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios_dir = out_dir / "scenarios"
    rng = random.Random(args.seed)

    for index in range(args.variants):
        scenario = make_variant(index, rng)
        jsonl = out_dir / f"{scenario['name']}.jsonl"
        print(f"[{index + 1}/{args.variants}] {scenario['name']} "
              f"({len(scenario['objects'])} objects"
              f"{', multipath' if 'multipath' in scenario else ''}) ...", flush=True)
        run_variant(scenario, jsonl, args.duration, scenarios_dir)
        time.sleep(2)  # let ports free up

    counts = Counter()
    for jsonl in out_dir.glob("*.jsonl"):
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            if sample.get("kind") == "cluster":
                counts[sample["label"]] += 1
    print("\ncluster samples by label:")
    for label, n in counts.most_common():
        print(f"  {label:10s} {n}")


if __name__ == "__main__":
    main()
