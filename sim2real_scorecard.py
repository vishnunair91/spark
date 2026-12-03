"""Sim2real scorecard: grade the radar-built terrain map against lidar truth.

Replays the Mine bags through the real pipeline stages offline (ground filter
-> terrain map), builds a wall truth grid from the dataset's mm-accurate lidar
reference map using the SAME wall definition (cell top - ground > wall_height),
and reports:

  wall precision   radar WALL/OBSTACLE cells confirmed by lidar (3x3 tolerance)
  wall recall      lidar wall cells the radar observed and flagged
  false-safe rate  radar DRIVABLE cells that lidar says are walls (the
                   safety-critical error direction)

    python sim2real_scorecard.py --bags "D:\\...\\Mine\\Kvarntorp_Mine_*.bag" ^
        --trajectory "D:\\...\\Mine\\ground_truth\\gt_mine.csv" ^
        --lidar-map "D:\\...\\Mine\\ground_truth\\map_mine.pcd"
"""

import argparse
import glob
import time

import numpy as np

import ground_filter as gf
import terrain_map as tm
from real_data_player import Trajectory, world_frames

WALL_CATEGORIES = {tm.WALL, tm.OBSTACLE}


def load_pcd_xyz(path):
    """Minimal reader for binary PCD v0.7 with float32 x y z intensity."""
    with open(path, "rb") as f:
        fields, counts, data_start = [], 0, None
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("FIELDS"):
                fields = line.split()[1:]
            elif line.startswith("POINTS"):
                counts = int(line.split()[1])
            elif line.startswith("DATA"):
                if line.split()[1] != "binary":
                    raise ValueError("Only binary PCD supported")
                data_start = f.tell()
                break
        data = np.fromfile(f, dtype=np.float32, count=counts * len(fields))
    return data.reshape(-1, len(fields))[:, :3].astype(float)


def cell_stats(points, cell_m, band=(0.7, 2.5)):
    """(i, j) -> (ground, top, midband_count) per cell.

    midband_count is the number of lidar points between ground+band[0] and
    ground+band[1]: in an underground mine every cell has floor AND ceiling,
    so span alone calls the whole tunnel "wall". Real walls fill the heights
    in between; drivable corridor cells have a gap there."""
    cell_ij = np.floor(points[:, 0:2] / cell_m).astype(np.int64)
    keys = (cell_ij[:, 0] << 21) + cell_ij[:, 1]
    order = np.argsort(keys, kind="stable")
    z_sorted = points[order, 2]
    boundaries = np.flatnonzero(np.diff(keys[order])) + 1
    stats = {}
    start = 0
    for end in list(boundaries) + [len(keys)]:
        z = np.sort(z_sorted[start:end])
        if len(z) >= 10:
            cell = (int(cell_ij[order[start], 0]), int(cell_ij[order[start], 1]))
            ground = float(z[int(0.05 * (len(z) - 1))])
            top = float(z[int(0.95 * (len(z) - 1))])
            midband = int(np.searchsorted(z, ground + band[1])
                          - np.searchsorted(z, ground + band[0]))
            stats[cell] = (ground, top, midband)
        start = end
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags", nargs="+", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--lidar-map", required=True)
    parser.add_argument("--power-offset", type=float, default=60.0)
    parser.add_argument("--power-scale", type=float, default=30.0)
    args = parser.parse_args()
    bag_paths = sorted({p for pattern in args.bags for p in glob.glob(pattern)})

    terrain = tm.TerrainMap()
    ground = gf.GroundFilter()

    print(f"replaying {len(bag_paths)} bag(s) through ground filter + terrain map ...")
    start = time.perf_counter()
    frames = 0
    for stamp, _, _, world, doppler, power in world_frames(bag_paths, Trajectory(args.trajectory)):
        snr = (power - args.power_offset) / args.power_scale
        rows = np.column_stack([np.full(len(world), stamp), world, doppler, snr]).tolist()
        rows = ground.apply(rows)
        terrain.observe(rows)
        frames += 1
        if frames % 2000 == 0:
            print(f"  {frames} frames ...")
    snapshot = terrain.snapshot()
    print(f"replayed {frames} radar frames in {time.perf_counter() - start:.0f}s; "
          f"radar map has {len(snapshot['cells'])} classified cells")

    print("building lidar wall truth ...")
    lidar = load_pcd_xyz(args.lidar_map)
    print(f"  lidar map: {len(lidar):,} points")
    truth = cell_stats(lidar, snapshot["cell_m"])
    # Wall = substantial structure in the band above the floor (>= 50 lidar
    # points between ground+0.7 and ground+2.5 m); span alone would flag every
    # tunnel cell because of the ceiling.
    truth_wall = {cell for cell, (g, t, midband) in truth.items() if midband >= 50}
    print(f"  lidar truth: {len(truth)} cells, {len(truth_wall)} wall cells")

    cell_m = snapshot["cell_m"]
    radar_cells = {}
    for x, y, _, category in snapshot["cells"]:
        radar_cells[(round(x / cell_m - 0.5), round(y / cell_m - 0.5))] = category

    def near_wall_truth(cell):
        return any((cell[0] + di, cell[1] + dj) in truth_wall
                   for di in (-1, 0, 1) for dj in (-1, 0, 1))

    predicted_wall = {c for c, cat in radar_cells.items() if cat in WALL_CATEGORIES}
    gradable_wall = {c for c in predicted_wall if any(
        (c[0] + di, c[1] + dj) in truth for di in (-1, 0, 1) for dj in (-1, 0, 1))}
    confirmed = {c for c in gradable_wall if near_wall_truth(c)}

    observed_truth_walls = {c for c in truth_wall if c in radar_cells}
    recalled = {c for c in observed_truth_walls if radar_cells[c] in WALL_CATEGORIES
                or any(radar_cells.get((c[0] + di, c[1] + dj)) in WALL_CATEGORIES
                       for di in (-1, 0, 1) for dj in (-1, 0, 1))}

    drivable = {c for c, cat in radar_cells.items() if cat == tm.DRIVABLE and c in truth}
    false_safe = {c for c in drivable if c in truth_wall}
    # A 4 m cell in a ~8 m tunnel usually straddles the wall foot: lidar sees
    # the wall edge inside the cell while the radar put the wall next door.
    # The dangerous case is a wall with NO representation anywhere nearby.
    unrepresented = {c for c in false_safe if not any(
        radar_cells.get((c[0] + di, c[1] + dj)) in WALL_CATEGORIES
        for di in (-1, 0, 1) for dj in (-1, 0, 1))}

    print("\n================ SIM2REAL SCORECARD ================")
    if gradable_wall:
        print(f"wall precision : {len(confirmed)}/{len(gradable_wall)} "
              f"= {100 * len(confirmed) / len(gradable_wall):.1f}%  "
              "(radar WALL confirmed by lidar, 3x3 tolerance)")
    if observed_truth_walls:
        print(f"wall recall    : {len(recalled)}/{len(observed_truth_walls)} "
              f"= {100 * len(recalled) / len(observed_truth_walls):.1f}%  "
              "(lidar walls the radar observed and flagged)")
    if drivable:
        print(f"false-safe rate: {len(false_safe)}/{len(drivable)} "
              f"= {100 * len(false_safe) / len(drivable):.2f}%  "
              "(radar DRIVABLE on a lidar wall - the dangerous direction)")
        print(f"  of which unrepresented (no WALL within 1 cell): "
              f"{len(unrepresented)}/{len(drivable)} "
              f"= {100 * len(unrepresented) / len(drivable):.2f}%  "
              "(hazard truly missing from the map)")
    print(f"ground filter  : kept {ground.kept:,}, dropped "
          f"{ground.dropped_below + ground.dropped_above:,} returns")


if __name__ == "__main__":
    main()
