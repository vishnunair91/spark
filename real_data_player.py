"""Replay real radar bags (mine-and-forest dataset) as a live radar stream.

Serves the same newline-JSON TCP protocol as radar_simulator.py, so the whole
pipeline runs on real data unchanged:

    python real_data_player.py --bags "D:\\mine_and_forest_radar_dataset\\Mine\\Kvarntorp_Mine_0.bag" ^
        --trajectory "D:\\mine_and_forest_radar_dataset\\Mine\\ground_truth\\gt_mine.csv"
    python scheduler.py --connect            (in a second terminal)

Per radar message: points are transformed sensor -> base_link (static TF from
the bag) -> world (ground-truth 6-DOF trajectory), then emitted as spherical
offsets from the radar's world position with a zero-yaw radar_pose, which the
Radar receiver converts straight back to world coordinates. Doppler passes
through unchanged; the Hugin power value (dB-like, ~65..105) is mapped to the
simulator's signal_strength_rel scale as (power - 60) / 30.

Ground truth here is the platform trajectory only - there are no object
labels, so this feeds perception validation, not classifier training.
"""

import argparse
import glob
import logging
import math
import socket
import threading
import time
from pathlib import Path

import numpy as np
import orjson
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation

LOG = logging.getLogger("real_data_player")

RADAR_TOPIC = "/hugin_raf_1/radar_data"
RADAR_FRAME = "hugin_radar"


class Trajectory:
    """6-DOF ground truth: interpolated position, orientation and velocity."""

    def __init__(self, csv_path):
        data = np.loadtxt(csv_path, delimiter=",")
        self.times = data[:, 0] + data[:, 1] * 1e-9
        self.positions = data[:, 2:5]
        self.rotations = Rotation.from_quat(data[:, 5:9])  # x, y, z, w
        self.velocities = np.gradient(self.positions, self.times, axis=0)

    def covers(self, t):
        return self.times[0] <= t <= self.times[-1]

    def sample(self, t):
        index = np.searchsorted(self.times, t)
        index = min(max(index, 1), len(self.times) - 1)
        t0, t1 = self.times[index - 1], self.times[index]
        alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        position = (1 - alpha) * self.positions[index - 1] + alpha * self.positions[index]
        rotation = self.rotations[index - 1 if alpha < 0.5 else index]
        velocity = self.velocities[index - 1 if alpha < 0.5 else index]
        return position, rotation, velocity


def radar_extrinsics(reader):
    """Static base_link -> radar transform from the bag's /tf stream."""
    tf_connections = [c for c in reader.connections if c.topic == "/tf"]
    for connection, _, raw in reader.messages(connections=tf_connections):
        message = reader.deserialize(raw, connection.msgtype)
        for tr in message.transforms:
            if tr.child_frame_id == RADAR_FRAME:
                translation = tr.transform.translation
                q = tr.transform.rotation
                return (np.array([translation.x, translation.y, translation.z]),
                        Rotation.from_quat([q.x, q.y, q.z, q.w]))
    raise RuntimeError(f"No static transform to {RADAR_FRAME} found in the bag")


def world_frames(bag_paths, trajectory):
    """Yield (stamp, platform, radar_position, world_points, doppler, power)
    for every radar message covered by the trajectory. Shared by the live
    player and the offline sim2real scorecard."""
    for bag_path in bag_paths:
        with AnyReader([Path(bag_path)]) as reader:
            base_offset, base_rotation = radar_extrinsics(reader)
            radar_connections = [c for c in reader.connections if c.topic == RADAR_TOPIC]
            skipped = 0
            for connection, _, raw in reader.messages(connections=radar_connections):
                message = reader.deserialize(raw, connection.msgtype)
                stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
                if not trajectory.covers(stamp):
                    skipped += 1
                    continue
                position, rotation, velocity = trajectory.sample(stamp)
                radar_rotation = rotation * base_rotation
                radar_position = position + rotation.apply(base_offset)
                points = np.frombuffer(message.data, dtype=np.float32).reshape(-1, 8)
                world = radar_rotation.apply(points[:, 0:3].astype(float)) + radar_position
                yield (stamp, (position, rotation, velocity), radar_position,
                       world, points[:, 7].astype(float), points[:, 6].astype(float))
            if skipped:
                LOG.warning("%s: skipped %d radar frames outside the trajectory",
                            Path(bag_path).name, skipped)


def frames(bag_paths, trajectory, power_offset, power_scale):
    """Yield (timestamp, frame_dict) for every radar message in the bags."""
    frame_id = 0
    for stamp, (position, rotation, velocity), radar_position, world, doppler_all, power \
            in world_frames(bag_paths, trajectory):
        delta = world - radar_position
        ranges = np.linalg.norm(delta, axis=1)
        valid = ranges > 0.1
        delta, ranges = delta[valid], ranges[valid]
        azimuth = np.arctan2(delta[:, 1], delta[:, 0])
        elevation = np.arcsin(np.clip(delta[:, 2] / ranges, -1, 1))
        doppler = doppler_all[valid]
        snr = (power[valid] - power_offset) / power_scale

        detections = [
            {"range_m": round(float(r), 3),
             "azimuth_rad": round(float(a), 5),
             "elevation_rad": round(float(e), 5),
             "radial_velocity_mps": round(float(d), 3),
             "signal_strength_rel": round(float(s), 3)}
            for r, a, e, d, s in zip(ranges, azimuth, elevation, doppler, snr)]
        yaw, pitch, _ = rotation.as_euler("zyx", degrees=True)
        speed = [round(float(v), 3) for v in velocity]
        frame = {
            "scenario": "kvarntorp_mine", "scenario_epoch": 1,
            "frame_id": frame_id,
            "simulation_time_s": stamp,  # rebased by play()
            "radar_id": "hugin",
            "radar_pose": {"position_m": [round(float(v), 3) for v in radar_position],
                           "yaw_deg": 0.0, "pitch_deg": 0.0,
                           "velocity_mps": speed},
            "platform_pose": {"position_m": [round(float(v), 3) for v in position],
                              "yaw_deg": round(float(yaw), 2),
                              "pitch_deg": round(float(pitch), 2),
                              "velocity_mps": speed},
            "detections": detections,
        }
        frame_id += 1
        yield stamp, frame


def play(client, bag_paths, trajectory, rate, power_offset, power_scale):
    start_stamp = None
    start_wall = time.monotonic()
    sent = 0
    for stamp, frame in frames(bag_paths, trajectory, power_offset, power_scale):
        if start_stamp is None:
            start_stamp = stamp
        frame["simulation_time_s"] = stamp - start_stamp
        if rate > 0:
            due = start_wall + (stamp - start_stamp) / rate
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        client.sendall(orjson.dumps(frame, option=orjson.OPT_APPEND_NEWLINE))
        sent += 1
        if sent % 200 == 0:
            LOG.info("streamed %d frames (t=%.1fs)", sent, frame["simulation_time_s"])
    LOG.info("playback finished after %d frames", sent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags", nargs="+", required=True,
                        help="Bag files or globs, played in the given order")
    parser.add_argument("--trajectory", required=True, help="Ground-truth csv "
                        "(seconds,nanoseconds,x,y,z,qx,qy,qz,qw)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--rate", type=float, default=1.0,
                        help="Playback speed multiplier; 0 = as fast as possible")
    parser.add_argument("--power-offset", type=float, default=60.0)
    parser.add_argument("--power-scale", type=float, default=30.0)
    args = parser.parse_args()

    bag_paths = sorted({p for pattern in args.bags for p in glob.glob(pattern)})
    if not bag_paths:
        raise SystemExit("No bag files matched")
    logging.basicConfig(level=logging.INFO)
    LOG.info("playing %d bag(s): %s", len(bag_paths), ", ".join(Path(p).name for p in bag_paths))
    trajectory = Trajectory(args.trajectory)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    LOG.info("waiting for the pipeline on %s:%d (run: python scheduler.py --connect)",
             args.host, args.port)
    while True:
        client, address = server.accept()
        LOG.info("client connected from %s", address)
        try:
            play(client, bag_paths, trajectory, args.rate,
                 args.power_offset, args.power_scale)
            client.close()
            break
        except (ConnectionResetError, ConnectionAbortedError, OSError):
            LOG.warning("client disconnected; waiting for a new connection")


if __name__ == "__main__":
    main()
