import argparse
import json
import logging
import queue
import socket
import threading
from contextlib import closing
from pathlib import Path

try:  # orjson decodes the dense detection stream ~10x faster than stdlib json
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover - orjson ships with the simulator
    _loads = json.loads

import radar_simulator as rs
from stream_reader import world_coordinates

LOG = logging.getLogger("radar")

import math

import numpy as np


def project_frame(detections, pose):
    """Vectorized world projection of one frame.

    Returns (rows, ghost_flags): rows is an (N, 6) float array with columns
    [x_m, y_m, z_m, radial_velocity_mps, signal_strength_rel, rcs_rel] and
    ghost_flags a boolean array marking debug-labeled multipath returns.
    Replaces the per-point world_coordinates() dict path: at 100 frames/s the
    per-detection python dicts dominated a whole core (measured with py-spy).
    """
    n = len(detections)
    raw = np.empty((n, 6))
    ghost = np.zeros(n, dtype=bool)
    for i, point in enumerate(detections):  # single tight extraction loop
        raw[i, 0] = point["range_m"]
        raw[i, 1] = point["azimuth_rad"]
        raw[i, 2] = point["elevation_rad"]
        raw[i, 3] = point["radial_velocity_mps"]
        raw[i, 4] = point.get("signal_strength_rel", 0.0)
        raw[i, 5] = point.get("rcs_rel", 0.0)
        if "ghost" in point:
            ghost[i] = True
    yaw = math.radians(pose["yaw_deg"])
    pitch = math.radians(pose.get("pitch_deg", 0))
    horizontal = raw[:, 0] * np.cos(raw[:, 2])
    x = horizontal * np.cos(raw[:, 1])
    y = horizontal * np.sin(raw[:, 1])
    z = raw[:, 0] * np.sin(raw[:, 2])
    forward = math.cos(pitch) * x - math.sin(pitch) * z
    px, py, pz = pose["position_m"]
    rows = np.column_stack([
        px + math.cos(yaw) * forward - math.sin(yaw) * y,
        py + math.sin(yaw) * forward + math.cos(yaw) * y,
        pz + math.sin(pitch) * x + math.cos(pitch) * z,
        raw[:, 3], raw[:, 4], raw[:, 5],
    ])
    return rows, ghost


class Radar:

    def __init__(self, max_frames=100):
        if max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        self.coordinates_queue = queue.Queue(maxsize=max_frames)
        self.dropped_frames = 0
        self.receiver_error = None
        self._receiver_thread = None

    # Receive coordinates from the simulator's TCP JSON stream using sockets.
    def Receive_Coordinates(self, host="127.0.0.1", port=9000):
        with socket.create_connection((host, port), timeout=5) as connection:
            connection.settimeout(None)
            with connection.makefile("rb") as stream:
                for line in stream:
                    frame = _loads(line)
                    frame["world_rows"], frame["ghost_flags"] = project_frame(
                        frame["detections"], frame["radar_pose"])
                    yield frame
        raise ConnectionError("Radar stream closed; check simulator logs.")

    def start_receiving(self, stop_event, host="127.0.0.1", port=9000, reconnect=False):
        if self._receiver_thread is not None:
            raise RuntimeError("Coordinate receiver has already been started")
        self._receiver_thread = threading.Thread(
            target=self._receive_to_queue, args=(stop_event, host, port, reconnect), daemon=True)
        self._receiver_thread.start()
        return self._receiver_thread

    def _enqueue_frame(self, frame):
        try:
            self.coordinates_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.coordinates_queue.get_nowait()
            except queue.Empty:
                # A consumer removed the frame after the full check.
                pass
            else:
                self.coordinates_queue.task_done()
                self.dropped_frames += 1
                if self.dropped_frames == 1:
                    LOG.warning("Coordinate queue full; dropping oldest frames")
            self.coordinates_queue.put_nowait(frame)

    def _receive_to_queue(self, stop_event, host, port, reconnect=False):
        # reconnect=True: the stream comes from an external simulator process
        # that drops slow consumers under load; retry with backoff instead of
        # stopping the whole pipeline. Attempts reset on every good frame.
        attempt = 0
        try:
            while not stop_event.is_set():
                try:
                    with closing(self.Receive_Coordinates(host, port)) as frames:
                        for frame in frames:
                            if stop_event.is_set():
                                return
                            attempt = 0
                            self._enqueue_frame(frame)
                    return  # stream generator ended without raising (mocks only)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if stop_event.is_set():
                        return
                    attempt += 1
                    if not reconnect or attempt > 30:
                        self.receiver_error = exc
                        LOG.exception("Coordinate receiver failed")
                        return
                    LOG.warning("Radar stream lost (%s); reconnect attempt %d", exc, attempt)
                    if stop_event.wait(min(5.0, 0.5 * attempt)):
                        return
        finally:
            stop_event.set()

def __main__():
    #################################
    # Launching the Mining Simulator.
    simulator, stream, control, worker = rs.launch_simulator()

    # Reading world coordinates from the simulator's TCP JSON stream using sockets.
    radar = Radar()
    receiver = None
    failed = False
    try:
        host = "127.0.0.1" if stream.server_address[0] == "0.0.0.0" else stream.server_address[0]
        receiver = radar.start_receiving(simulator.stop, host, stream.server_address[1])
        
        while not simulator.stop.is_set():
            try:
                frame = radar.coordinates_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                coordinates = frame.get("world_rows")
                if coordinates is None:
                    coordinates = []

                for coordinate in coordinates:
                    simulation_time = frame["simulation_time_s"]
                    if frame["radar_id"] == "radar_front_bottom":
                        print("Time:", simulation_time, "x:", coordinate[0], "radar_id:", frame["radar_id"])
                # Add DBSCAN processing here.
            finally:
                radar.coordinates_queue.task_done()

        failed = True
    except KeyboardInterrupt:
        LOG.info("Stopping simulator")
    finally:
        simulator.stop.set()
        worker.join()
        for server in (stream, control):
            server.shutdown()
            server.server_close()
        if receiver is not None:
            receiver.join()
    if failed:
        raise SystemExit("Simulator or coordinate receiver stopped; check the logs.")


if __name__ == "__main__":
    __main__()
