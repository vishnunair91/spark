"""Example consumer: print frame summaries or save the original JSON stream."""

import argparse
import json
import math
import socket
import sys


def world_coordinates(point, pose):
    yaw = math.radians(pose["yaw_deg"])
    pitch = math.radians(pose.get("pitch_deg", 0))
    horizontal = point["range_m"] * math.cos(point["elevation_rad"])
    x = horizontal * math.cos(point["azimuth_rad"])
    y = horizontal * math.sin(point["azimuth_rad"])
    z = point["range_m"] * math.sin(point["elevation_rad"])
    forward = math.cos(pitch) * x - math.sin(pitch) * z
    return {
        "x_m": pose["position_m"][0] + math.cos(yaw) * forward - math.sin(yaw) * y,
        "y_m": pose["position_m"][1] + math.sin(yaw) * forward + math.cos(yaw) * y,
        "z_m": pose["position_m"][2] + math.sin(pitch) * x + math.cos(pitch) * z,
        "radial_velocity_mps": point["radial_velocity_mps"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--raw", action="store_true", help="Print full JSON frames instead of summaries")
    output.add_argument("--world", action="store_true", help="Add world-coordinate XYZ detections to JSON frames")
    args = parser.parse_args()
    try:
        with socket.create_connection((args.host, args.port), timeout=5) as connection:
            connection.settimeout(None)
            with connection.makefile("r", encoding="utf-8") as stream:
                for line in stream:
                    if args.world:
                        frame = json.loads(line)
                        frame["world_detections"] = [
                            world_coordinates(point, frame["radar_pose"]) for point in frame["detections"]]
                        print(json.dumps(frame, allow_nan=False), flush=True)
                    elif args.raw:
                        print(line, end="", flush=True)
                    else:
                        frame = json.loads(line)
                        sample = frame["detections"][:1]
                        print(f'frame={frame["frame_id"]} radar={frame["radar_id"]} '
                              f'scenario={frame["scenario"]} '
                              f't={frame["scenario_time_s"]:.2f}s '
                              f'points={len(frame["detections"])} sample={sample}', flush=True)
        parser.exit(1, "Stream closed by server; check simulator logs before reconnecting.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Stream reader failed: {exc}\n")
    except KeyboardInterrupt:
        print("Reader stopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
