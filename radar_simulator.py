"""Synchronized radar detection simulator with TCP and HTTP interfaces."""

import argparse
import copy
import json
import logging
import math
import queue
import random
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import orjson


LOG = logging.getLogger("radar")
MAX_REQUEST_BYTES = 4096
MAX_REFLECTORS = 10000
CONTROL_TIMEOUT_S = 0.5
TRUCK_SPEED_MPS = 7  # ~25 km/h: loaded haul truck pace; full-throttle (W) speed
TRUCK_ACCEL_MPS2 = 1.5  # throttle ramp: standstill to full speed in about 4.7 s
TRUCK_BRAKE_MPS2 = 2.5  # released controls or reversed throttle: full speed to standstill in ~10 m
# Steering. How fast the heading swings with the wheel at full lock is the
# smallest of three limits, so it is gentle at every speed:
TRUCK_MAX_YAW_RATE_DEG_S = 12  # the heading never swings faster than this (lower = calmer steering)
TRUCK_MIN_TURN_RADIUS_M = 8  # the tightest arc; it is what limits the swing at creeping pace
TRUCK_LATERAL_ACCEL_MPS2 = 1.5  # side force the truck takes: limits the swing at high speed (speed² / this = radius)
TRUCK_PIVOT_DEG_S = 6  # standing still with steering held, it turns on the spot this slowly (0 = it cannot)
TRUCK_STEER_S = 1.0  # the steering wheel takes this long from straight to full lock
TRUCK_STEER_RETURN_S = 0.4  # ...and this long to straighten again when released


def turn_radius(speed_mps):
    """Tightest turn while driving at that speed (steering at full lock)."""
    speed = abs(speed_mps)
    return max(TRUCK_MIN_TURN_RADIUS_M, speed * speed / TRUCK_LATERAL_ACCEL_MPS2,
               speed / math.radians(TRUCK_MAX_YAW_RATE_DEG_S))


def yaw_rate(forward_mps, steering):
    """Heading change in rad/s (positive = left) for a steering position of
    -1 (full lock right) .. 1 (full lock left) at that signed forward speed.

    Driving, the truck follows the arc of turn_radius(); backing up, the same
    wheel angle swings the heading the other way. At a standstill it turns
    on the spot at the pivot rate, which fades out as the truck picks up
    speed - by the speed at which the arc alone turns it that fast - so the
    swing does not jump when it starts to roll."""
    speed = abs(forward_mps)
    pivot = math.radians(min(TRUCK_PIVOT_DEG_S, TRUCK_MAX_YAW_RATE_DEG_S))
    fade_mps = pivot * TRUCK_MIN_TURN_RADIUS_M
    standing = pivot * max(0.0, 1 - speed / fade_mps) if fade_mps > 0 else 0.0
    return steering * (forward_mps / turn_radius(speed) + standing)
WEB_DIRECTORY = Path(__file__).parent / "web"
MATERIALS = ("hard", "mud", "rock", "human", "metal")
DEFAULT_STRENGTHS = {"hard": 1.0, "mud": 0.25, "rock": 1.3, "human": 0.55, "metal": 1.5}


def xy(value, name):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    return tuple(number(v, name) for v in value)


def material(value):
    if value not in MATERIALS:
        raise ValueError(f"material must be one of {', '.join(MATERIALS)}")
    return value


def number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def vector(value, name, minimum=None):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    return tuple(number(v, name, minimum) for v in value)


def integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return number(value, name, minimum, maximum)


def mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def check_keys(value, allowed, name):
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(unknown))}")


def measurements(position, velocity, radar_position=(0, 0, 0), yaw_deg=0,
                 radar_velocity=(0, 0, 0), pitch_deg=0):
    """Return noise-free range, angles and relative radial speed."""
    return project_measurement(position, velocity, radar_position, radar_velocity,
                               orientation_basis(yaw_deg, pitch_deg))


def orientation_basis(yaw_deg, pitch_deg):
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    return math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)


def project_measurement(position, velocity, radar_position, radar_velocity, basis):
    dx = position[0] - radar_position[0]
    dy = position[1] - radar_position[1]
    dz = position[2] - radar_position[2]
    cy, sy, cp, sp = basis
    horizontal = cy * dx + sy * dy
    x, y, z = cp * horizontal + sp * dz, -sy * dx + cy * dy, -sp * horizontal + cp * dz
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    if distance == 0:
        return None
    radial_velocity = ((velocity[0] - radar_velocity[0]) * dx
                       + (velocity[1] - radar_velocity[1]) * dy
                       + (velocity[2] - radar_velocity[2]) * dz) / distance
    return distance, math.atan2(y, x), math.atan2(z, math.hypot(x, y)), radial_velocity


def _terrain_height(ground, x, y):
    """Terrain height without the road or local damage: pit terraces only."""
    height = ground.get("height_m", 0)
    pit = ground.get("pit")
    if pit:
        cx, cy = pit["center_xy_m"]
        inward = max(0, 1 - math.hypot(x - cx, y - cy) / pit["radius_m"])
        # Continuous ramp sections alternate with level benches.
        progress = inward * pit["terraces"]
        bench = math.floor(progress)
        ramp = min(1, max(0, (progress - bench - 0.35) / 0.65))
        height -= pit["depth_m"] * (bench + ramp) / pit["terraces"]
    return height


def _depression_drop(ground, x, y):
    """Local damage (potholes/pits): carved into whatever surface is there."""
    drop = 0.0
    for depression in ground.get("depressions", []):
        cx, cy = depression["center_xy_m"]
        fraction = max(0, 1 - ((x - cx)**2 + (y - cy)**2) / depression["radius_m"]**2)
        drop += depression["depth_m"] * fraction**2
    return drop


ROAD_MAX_GRADE = 0.10   # haul roads are graded; 10% is a typical design limit
ROAD_BLEND_M = 6.0      # shoulder width over which the road blends into terrain


def road_profile(road, ground):
    """Graded elevation per centerline vertex.

    Real haul roads are cut into the terrain, not draped over bench faces:
    sample the raw terrain at each vertex, then clamp the segment grade to
    ROAD_MAX_GRADE with a forward and a backward pass."""
    vertices = road["centerline_m"]
    heights = [_terrain_height(ground, x, y) for x, y in vertices]
    for a, b, step in ((0, len(vertices) - 1, 1), (len(vertices) - 1, 0, -1)):
        for i in range(a, b, step):
            limit = ROAD_MAX_GRADE * math.dist(vertices[i], vertices[i + step])
            heights[i + step] = min(max(heights[i + step], heights[i] - limit),
                                    heights[i] + limit)
    return heights


def ground_height(ground, x, y):
    height = _terrain_height(ground, x, y)
    road = ground.get("road")
    if road:
        # Graded road corridor: the road surface follows the clamped profile
        # and blends back into the raw terrain across the shoulder.
        best = None
        profile = road_profile(road, ground)
        for i, (a, b) in enumerate(zip(road["centerline_m"], road["centerline_m"][1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = min(1, max(0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)))
            distance = math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
            if best is None or distance < best[0]:
                best = (distance, profile[i] * (1 - t) + profile[i + 1] * t)
        half_width = road["width_m"] / 2
        if best[0] <= half_width:
            height = best[1]
        elif best[0] <= half_width + ROAD_BLEND_M:
            mix = (best[0] - half_width) / ROAD_BLEND_M
            height = best[1] * (1 - mix) + height * mix
    # Potholes and pits are damage carved into the final surface (road included).
    return height - _depression_drop(ground, x, y)


def road_location(road, x, y):
    best = (math.inf, 0)
    for i, (a, b) in enumerate(zip(road["centerline_m"], road["centerline_m"][1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = min(1, max(0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)))
        distance = math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
        if distance < best[0]:
            best = distance, i
    return best


def occlude(visible, distances, azimuths, elevations,
            az_bin=math.radians(2.0), el_margin=math.radians(1.0)):
    """Radar terrain/obstacle masking: solid surfaces are opaque.

    Within each azimuth sector the reflectors are scanned outward by range
    while tracking the elevation horizon - the highest line of sight already
    blocked by a nearer surface. A return below that horizon is shadowed
    (behind a wall, machine or terrain crest); a return above it still has a
    clear line of sight, so flat ground ahead never shadows an upright object
    behind it. el_margin tolerates sampling jitter on one surface."""
    if len(visible) < 2:
        return visible
    sector = np.round(azimuths[visible] / az_bin).astype(np.int64)
    order = np.lexsort((distances[visible], sector))
    sector_sorted = sector[order]
    el_sorted = elevations[visible][order]
    # Segmented running maximum: ranks jump by 10 per sector, which dwarfs any
    # elevation (|el| <= pi/2), so the horizon resets at sector boundaries.
    rank = np.cumsum(np.r_[0, sector_sorted[1:] != sector_sorted[:-1]])
    cummax = np.maximum.accumulate(rank * 10.0 + el_sorted)
    horizon = np.r_[-np.inf, cummax[:-1]] - rank * 10.0
    keep = el_sorted >= horizon - el_margin
    return np.sort(visible[order[keep]])  # restore the original reflector order


def road_edges(road, distance):
    points = road["centerline_m"]
    normals = []
    for a, b in zip(points, points[1:]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        normals.append((-(b[1] - a[1]) / length, (b[0] - a[0]) / length))
    edges = []
    for side in (-1, 1):
        edge = []
        for i, point in enumerate(points):
            before, after = normals[max(0, i - 1)], normals[min(i, len(normals) - 1)]
            nx, ny = before[0] + after[0], before[1] + after[1]
            length = math.hypot(nx, ny)
            if length < 0.001:
                raise ValueError("Road cannot reverse direction at a vertex")
            nx, ny = nx / length, ny / length
            scale = distance / max(0.5, nx * after[0] + ny * after[1])
            edge.append((point[0] + side * nx * scale, point[1] + side * ny * scale))
        edges.append(edge)
    return edges


def walking_reflectors(offsets, size, walk, elapsed, yaw):
    height = size[2]
    groups = np.arange(len(offsets)) % 6
    normalized = offsets / np.asarray(size)
    local = np.zeros_like(offsets)
    speeds = np.zeros_like(offsets)
    phase = 2 * math.pi * walk["stride_hz"] * elapsed + walk["phase_rad"]
    amplitude = math.radians(walk["swing_deg"])
    angle = amplitude * math.sin(phase)
    rate = amplitude * 2 * math.pi * walk["stride_hz"] * math.cos(phase)
    limbs = []
    for group in range(6):
        indices = groups == group
        if group < 2:
            dimensions = (size[0] * 0.7, size[1] * 0.55, height * 0.32) if group == 0 \
                else (size[0] * 0.55, size[1] * 0.55, height * 0.17)
            local[indices] = normalized[indices] * dimensions
            local[indices, 2] += height * (0.15 if group == 0 else 0.40)
            continue
        leg = group < 4
        side = 1 if group % 2 == 0 else -1
        direction = side if leg else -side
        theta, theta_rate = direction * angle, direction * rate
        length = height * (0.44 if leg else 0.30)
        pivot = np.array([0, side * size[1] * (0.19 if leg else 0.48),
                          height * (-0.02 if leg else 0.28)])
        rest = normalized[indices] * (height * 0.08, height * 0.08, length)
        rest[:, 2] -= length / 2
        c, s = math.cos(theta), math.sin(theta)
        rotated = np.column_stack((c * rest[:, 0] + s * rest[:, 2], rest[:, 1],
                                   -s * rest[:, 0] + c * rest[:, 2]))
        local[indices] = pivot + rotated
        speeds[indices] = theta_rate * np.column_stack(
            (-s * rest[:, 0] + c * rest[:, 2], np.zeros(len(rest)),
             -c * rest[:, 0] - s * rest[:, 2]))
        limbs.append({"start_m": pivot.tolist(),
                      "end_m": (pivot + np.array([-length * s, 0, -length * c])).tolist(),
                      "radius_m": height * 0.04, "kind": "leg" if leg else "arm"})
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local @ rotation.T, speeds @ rotation.T, limbs, rotation


class Scenario:
    def __init__(self, data):
        mapping(data, "scenario")
        check_keys(data, ("name", "seed", "duration_s", "radar", "objects", "ground",
                          "multipath"), "scenario")
        self.name = data.get("name")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Scenario name must be a nonempty string")
        self.seed = integer(data.get("seed", 42), "seed", 0, 2**32 - 1)
        self.duration = number(data.get("duration_s", 30), "duration_s", 0.001)
        radar = mapping(data.get("radar", {}), "radar")
        check_keys(radar, ("position_m", "yaw_deg", "pitch_deg", "sensors", "frame_rate_hz", "min_range_m",
                           "max_range_m", "horizontal_fov_deg", "vertical_fov_deg",
                           "detection_probability", "noise", "return_model", "occlusion",
                           "max_detections_per_frame"), "radar")
        self.position = vector(radar.get("position_m", [0, 0, 1]), "radar.position_m")
        self.yaw = number(radar.get("yaw_deg", 0), "yaw_deg")
        self.pitch = number(radar.get("pitch_deg", 0), "pitch_deg", -90, 90)
        self.rate = number(radar.get("frame_rate_hz", 20), "frame_rate_hz", 0.1, 200)
        self.min_range = number(radar.get("min_range_m", 0.2), "min_range_m", 0.001)
        self.max_range = number(radar.get("max_range_m", 100), "max_range_m", self.min_range)
        self.hfov = math.radians(number(radar.get("horizontal_fov_deg", 120),
                                       "horizontal_fov_deg", 0.001, 360))
        self.vfov = math.radians(number(radar.get("vertical_fov_deg", 60),
                                       "vertical_fov_deg", 0.001, 180))
        self.probability = number(radar.get("detection_probability", 1),
                                  "detection_probability", 0, 1)
        # Physical default: radar waves do not penetrate solid surfaces.
        # occlusion=false restores the idealized see-through behavior for
        # analytic tests and debugging.
        self.occlusion = radar.get("occlusion", True)
        if not isinstance(self.occlusion, bool):
            raise ValueError("radar.occlusion must be true or false")
        # Target-list budget: a real radar DSP emits a bounded number of
        # detections per scan, not every illuminated surface sample. The budget
        # is shared evenly among everything that passed detection (see
        # generate()). None = unlimited (analytic default).
        self.max_detections = None
        if radar.get("max_detections_per_frame") is not None:
            self.max_detections = integer(radar["max_detections_per_frame"],
                                          "max_detections_per_frame", 1, 100000)
        noise = mapping(radar.get("noise", {}), "noise")
        check_keys(noise, ("range_std_m", "azimuth_std_deg", "elevation_std_deg",
                          "radial_velocity_std_mps"), "noise")
        self.noise = (
            number(noise.get("range_std_m", 0.05), "range_std_m", 0),
            math.radians(number(noise.get("azimuth_std_deg", 0.2), "azimuth_std_deg", 0)),
            math.radians(number(noise.get("elevation_std_deg", 0.2), "elevation_std_deg", 0)),
            number(noise.get("radial_velocity_std_mps", 0.05), "radial_velocity_std_mps", 0),
        )
        self.return_model = None
        if "return_model" in radar:
            model = mapping(radar["return_model"], "return_model")
            check_keys(model, ("reference_range_m", "threshold_rel", "material_strengths"), "return_model")
            strengths = mapping(model.get("material_strengths", {}), "material_strengths")
            check_keys(strengths, MATERIALS, "material_strengths")
            self.return_model = {
                "reference_range_m": number(model.get("reference_range_m", 50), "reference_range_m", 0.1),
                "threshold_rel": number(model.get("threshold_rel", 0.02), "threshold_rel", 0, 10),
                "material_strengths": {key: number(strengths.get(key, value), key, 0, 10)
                                       for key, value in DEFAULT_STRENGTHS.items()},
            }
        sensors = radar.get("sensors", [{"radar_id": "radar_01"}])
        if not isinstance(sensors, list) or not 1 <= len(sensors) <= 5:
            raise ValueError("radar.sensors must contain 1..5 sensor mounts")
        self.sensors = []
        sensor_ids = set()
        for sensor in sensors:
            mapping(sensor, "sensor")
            check_keys(sensor, ("radar_id", "offset_m", "yaw_deg", "pitch_deg",
                                "min_range_m", "max_range_m", "horizontal_fov_deg",
                                "vertical_fov_deg"), "sensor")
            sensor_id = sensor.get("radar_id")
            if not isinstance(sensor_id, str) or not sensor_id or sensor_id in sensor_ids:
                raise ValueError("Each sensor needs a unique nonempty radar_id")
            sensor_ids.add(sensor_id)
            minimum = number(sensor.get("min_range_m", self.min_range), "sensor.min_range_m", 0.001)
            self.sensors.append({
                "radar_id": sensor_id,
                "offset_m": vector(sensor.get("offset_m", [0, 0, 0]), "sensor.offset_m"),
                "yaw_deg": number(sensor.get("yaw_deg", 0), "sensor.yaw_deg"),
                "pitch_deg": number(sensor.get("pitch_deg", self.pitch), "sensor.pitch_deg", -90, 90),
                "min_range_m": minimum,
                "max_range_m": number(sensor.get("max_range_m", self.max_range),
                                      "sensor.max_range_m", minimum),
                "horizontal_fov_deg": number(sensor.get("horizontal_fov_deg", math.degrees(self.hfov)),
                                              "sensor.horizontal_fov_deg", 0.001, 360),
                "vertical_fov_deg": number(sensor.get("vertical_fov_deg", math.degrees(self.vfov)),
                                            "sensor.vertical_fov_deg", 0.001, 180),
            })
        rng = random.Random(self.seed)
        self.objects = []
        objects = data.get("objects", [])
        if not isinstance(objects, list):
            raise ValueError("objects must be an array")
        objects = list(objects)
        ids = set()
        reflector_count = 0
        for obj in objects:
            mapping(obj, "object")
            check_keys(obj, ("id", "position_m", "velocity_mps", "acceleration_mps2",
                             "size_m", "reflector_count", "kind", "material", "walk"), "object")
            if obj.get("kind", "box") not in (
                    "box", "haul_truck", "excavator", "rock", "barrier", "building", "worker"):
                raise ValueError("Unknown object kind")
            object_id = obj.get("id")
            if not isinstance(object_id, str) or not object_id or object_id in ids:
                raise ValueError("Each object needs a unique nonempty string id")
            ids.add(object_id)
            position = vector(obj.get("position_m"), f"{object_id}.position_m")
            velocity = vector(obj.get("velocity_mps", [0, 0, 0]), f"{object_id}.velocity_mps")
            acceleration = vector(obj.get("acceleration_mps2", [0, 0, 0]),
                                  f"{object_id}.acceleration_mps2")
            size = vector(obj.get("size_m", [1, 1, 1]), f"{object_id}.size_m", 0.001)
            if "walk" in obj:
                if obj.get("kind") != "worker" or any(acceleration) or velocity[2] != 0:
                    raise ValueError("walk requires a worker with zero acceleration and planar velocity")
                walk = mapping(obj["walk"], "walk")
                check_keys(walk, ("stride_hz", "swing_deg", "phase_rad", "travel_distance_m"), "walk")
                obj = {**obj, "walk": {
                    "stride_hz": number(walk.get("stride_hz", 1.4), "stride_hz", 0.1, 5),
                    "swing_deg": number(walk.get("swing_deg", 30), "swing_deg", 0, 60),
                    "phase_rad": number(walk.get("phase_rad", 0), "phase_rad"),
                    "travel_distance_m": number(walk.get("travel_distance_m", 8),
                                                 "travel_distance_m", 0.1, 100),
                }}
                objects[len(self.objects)] = obj
            count = integer(obj.get("reflector_count", 40), "reflector_count", 1, MAX_REFLECTORS)
            reflector_count += count
            if reflector_count > MAX_REFLECTORS:
                raise ValueError(f"A scenario supports at most {MAX_REFLECTORS} reflectors")
            offsets = []
            for _ in range(count):
                offset = [rng.uniform(-s / 2, s / 2) for s in size]
                axis = rng.randrange(3)
                offset[axis] = rng.choice((-1, 1)) * size[axis] / 2
                offsets.append(tuple(offset))
            self.objects.append((object_id, position, velocity, acceleration, offsets))
        self.object_point_count = sum(len(obj[4]) for obj in self.objects)
        self.multipath = None
        if "multipath" in data:
            multipath = mapping(data["multipath"], "multipath")
            check_keys(multipath, ("ghost_probability", "reflectivity",
                                   "elevation_jitter_scale", "ghost_materials", "mirrors"), "multipath")
            ghost_materials = multipath.get("ghost_materials", ["hard", "rock", "metal"])
            if not isinstance(ghost_materials, list) or not ghost_materials:
                raise ValueError("ghost_materials must be a nonempty array of material names")
            mirrors = multipath.get("mirrors")
            if not isinstance(mirrors, list) or not 1 <= len(mirrors) <= 8:
                raise ValueError("multipath.mirrors must contain 1..8 entries")
            parsed = []
            for mirror in mirrors:
                mapping(mirror, "mirror")
                kind = mirror.get("kind")
                if kind == "horizontal":
                    check_keys(mirror, ("kind", "center_xy_m", "radius_m", "z_m",
                                        "surface_suppression"), "mirror")
                    parsed.append({
                        "kind": "horizontal",
                        "center_xy_m": xy(mirror.get("center_xy_m"), "mirror.center_xy_m"),
                        "radius_m": number(mirror.get("radius_m"), "mirror.radius_m", 0.1, 200),
                        "z_m": number(mirror.get("z_m"), "mirror.z_m"),
                        # Fraction of direct ground returns the smooth surface deflects
                        # away from the radar, carving a pit-like hole in the clutter.
                        "surface_suppression": number(mirror.get("surface_suppression", 0),
                                                      "mirror.surface_suppression", 0, 1),
                    })
                elif kind == "vertical":
                    check_keys(mirror, ("kind", "start_xy_m", "end_xy_m", "max_distance_m"), "mirror")
                    start = xy(mirror.get("start_xy_m"), "mirror.start_xy_m")
                    end = xy(mirror.get("end_xy_m"), "mirror.end_xy_m")
                    if math.dist(start, end) < 0.1:
                        raise ValueError("mirror start and end points must be distinct")
                    parsed.append({
                        "kind": "vertical", "start_xy_m": start, "end_xy_m": end,
                        "max_distance_m": number(mirror.get("max_distance_m", 30),
                                                 "mirror.max_distance_m", 1, 200),
                    })
                else:
                    raise ValueError("mirror.kind must be 'horizontal' or 'vertical'")
            self.multipath = {
                "ghost_probability": number(multipath.get("ghost_probability", 0.35),
                                            "ghost_probability", 0, 1),
                "reflectivity": number(multipath.get("reflectivity", 0.4), "reflectivity", 0, 1),
                "elevation_jitter_scale": number(multipath.get("elevation_jitter_scale", 3),
                                                 "elevation_jitter_scale", 1, 10),
                # Only strong reflectors spawn visible ghosts; weak targets (humans,
                # mud) do not produce meaningful multipath returns.
                "ghost_materials": [material(value) for value in ghost_materials],
                "mirrors": parsed,
            }
        self.ground = []
        self.ground_spec = {}
        if "ground" in data:
            ground = mapping(data["ground"], "ground")
            check_keys(ground, ("x_min_m", "x_max_m", "y_min_m", "y_max_m",
                                "height_m", "spacing_m", "pit", "depressions", "road", "material"), "ground")
            x_min = number(ground.get("x_min_m", 1), "x_min_m")
            x_max = number(ground.get("x_max_m", 40), "x_max_m", x_min)
            y_min = number(ground.get("y_min_m", -15), "y_min_m")
            y_max = number(ground.get("y_max_m", 15), "y_max_m", y_min)
            spacing = number(ground.get("spacing_m", 2), "spacing_m", 0.001)
            height = number(ground.get("height_m", 0), "height_m")
            self.ground_spec = {"x_min_m": x_min, "x_max_m": x_max, "y_min_m": y_min,
                                "y_max_m": y_max, "spacing_m": spacing, "height_m": height}
            self.ground_spec["material"] = material(ground.get("material", "hard"))
            if "pit" in ground:
                pit = mapping(ground["pit"], "pit")
                check_keys(pit, ("center_xy_m", "radius_m", "depth_m", "terraces"), "pit")
                center = pit.get("center_xy_m")
                if not isinstance(center, list) or len(center) != 2:
                    raise ValueError("pit.center_xy_m must contain two numbers")
                center = [number(v, "pit.center_xy_m") for v in center]
                self.ground_spec["pit"] = {
                    "center_xy_m": center,
                    "radius_m": number(pit.get("radius_m"), "pit.radius_m", 0.001),
                    "depth_m": number(pit.get("depth_m"), "pit.depth_m", 0),
                    "terraces": integer(pit.get("terraces", 4), "pit.terraces", 1, 20),
                }
            depressions = ground.get("depressions", [])
            if not isinstance(depressions, list) or len(depressions) > 20:
                raise ValueError("depressions must be an array of at most 20 entries")
            self.ground_spec["depressions"] = []
            for depression in depressions:
                mapping(depression, "depression")
                check_keys(depression, ("center_xy_m", "radius_m", "depth_m", "spacing_m"), "depression")
                self.ground_spec["depressions"].append({
                    "center_xy_m": xy(depression.get("center_xy_m"), "depression.center_xy_m"),
                    "radius_m": number(depression.get("radius_m"), "depression.radius_m", 0.1, 30),
                    "depth_m": number(depression.get("depth_m"), "depression.depth_m", 0, 20),
                    "spacing_m": number(depression.get("spacing_m", 0.5), "depression.spacing_m", 0.1, 5),
                })
            if "road" in ground:
                road = mapping(ground["road"], "road")
                check_keys(road, ("centerline_m", "width_m", "wall_height_m", "wall_thickness_m",
                                 "sample_spacing_m", "surface_segments", "wall_sides"), "road")
                line = road.get("centerline_m")
                if not isinstance(line, list) or not 2 <= len(line) <= 32:
                    raise ValueError("road.centerline_m must contain 2..32 points")
                line = [xy(point, "road.centerline_m") for point in line]
                if any(math.dist(a, b) < 0.1 for a, b in zip(line, line[1:])):
                    raise ValueError("Road vertices must be distinct")
                surfaces = road.get("surface_segments", ["hard"] * (len(line) - 1))
                if not isinstance(surfaces, list) or len(surfaces) != len(line) - 1:
                    raise ValueError("surface_segments must specify each road segment")
                wall_sides = road.get("wall_sides", ["left", "right"])
                if (not isinstance(wall_sides, list)
                        or any(side not in ("left", "right") for side in wall_sides)):
                    raise ValueError("road.wall_sides must be a list of 'left'/'right'")
                self.ground_spec["road"] = {
                    "centerline_m": line,
                    "surface_segments": [material(value) for value in surfaces],
                    "width_m": number(road.get("width_m", 12), "road.width_m", 1, 40),
                    "wall_height_m": number(road.get("wall_height_m", 8), "wall_height_m", 0, 30),
                    "wall_thickness_m": number(road.get("wall_thickness_m", 3), "wall_thickness_m", 0.1, 20),
                    "sample_spacing_m": number(road.get("sample_spacing_m", 2), "sample_spacing_m", 0.5, 5),
                    "wall_sides": sorted(set(wall_sides)),
                }
            nx = math.floor((x_max - x_min) / spacing) + 1
            ny = math.floor((y_max - y_min) / spacing) + 1
            if reflector_count + nx * ny > MAX_REFLECTORS:
                raise ValueError(f"A scenario supports at most {MAX_REFLECTORS} reflectors")
            self.ground = [(x_min + i * spacing, y_min + j * spacing,
                            ground_height(self.ground_spec, x_min + i * spacing, y_min + j * spacing))
                           for i in range(nx) for j in range(ny)]
        self.object_specs = [
            {"id": obj[0], "size_m": vector(source.get("size_m", [1, 1, 1]), "size_m"),
             "kind": source.get("kind", "box"), "walk": source.get("walk"),
             "material": material(source.get("material", "human" if source.get("kind") == "worker"
                                             else "rock" if source.get("kind") == "rock" else "metal"))}
            for obj, source in zip(self.objects, objects)]
        self.surface_materials = []
        self.add_local_surfaces(reflector_count)
        for x, y, _ in self.ground:
            surface = self.ground_spec.get("material", "hard")
            road = self.ground_spec.get("road")
            if road:
                distance, segment = road_location(road, x, y)
                if distance <= road["width_m"] / 2 + 0.001:
                    surface = road["surface_segments"][segment]
            self.surface_materials.append(MATERIALS.index(surface))
        self.offset_arrays = [np.asarray(obj[4], dtype=float) for obj in self.objects]
        self.ground_array = np.asarray(self.ground, dtype=float).reshape(-1, 3)
        self.ground_velocities = np.zeros_like(self.ground_array)

    def add_local_surfaces(self, object_count):
        self.wall_points = []
        limit = MAX_REFLECTORS - object_count

        def add_ground(x, y):
            if len(self.ground) + len(self.wall_points) >= limit:
                raise ValueError(f"A scenario supports at most {MAX_REFLECTORS} reflectors")
            self.ground.append((x, y, ground_height(self.ground_spec, x, y)))

        for pit in self.ground_spec.get("depressions", []):
            cx, cy = pit["center_xy_m"]
            count = math.ceil(2 * pit["radius_m"] / pit["spacing_m"])
            for i in range(count + 1):
                for j in range(count + 1):
                    x = cx - pit["radius_m"] + i * 2 * pit["radius_m"] / count
                    y = cy - pit["radius_m"] + j * 2 * pit["radius_m"] / count
                    if math.hypot(x - cx, y - cy) <= pit["radius_m"]:
                        add_ground(x, y)
        road = self.ground_spec.get("road")
        if not road:
            return
        inner = road_edges(road, road["width_m"] / 2)
        outer = road_edges(road, road["width_m"] / 2 + road["wall_thickness_m"])
        spacing = road["sample_spacing_m"]
        for i, (a, b) in enumerate(zip(road["centerline_m"], road["centerline_m"][1:])):
            count = math.ceil(math.dist(a, b) / spacing)
            across = math.ceil(road["width_m"] / spacing)
            heights = max(1, math.ceil(road["wall_height_m"] / spacing))
            for step in range(count + 1):
                t = step / count
                left = np.array(inner[1][i]) * (1 - t) + np.array(inner[1][i + 1]) * t
                right = np.array(inner[0][i]) * (1 - t) + np.array(inner[0][i + 1]) * t
                for lateral in range(across + 1):
                    point = left * (1 - lateral / across) + right * lateral / across
                    add_ground(*point)
                for side in range(2):
                    # Edge index 0 is the right of the travel direction, 1 the
                    # left; a side without a berm is an open drop (EDGE hazard).
                    if ("right" if side == 0 else "left") not in road.get(
                            "wall_sides", ["left", "right"]):
                        continue
                    edge = np.array(inner[side][i]) * (1 - t) + np.array(inner[side][i + 1]) * t
                    far = np.array(outer[side][i]) * (1 - t) + np.array(outer[side][i + 1]) * t
                    base = ground_height(self.ground_spec, *edge)
                    for vertical in range(heights + 1):
                        if len(self.ground) + len(self.wall_points) >= limit:
                            raise ValueError(f"A scenario supports at most {MAX_REFLECTORS} reflectors")
                        self.wall_points.append((*edge, base + vertical / heights * road["wall_height_m"]))
                    if len(self.ground) + len(self.wall_points) >= limit:
                        raise ValueError(f"A scenario supports at most {MAX_REFLECTORS} reflectors")
                    self.wall_points.append((*far, base + road["wall_height_m"]))
        self.wall_array = np.asarray(self.wall_points, dtype=float).reshape(-1, 3)

    def world_reflectors(self, elapsed):
        points, velocities, materials = [], [], []
        truth = []
        for obj, offsets, spec in zip(self.objects, self.offset_arrays, self.object_specs):
            object_id, origin, velocity, acceleration, _ = obj
            position = tuple(origin[i] + velocity[i] * elapsed
                             + 0.5 * acceleration[i] * elapsed**2 for i in range(3))
            speed = tuple(velocity[i] + acceleration[i] * elapsed for i in range(3))
            record = {"id": object_id, "position_m": position, "velocity_mps": speed}
            walk = spec["walk"]
            if walk:
                magnitude = math.hypot(*velocity[:2])
                if magnitude:
                    progress = elapsed * magnitude / walk["travel_distance_m"] % 2
                    direction = 1 if progress < 1 else -1
                    distance = (progress if progress < 1 else 2 - progress) * walk["travel_distance_m"]
                    position = (origin[0] + velocity[0] / magnitude * distance,
                                origin[1] + velocity[1] / magnitude * distance, origin[2])
                    speed = (velocity[0] * direction, velocity[1] * direction, velocity[2])
                yaw = math.atan2(speed[1], speed[0]) if magnitude else 0
                local, limb_speed, limbs, rotation = walking_reflectors(offsets, spec["size_m"], walk, elapsed, yaw)
                points.append(local + position)
                velocities.append(limb_speed + speed)
                record.update(position_m=position, velocity_mps=speed, body_yaw_deg=math.degrees(yaw))
                record["limbs"] = [{**limb,
                                    "start_m": (rotation @ limb["start_m"] + position).tolist(),
                                    "end_m": (rotation @ limb["end_m"] + position).tolist()} for limb in limbs]
            else:
                points.append(offsets + position)
                velocities.append(np.broadcast_to(speed, offsets.shape))
            truth.append(record)
            materials.append(np.full(len(offsets), MATERIALS.index(spec["material"]), dtype=np.int8))
        points.append(self.ground_array)
        velocities.append(self.ground_velocities)
        materials.append(np.asarray(self.surface_materials, dtype=np.int8))
        if self.wall_points:
            points.append(self.wall_array)
            velocities.append(np.zeros_like(self.wall_array))
            materials.append(np.full(len(self.wall_array), MATERIALS.index("rock"), dtype=np.int8))
        return np.concatenate(points), np.concatenate(velocities), truth, np.concatenate(materials)

    def generate(self, elapsed, rng, radar_position=None, radar_yaw=None,
                 radar_velocity=(0, 0, 0), sensor=None, radar_pitch=None, world=None,
                 ghost_probability=None):
        radar_position = self.position if radar_position is None else radar_position
        radar_yaw = self.yaw if radar_yaw is None else radar_yaw
        radar_pitch = self.pitch if radar_pitch is None else radar_pitch
        cy, sy, cp, sp = orientation_basis(radar_yaw, radar_pitch)
        minimum, maximum, hfov, vfov = (
            self.min_range, self.max_range, self.hfov / 2, self.vfov / 2) if sensor is None else (
            sensor["min_range_m"], sensor["max_range_m"],
            math.radians(sensor["horizontal_fov_deg"]) / 2,
            math.radians(sensor["vertical_fov_deg"]) / 2)
        points, velocities, truth, materials = self.world_reflectors(elapsed) if world is None else world
        if not np.isfinite(points).all() or not np.isfinite(velocities).all():
            raise ValueError("Simulated reflection positions and velocities must remain finite")
        relative = points - radar_position
        distances = np.linalg.norm(relative, axis=1)
        horizontal = cy * relative[:, 0] + sy * relative[:, 1]
        x = cp * horizontal + sp * relative[:, 2]
        y = -sy * relative[:, 0] + cy * relative[:, 1]
        z = -sp * horizontal + cp * relative[:, 2]
        azimuths, elevations = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
        visible = np.flatnonzero(
            (distances >= minimum) & (distances <= maximum)
            & (np.abs(azimuths) <= hfov) & (np.abs(elevations) <= vfov))
        # Radar waves do not penetrate solid surfaces: whatever lies behind the
        # first surface in a viewing direction is shadowed. Applied before the
        # return-model threshold and detection sampling, so even a weak or
        # unsampled near surface still blocks everything behind it.
        if self.occlusion:
            visible = occlude(visible, distances, azimuths, elevations)
        probability = self.probability if sensor is None else sensor.get("detection_probability", self.probability)
        strengths = None
        if self.return_model:
            gains = self.return_model["material_strengths"] if sensor is None else sensor.get(
                "material_strengths", self.return_model["material_strengths"])
            gain_array = np.array([gains[key] for key in MATERIALS])
            strengths = gain_array[materials] / (1 + (distances / self.return_model["reference_range_m"])**4)
            threshold = self.return_model["threshold_rel"] if sensor is None else sensor.get(
                "threshold_rel", self.return_model["threshold_rel"])
            visible = visible[(strengths[visible] > 0) & (strengths[visible] >= threshold)]
        detected = visible[rng.random(len(visible)) < probability]
        if self.multipath and len(detected):
            detected = self._suppress_specular_ground(detected, points, rng)
        # Target-list budget, shared evenly among every return that passed
        # detection. A real detector thresholds each cell against its own
        # surroundings, so strong nearby terrain does not displace a weak
        # distant target; keeping only the globally strongest returns did
        # exactly that (a person 80 m out got none of a saturated budget).
        cap = self.max_detections if sensor is None else sensor.get(
            "max_detections_per_frame", self.max_detections)
        if cap and len(detected) > cap:
            detected = np.sort(rng.choice(detected, cap, replace=False))
        speeds = np.sum((velocities[detected] - radar_velocity) * relative[detected], axis=1) \
            / distances[detected]
        values = np.column_stack((distances[detected], azimuths[detected], elevations[detected], speeds))
        noise = np.asarray(self.noise) * (1 if sensor is None else sensor.get("noise_scale", 1))
        values += rng.normal(0, noise, size=values.shape)
        if not np.isfinite(values).all():
            raise ValueError("Generated radar measurements must remain finite")
        # Reject nonphysical noisy samples instead of clamping them to a boundary.
        physical = (values[:, 0] > 0) & (np.abs(values[:, 2]) <= math.pi / 2)
        values = values[physical]
        values[:, 1] = (values[:, 1] + math.pi) % (2 * math.pi) - math.pi
        records = [{"range_m": row[0], "azimuth_rad": row[1], "elevation_rad": row[2],
                    "radial_velocity_mps": row[3]} for row in values.tolist()]
        if strengths is not None:
            # RCS: the range-compensated cross-section a real radar derives by
            # inverting the radar equation - here simply the material gain.
            rcs = gain_array[materials[detected]][physical]
            for record, strength, cross_section in zip(
                    records, strengths[detected][physical].tolist(), rcs.tolist()):
                record["signal_strength_rel"] = strength
                record["rcs_rel"] = cross_section
        if self.multipath:
            effective = self.multipath["ghost_probability"] if ghost_probability is None \
                else ghost_probability
            wall_count = len(self.wall_points)
            if effective > 0 and (self.object_point_count or wall_count):
                # Ghost sources: object reflectors plus road-wall/berm points.
                n_obj = self.object_point_count
                source_points = points[:n_obj]
                source_velocities = velocities[:n_obj]
                source_materials = materials[:n_obj]
                if wall_count:
                    source_points = np.concatenate((source_points, points[-wall_count:]))
                    source_velocities = np.concatenate((source_velocities, velocities[-wall_count:]))
                    source_materials = np.concatenate((source_materials, materials[-wall_count:]))
                allowed = np.isin(source_materials, [MATERIALS.index(name) for name
                                                     in self.multipath["ghost_materials"]])
                if allowed.any():
                    records.extend(self._ghost_records(
                        source_points[allowed], source_velocities[allowed],
                        source_materials[allowed], rng, radar_position, radar_velocity,
                        (cy, sy, cp, sp), minimum, maximum, hfov, vfov, probability, noise,
                        sensor, effective))
        return records, truth

    def _suppress_specular_ground(self, detected, points, rng):
        """Smooth reflective patches (water, wet road) deflect energy away from the
        radar, so direct ground returns inside them mostly vanish - carving a
        pit-like hole in the clutter map even though the surface is intact."""
        ground_lo = self.object_point_count
        ground_hi = ground_lo + len(self.ground)
        in_ground = (detected >= ground_lo) & (detected < ground_hi)
        if not in_ground.any():
            return detected
        keep = np.ones(len(detected), dtype=bool)
        for mirror in self.multipath["mirrors"]:
            if mirror["kind"] != "horizontal" or not mirror["surface_suppression"]:
                continue
            mx, my = mirror["center_xy_m"]
            inside = in_ground & (np.hypot(points[detected, 0] - mx,
                                           points[detected, 1] - my) <= mirror["radius_m"])
            keep &= ~(inside & (rng.random(len(detected)) < mirror["surface_suppression"]))
        return detected[keep]

    def _ghost_records(self, obj_points, obj_velocities, obj_materials, rng,
                       radar_position, radar_velocity, basis, minimum, maximum,
                       hfov, vfov, probability, noise, sensor, ghost_probability):
        """Specular multipath: objects mirrored across flat surfaces appear as weak,
        flickering ghost detections with physically mirrored velocities."""
        multipath = self.multipath
        sources = []
        for mirror in multipath["mirrors"]:
            if mirror["kind"] == "horizontal":
                mx, my = mirror["center_xy_m"]
                near = ((np.hypot(obj_points[:, 0] - mx, obj_points[:, 1] - my)
                         <= mirror["radius_m"] + 20)
                        & (obj_points[:, 2] > mirror["z_m"]))
                if not near.any():
                    continue
                mirrored = obj_points[near].copy()
                mirrored[:, 2] = 2 * mirror["z_m"] - mirrored[:, 2]
                velocity = obj_velocities[near].copy()
                velocity[:, 2] = -velocity[:, 2]
            else:
                ax, ay = mirror["start_xy_m"]
                bx, by = mirror["end_xy_m"]
                dx, dy = bx - ax, by - ay
                length = math.hypot(dx, dy)
                nx, ny = -dy / length, dx / length
                rel_x, rel_y = obj_points[:, 0] - ax, obj_points[:, 1] - ay
                offset = rel_x * nx + rel_y * ny
                along = (rel_x * dx + rel_y * dy) / length
                near = ((np.abs(offset) <= mirror["max_distance_m"]) & (np.abs(offset) > 0.5)
                        & (along >= -5) & (along <= length + 5))
                if not near.any():
                    continue
                mirrored = obj_points[near].copy()
                mirrored[:, 0] -= 2 * offset[near] * nx
                mirrored[:, 1] -= 2 * offset[near] * ny
                velocity = obj_velocities[near].copy()
                normal_speed = velocity[:, 0] * nx + velocity[:, 1] * ny
                velocity[:, 0] -= 2 * normal_speed * nx
                velocity[:, 1] -= 2 * normal_speed * ny
            sources.append((mirrored, velocity, obj_materials[near]))
        if not sources:
            return []
        g_points = np.concatenate([s[0] for s in sources])
        g_velocities = np.concatenate([s[1] for s in sources])
        g_materials = np.concatenate([s[2] for s in sources])
        cy, sy, cp, sp = basis
        relative = g_points - radar_position
        distances = np.linalg.norm(relative, axis=1)
        horizontal = cy * relative[:, 0] + sy * relative[:, 1]
        x = cp * horizontal + sp * relative[:, 2]
        y = -sy * relative[:, 0] + cy * relative[:, 1]
        z = -sp * horizontal + cp * relative[:, 2]
        azimuths, elevations = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
        visible = np.flatnonzero(
            (distances >= minimum) & (distances <= maximum)
            & (np.abs(azimuths) <= hfov) & (np.abs(elevations) <= vfov))
        strengths = None
        if self.return_model:
            gains = self.return_model["material_strengths"] if sensor is None else sensor.get(
                "material_strengths", self.return_model["material_strengths"])
            gain_array = np.array([gains[key] for key in MATERIALS])
            strengths = multipath["reflectivity"] * gain_array[g_materials] / (
                1 + (distances / self.return_model["reference_range_m"])**4)
            threshold = self.return_model["threshold_rel"] if sensor is None else sensor.get(
                "threshold_rel", self.return_model["threshold_rel"])
            visible = visible[(strengths[visible] > 0) & (strengths[visible] >= threshold)]
        detected = visible[rng.random(len(visible)) < probability * ghost_probability]
        if not len(detected):
            return []
        speeds = np.sum((g_velocities[detected] - radar_velocity) * relative[detected], axis=1) \
            / distances[detected]
        values = np.column_stack((distances[detected], azimuths[detected],
                                  elevations[detected], speeds))
        # Ghosts jitter more in elevation than direct returns.
        ghost_noise = np.asarray(noise) * (1, 1, multipath["elevation_jitter_scale"], 1)
        values += rng.normal(0, ghost_noise, size=values.shape)
        physical = (values[:, 0] > 0) & (np.abs(values[:, 2]) <= math.pi / 2)
        values = values[physical]
        values[:, 1] = (values[:, 1] + math.pi) % (2 * math.pi) - math.pi
        records = [{"range_m": row[0], "azimuth_rad": row[1], "elevation_rad": row[2],
                    "radial_velocity_mps": row[3], "ghost": True} for row in values.tolist()]
        if strengths is not None:
            rcs = multipath["reflectivity"] * gain_array[g_materials[detected]][physical]
            for record, strength, cross_section in zip(
                    records, strengths[detected][physical].tolist(), rcs.tolist()):
                record["signal_strength_rel"] = strength
                record["rcs_rel"] = cross_section
        return records


def load_scenarios(directory):
    scenarios = {}
    for path in sorted(directory.glob("*.json")):
        try:
            scenario = Scenario(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid scenario {path.name}: {exc}") from exc
        if scenario.name in scenarios:
            raise ValueError(f"Duplicate scenario name: {scenario.name}")
        scenarios[scenario.name] = scenario
    if not scenarios:
        raise ValueError(f"No JSON scenarios found in {directory}")
    return scenarios


class Simulator:
    def __init__(self, scenarios, initial):
        self.scenarios = scenarios
        self.lock = threading.RLock()
        self.subscribers = set()
        self.stop = threading.Event()
        self.frame_id = 0
        self.simulation_time = 0.0
        self.epoch = 0
        self.latest_truth = None
        self.latest_frame = None
        self.select(initial)

    def select(self, name):
        with self.lock:
            if name not in self.scenarios:
                raise ValueError(f"Unknown scenario: {name}")
            self.scenario = self.scenarios[name]
            self.reset_rngs()
            self.scenario_frame = 0
            self.scenario_time = 0.0
            self.rate = self.scenario.rate
            self.tuning_revision = 0
            self.sensor_settings = copy.deepcopy(self.scenario.sensors)
            for setting in self.sensor_settings:
                setting.update(detection_probability=self.scenario.probability, noise_scale=1)
                if self.scenario.return_model:
                    setting.update(copy.deepcopy(self.scenario.return_model))
            self.loop_index = 0
            self.epoch += 1
            self.latest_truth = None
            self.latest_frame = None
            self.latest_frames = []
            self.radar_position = self.scenario.position
            self.radar_yaw = self.scenario.yaw
            self.radar_velocity = (0, 0, 0)
            self.truck_velocity = (0.0, 0.0)  # (forward, left) in the truck frame; ramps to the controls
            self.steering = 0.0  # -1 (full lock right) .. 1 (full lock left); ramps to the controls
            self.angular_velocity = 0
            self.mount_height = self.scenario.position[2] - ground_height(
                self.scenario.ground_spec, *self.scenario.position[:2])
            self.controls = (0, 0, 0)
            self.control_deadline = 0
            self.ghost_probability = None  # None = use the scenario's multipath default.
            # Discard queued old-scenario frames at a switch.
            for subscriber in self.subscribers:
                while True:
                    try:
                        subscriber.get_nowait()
                    except queue.Empty:
                        break
            LOG.info("Selected scenario %s (epoch %s)", name, self.epoch)

    def reset_rngs(self):
        self.sensor_rngs = [np.random.default_rng(self.scenario.seed + i * 1000003)
                           for i in range(len(self.scenario.sensors))]
        self.rng = self.sensor_rngs[0]

    def platform_pose(self):
        return {"position_m": self.radar_position, "yaw_deg": self.radar_yaw,
                "velocity_mps": self.radar_velocity, "yaw_rate_radps": self.angular_velocity}

    def sensor_pose(self, sensor):
        cy, sy, _, _ = orientation_basis(self.radar_yaw, 0)
        x, y, z = sensor["offset_m"]
        ox, oy = cy * x - sy * y, sy * x + cy * y
        pose = {
            "position_m": (self.radar_position[0] + ox, self.radar_position[1] + oy,
                           self.radar_position[2] + z),
            "yaw_deg": (self.radar_yaw + sensor["yaw_deg"] + 180) % 360 - 180,
            "pitch_deg": sensor["pitch_deg"],
            "velocity_mps": (self.radar_velocity[0] - self.angular_velocity * oy,
                             self.radar_velocity[1] + self.angular_velocity * ox,
                             self.radar_velocity[2]),
        }
        if not all(math.isfinite(value) for value in (
                *pose["position_m"], *pose["velocity_mps"], pose["yaw_deg"], pose["pitch_deg"])):
            raise ValueError("Simulated radar pose must remain finite")
        return pose

    def status(self):
        with self.lock:
            return {"scenario": self.scenario.name, "scenario_epoch": self.epoch,
                    "frame_id": self.frame_id, "simulation_time_s": self.simulation_time,
                    "frame_rate_hz": self.rate, "clients": len(self.subscribers),
                    "tuning_revision": self.tuning_revision,
                    "scenarios": list(self.scenarios),
                    "radar_ids": [sensor["radar_id"] for sensor in self.scenario.sensors],
                    "radar_pose": self.sensor_pose(self.scenario.sensors[0]),
                    "platform_pose": self.platform_pose()}

    def scene(self):
        with self.lock:
            return {"name": self.scenario.name, "scenario_epoch": self.epoch,
                    "tuning_revision": self.tuning_revision,
                    "objects": self.scenario.object_specs, "ground": self.scenario.ground_spec,
                    "radar": {"max_range_m": max(sensor["max_range_m"] for sensor in self.sensor_settings),
                              "frame_rate_hz": self.rate,
                              "horizontal_fov_deg": self.sensor_settings[0]["horizontal_fov_deg"]},
                    "radars": copy.deepcopy(self.sensor_settings),
                    "truck": {"max_speed_mps": TRUCK_SPEED_MPS,
                              "accel_mps2": TRUCK_ACCEL_MPS2, "brake_mps2": TRUCK_BRAKE_MPS2,
                              "min_turn_radius_m": TRUCK_MIN_TURN_RADIUS_M,
                              "lateral_accel_mps2": TRUCK_LATERAL_ACCEL_MPS2,
                              "max_yaw_rate_deg_s": TRUCK_MAX_YAW_RATE_DEG_S,
                              "pivot_deg_s": TRUCK_PIVOT_DEG_S}}

    def tuning(self):
        with self.lock:
            multipath = self.scenario.multipath
            return {"scenario_epoch": self.epoch, "revision": self.tuning_revision,
                    "frame_rate_hz": self.rate, "return_model_enabled": self.scenario.return_model is not None,
                    "multipath_enabled": multipath is not None,
                    "ghost_probability": (self.ghost_probability if self.ghost_probability is not None
                                          else multipath["ghost_probability"] if multipath else None),
                    "sensors": copy.deepcopy(self.sensor_settings)}

    def set_tuning(self, data):
        check_keys(data, ("scenario_epoch", "radar_id", "max_range_m", "horizontal_fov_deg",
                         "vertical_fov_deg", "detection_probability", "noise_scale",
                         "threshold_rel", "material_strengths", "frame_rate_hz",
                         "offset_m", "yaw_deg", "pitch_deg", "ghost_probability"), "radar-tuning")
        epoch = integer(data.get("scenario_epoch"), "scenario_epoch", 1, 2**53 - 1)
        sensor_id = data.get("radar_id", "all")
        if not isinstance(sensor_id, str):
            raise ValueError("radar_id must be a string or 'all'")
        updates = {}
        for key, bounds in (
                ("max_range_m", (0.2, 300)), ("horizontal_fov_deg", (1, 360)),
                ("vertical_fov_deg", (1, 180)), ("detection_probability", (0, 1)),
                ("noise_scale", (0, 5)), ("threshold_rel", (0, 10)),
                ("yaw_deg", (-180, 360)), ("pitch_deg", (-90, 90))):
            if key in data:
                updates[key] = number(data[key], key, *bounds)
        if "offset_m" in data:
            offset = vector(data["offset_m"], "offset_m")
            if any(abs(value) > 30 for value in offset):
                raise ValueError("offset_m components must be within ±30 m")
            updates["offset_m"] = offset
        if sensor_id == "all" and any(key in updates for key in ("offset_m", "yaw_deg", "pitch_deg")):
            raise ValueError("Mounting changes require a specific radar_id")
        if "material_strengths" in data:
            strengths = mapping(data["material_strengths"], "material_strengths")
            check_keys(strengths, MATERIALS, "material_strengths")
            if not strengths:
                raise ValueError("material_strengths cannot be empty")
            updates["material_strengths"] = {key: number(value, key, 0, 10) for key, value in strengths.items()}
        rate = number(data["frame_rate_hz"], "frame_rate_hz", 1, 40) if "frame_rate_hz" in data else None
        ghost = number(data["ghost_probability"], "ghost_probability", 0, 1) \
            if "ghost_probability" in data else None
        if not updates and rate is None and ghost is None:
            raise ValueError("Specify at least one tuning parameter")
        with self.lock:
            if epoch != self.epoch:
                raise ValueError("Scenario changed; refresh tuning before applying")
            if not self.scenario.return_model and ("threshold_rel" in updates or "material_strengths" in updates):
                raise ValueError("This scenario does not enable the material return model")
            if ghost is not None and not self.scenario.multipath:
                raise ValueError("This scenario does not define multipath mirrors")
            settings = copy.deepcopy(self.sensor_settings)
            selected = [setting for setting in settings if sensor_id in ("all", setting["radar_id"])]
            if not selected:
                raise ValueError(f"Unknown radar_id: {sensor_id}")
            for setting in selected:
                for key, value in updates.items():
                    if key == "material_strengths":
                        setting[key].update(value)
                    else:
                        setting[key] = value
                if setting["max_range_m"] < setting["min_range_m"]:
                    raise ValueError("max_range_m must be >= the sensor's minimum range")
            self.sensor_settings = settings
            if rate is not None:
                self.rate = rate
            if ghost is not None:
                self.ghost_probability = ghost
            self.tuning_revision += 1
            LOG.info("Applied radar tuning revision %s to %s", self.tuning_revision, sensor_id)
            return self.tuning()

    def view_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return {"frame": self.latest_frame, "radars": self.latest_frames,
                    "objects": self.latest_truth["objects"]}

    def set_controls(self, data):
        check_keys(data, ("forward", "left", "turn", "scenario_epoch"), "truck-control")
        forward = number(data.get("forward", 0), "forward", -1, 1)
        left = number(data.get("left", 0), "left", -1, 1)
        turn = number(data.get("turn", 0), "turn", -1, 1)
        epoch = integer(data.get("scenario_epoch"), "scenario_epoch", 1, 2**53 - 1)
        with self.lock:
            if epoch != self.epoch:
                raise ValueError("Scenario changed; refresh the scene before driving")
            self.controls = (forward, left, turn)
            self.control_deadline = time.monotonic() + CONTROL_TIMEOUT_S

    def advance_truck(self):
        dt = 1 / self.rate
        active = time.monotonic() < self.control_deadline
        forward, left, turn = self.controls if active else (0, 0, 0)
        magnitude = max(1, math.hypot(forward, left))
        # The truck has mass: its velocity ramps toward what the controls ask
        # for instead of jumping there. Speeding up follows the throttle ramp;
        # anything that opposes the current motion (released controls, the
        # opposite direction) brakes, which is quicker.
        current_forward, current_left = self.truck_velocity
        change_forward = TRUCK_SPEED_MPS * forward / magnitude - current_forward
        change_left = TRUCK_SPEED_MPS * left / magnitude - current_left
        change = math.hypot(change_forward, change_left)
        slowing = change_forward * current_forward + change_left * current_left < 0
        step = (TRUCK_BRAKE_MPS2 if slowing else TRUCK_ACCEL_MPS2) * dt
        if change > step:
            current_forward += change_forward / change * step
            current_left += change_left / change * step
        else:
            current_forward += change_forward
            current_left += change_left
        self.truck_velocity = (current_forward, current_left)
        yaw = math.radians(self.radar_yaw)
        vx = current_forward * math.cos(yaw) - current_left * math.sin(yaw)
        vy = current_forward * math.sin(yaw) + current_left * math.cos(yaw)
        x, y, z = self.radar_position
        new_x, new_y = x + vx * dt, y + vy * dt
        new_z = ground_height(self.scenario.ground_spec, new_x, new_y) + self.mount_height
        self.radar_position = (new_x, new_y, new_z)
        self.radar_velocity = (vx, vy, (new_z - z) / dt)
        # Steering: the wheel takes time to turn, and how fast the heading
        # then swings depends on the speed (see yaw_rate).
        straightening = abs(turn) < abs(self.steering) and turn * self.steering >= 0
        step = dt / (TRUCK_STEER_RETURN_S if straightening else TRUCK_STEER_S)
        self.steering += max(-step, min(step, turn - self.steering))
        self.angular_velocity = yaw_rate(current_forward, self.steering)
        self.radar_yaw = (self.radar_yaw + math.degrees(self.angular_velocity) * dt + 180) % 360 - 180
        return active and any(self.controls)

    def subscribe(self):
        subscriber = queue.Queue(maxsize=64)
        with self.lock:
            self.subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self.lock:
            self.subscribers.discard(subscriber)

    def tick(self):
        with self.lock:
            scenario = self.scenario
            elapsed = self.scenario_time
            if elapsed >= scenario.duration:
                self.scenario_frame = 0
                self.scenario_time = 0.0
                self.loop_index += 1
                self.reset_rngs()
                elapsed = 0.0
            control_active = self.advance_truck()
            self.frame_id += 1
            common = {
                "schema_version": 1,
                "frame_id": self.frame_id, "simulation_time_s": self.simulation_time,
                "scenario": scenario.name, "scenario_epoch": self.epoch,
                "loop_index": self.loop_index, "scenario_time_s": elapsed,
                "frame_rate_hz": self.rate, "tuning_revision": self.tuning_revision,
                "coordinate_frame": "radar_local_x_forward_y_left_z_up",
                "radar_ids": [sensor["radar_id"] for sensor in scenario.sensors],
                "platform_pose": self.platform_pose(),
                "truck": {"speed_mps": math.hypot(*self.radar_velocity[:2]),
                          "control_active": bool(control_active)},
            }
            frames = []
            world = scenario.world_reflectors(elapsed)
            for sensor, rng in zip(self.sensor_settings, self.sensor_rngs):
                pose = self.sensor_pose(sensor)
                detections, truth = scenario.generate(
                    elapsed, rng, pose["position_m"], pose["yaw_deg"], pose["velocity_mps"],
                    sensor, pose["pitch_deg"], world, ghost_probability=self.ghost_probability)
                frames.append({**common, "radar_id": sensor["radar_id"], "radar_pose": pose,
                               "detections": detections})
            self.latest_frame = frame = frames[0]
            self.latest_frames = frames
            self.latest_truth = {key: frame[key] for key in (
                "frame_id", "simulation_time_s", "scenario", "scenario_epoch",
                "loop_index", "scenario_time_s")}
            self.latest_truth["objects"] = truth
            encoded = b"".join(orjson.dumps(item, option=orjson.OPT_APPEND_NEWLINE) for item in frames)
            for subscriber in tuple(self.subscribers):
                try:
                    subscriber.put_nowait(encoded)
                except queue.Full:
                    LOG.warning("Disconnecting slow stream consumer: frame queue overflow")
                    self.subscribers.remove(subscriber)
                    while True:
                        try:
                            subscriber.get_nowait()
                        except queue.Empty:
                            break
                    subscriber.put_nowait(None)
            self.scenario_frame += 1
            self.scenario_time += 1 / self.rate
            self.simulation_time += 1 / self.rate
            return frame

    def run(self):
        deadline = time.monotonic()
        try:
            while not self.stop.is_set():
                self.tick()
                with self.lock:
                    interval = 1 / self.rate
                deadline += interval
                remaining = deadline - time.monotonic()
                if remaining < 0:
                    LOG.warning("Simulation cannot maintain requested frame rate; pacing reset")
                    deadline = time.monotonic()
                else:
                    self.stop.wait(remaining)
        except Exception:
            LOG.exception("Simulation stopped unexpectedly")
            self.stop.set()


class StreamHandler(socketserver.BaseRequestHandler):
    def handle(self):
        simulator = self.server.simulator
        subscriber = simulator.subscribe()
        self.request.settimeout(2)
        LOG.info("Stream client connected: %s", self.client_address)
        try:
            while not simulator.stop.is_set():
                try:
                    payload = subscriber.get(timeout=0.5)
                except queue.Empty:
                    continue
                if payload is None:
                    break
                self.request.sendall(payload)
        except OSError as exc:
            LOG.info("Stream client disconnected: %s (%s)", self.client_address, exc)
        finally:
            simulator.unsubscribe(subscriber)


class StreamServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


class ControlHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def respond(self, status, data):
        body = orjson.dumps(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # The pipeline viewer (port 9002) fetches the truth scene cross-origin.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        simulator = self.server.simulator
        assets = {"/": ("index.html", "text/html"),
                  "/app.js": ("app.js", "text/javascript"),
                  "/radar_overlay.js": ("radar_overlay.js", "text/javascript"),
                  "/style.css": ("style.css", "text/css"),
                  "/cabin_config.json": ("cabin_config.json", "application/json")}
        # The cabin page takes a query string (e.g. "?pipeline=<port>").
        asset_path = self.path.split("?", 1)[0]
        if asset_path in assets:
            filename, content_type = assets[asset_path]
            try:
                body = (WEB_DIRECTORY / filename).read_bytes()
            except OSError:
                LOG.exception("Cannot serve cabin-view asset %s", filename)
                self.respond(500, {"error": "Cabin-view asset unavailable; see server log"})
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/textures/"):
            # PBR texture files for the cabin's 3D world (web/textures/, CC0 assets).
            file_path = WEB_DIRECTORY / "textures" / Path(self.path).name  # basename: no traversal
            content_type = {".jpg": "image/jpeg", ".png": "image/png",
                            ".webp": "image/webp"}.get(file_path.suffix.lower())
            if content_type is None or not file_path.is_file():
                self.respond(404, {"error": "Unknown texture"})
                return
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            self.respond(200, simulator.status())
        elif self.path == "/scene":
            self.respond(200, simulator.scene())
        elif self.path == "/radar-tuning":
            self.respond(200, simulator.tuning())
        elif self.path == "/view-frame":
            snapshot = simulator.view_frame()
            self.respond(200 if snapshot is not None else 503,
                         snapshot if snapshot is not None else {"error": "No frame generated yet"})
        elif self.path == "/scenarios":
            self.respond(200, {"scenarios": list(simulator.scenarios)})
        elif self.path.startswith("/terrain-grid"):
            # Height grid of the current scenario's ground for 3D visualization.
            with simulator.lock:
                ground = simulator.scenario.ground_spec
                epoch = simulator.epoch
            spacing = 4.0
            if "spacing=" in self.path:
                try:
                    spacing = max(1.0, float(self.path.split("spacing=")[1].split("&")[0]))
                except ValueError:
                    pass
            xs = np.arange(ground.get("x_min_m", -100), ground.get("x_max_m", 100) + spacing, spacing)
            ys = np.arange(ground.get("y_min_m", -100), ground.get("y_max_m", 100) + spacing, spacing)
            heights = [[round(ground_height(ground, float(x), float(y)), 2) for y in ys]
                       for x in xs]
            self.respond(200, {"scenario_epoch": epoch, "spacing_m": spacing,
                               "x_min_m": float(xs[0]), "y_min_m": float(ys[0]),
                               "rows": len(xs), "cols": len(ys), "heights_m": heights})
        elif self.path == "/ground-truth":
            with simulator.lock:
                truth = simulator.latest_truth
            self.respond(200 if truth is not None else 503,
                         truth if truth is not None else {"error": "No frame generated yet"})
        else:
            self.respond(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        self.close_connection = True
        if self.path not in ("/scenario", "/truck-control", "/radar-tuning"):
            self.respond(404, {"error": "Unknown endpoint"})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Use Content-Type: application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError(f"Content-Length must be 1..{MAX_REQUEST_BYTES}")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete request body")
            data = mapping(json.loads(raw), "request")
            if self.path == "/scenario":
                check_keys(data, ("name",), "request")
                name = data.get("name")
                if not isinstance(name, str):
                    raise ValueError("name must be a string")
                self.server.simulator.select(name)
            elif self.path == "/truck-control":
                self.server.simulator.set_controls(data)
            else:
                result = self.server.simulator.set_tuning(data)
        except (ValueError, UnicodeError, OSError) as exc:
            LOG.warning("Rejected %s request: %s", self.path, exc)
            self.respond(400, {"error": str(exc)})
            return
        self.respond(200, result if self.path == "/radar-tuning" else self.server.simulator.status())

    def log_message(self, format_string, *args):
        level = logging.DEBUG if self.path in ("/view-frame", "/truck-control") and args[1] == "200" \
            else logging.INFO
        LOG.log(level, "HTTP %s - %s", self.client_address[0], format_string % args)


def start_servers(simulator, host, stream_port, control_port):
    stream = StreamServer((host, stream_port), StreamHandler)
    try:
        control = ThreadingHTTPServer((host, control_port), ControlHandler)
    except OSError:
        stream.server_close()
        raise
    stream.simulator = simulator
    control.simulator = simulator
    for server in (stream, control):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return stream, control

def launch_simulator():
    parser = argparse.ArgumentParser(description="Start the simulator and process radar coordinates.")
    parser.add_argument("--scenarios-dir", type=Path, default=Path(__file__).parent / "scenarios")
    parser.add_argument("--scenario", default="approaching")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--stream-port", type=int, default=9000)
    parser.add_argument("--control-port", type=int, default=9001)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        scenarios = load_scenarios(args.scenarios_dir)
        simulator = Simulator(scenarios, args.scenario)
        stream, control = start_servers(simulator, args.host, args.stream_port, args.control_port)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Startup failed: {exc}\n")

    LOG.info("TCP JSON stream: %s:%s", args.host, stream.server_address[1])
    LOG.info("HTTP control API: http://%s:%s", args.host, control.server_address[1])
    LOG.info("Mining cabin view: http://%s:%s/", args.host, control.server_address[1])
    worker = threading.Thread(target=simulator.run, daemon=True)
    worker.start()
    return simulator, stream, control, worker

def main():
    simulator, stream, control, worker = launch_simulator()
    failed = False
    try:
        while not simulator.stop.wait(0.5):
            pass
        failed = True
    except KeyboardInterrupt:
        LOG.info("Stopping simulator")
    finally:
        simulator.stop.set()
        worker.join()
        for server in (stream, control):
            server.shutdown()
            server.server_close()
    if failed:
        raise SystemExit("Simulation failed; see error log above.\n")


if __name__ == "__main__":
    main()
