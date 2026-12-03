"""What the radar pipeline currently believes, as facts a language model can reason about.

Portable: numpy only, no project imports. Copy the file anywhere.

  Vehicle          the truck's own constants (speed, acceleration, braking) and
                   its radar mounts, taken from the frames the radars send
  TerrainIndex     lookup over one published ground-map snapshot
  ViewBuilder      pose + tracks + ground map -> one dict of facts ("view"):
                   motion, stopping distance, the danger zone (the strip the
                   truck is about to drive over), tracked objects, terrain
  vehicle_text     the vehicle as text  (static: goes in the model's briefing)
  situation_text   the view as text     (changes every moment)

Nothing in here is a reply to the operator: these are descriptions of
measurements. Distances are measured from the truck's body (not the cab), so
a hazard straight ahead reads the same here as on the cabin HUD.
"""

import math
import time

import numpy as np

TERRAIN_NAMES = {3: "wall", 4: "drop-off edge", 5: "obstacle", 6: "pit"}
CLASS_NAMES = {"human": "person", "machine": "machine"}
SECTORS = ("ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right",
           "ahead-right")
# Directions as they are put to the model, in the operator's own terms.
SECTOR_WORDS = {"ahead": "ahead", "ahead-left": "ahead on the left", "left": "to the left",
                "behind-left": "behind on the left", "behind": "behind",
                "behind-right": "behind on the right", "right": "to the right",
                "ahead-right": "ahead on the right"}


class Vehicle:
    """The truck: how it moves, how big it is, where its radars sit.

    Size and mounts come from the radar frames themselves (each frame carries
    the radar's pose and the truck's pose), so they follow the real hardware -
    including a radar the operator re-aims. The defaults apply until the first
    frames arrive, and for a single-radar setup that cannot give a size."""

    def __init__(self, max_speed_mps=7.0, accel_mps2=1.0, brake_mps2=2.5, min_turn_radius_m=12.0,
                 lateral_accel_mps2=2.0, front_m=3.5, rear_m=6.0, half_width_m=2.6, reaction_s=1.5):
        self.max_speed_mps = max_speed_mps
        self.accel_mps2 = accel_mps2
        self.brake_mps2 = brake_mps2
        self.min_turn_radius_m = min_turn_radius_m    # full steering lock, at low speed
        self.lateral_accel_mps2 = lateral_accel_mps2  # side force that widens the turn at speed
        self.front_m = front_m            # cab reference point to the front bumper
        self.rear_m = rear_m              # cab reference point to the tail
        self.half_width_m = half_width_m
        self.reaction_s = reaction_s      # operator reaction time allowed for in stopping
        self.radar_specs = {}             # radar_id -> optional extras (field of view, range)
        self._raw = {}                    # radar_id -> (radar pose, truck pose) of its newest frame

    def note_mount(self, radar_id, radar_pose, platform_pose):
        """Called for every radar frame: keeps a reference only."""
        if radar_pose is not None:
            self._raw[radar_id] = (radar_pose, platform_pose)

    def mounts(self):
        """{radar_id: forward_m, left_m, up_m (from the cab reference), yaw_deg
        (0 = facing forward, 90 = left), pitch_deg (negative = down)}"""
        out = {}
        for radar_id, (radar, platform) in list(self._raw.items()):
            yaw = math.radians(platform.get("yaw_deg") or 0.0)
            dx, dy, dz = (a - b for a, b in zip(radar["position_m"], platform["position_m"]))
            out[radar_id] = {
                "forward_m": round(dx * math.cos(yaw) + dy * math.sin(yaw), 1),
                "left_m": round(-dx * math.sin(yaw) + dy * math.cos(yaw), 1),
                "up_m": round(dz, 1),
                "yaw_deg": round(((radar.get("yaw_deg") or 0.0) - (platform.get("yaw_deg") or 0.0)
                                  + 180) % 360 - 180),
                "pitch_deg": round(radar.get("pitch_deg") or 0.0)}
        return out

    def extent(self, mounts=None):
        """(front_m, rear_m, half_width_m): the outermost radar mounts."""
        mounts = self.mounts() if mounts is None else mounts
        forward = [mount["forward_m"] for mount in mounts.values()]
        left = [abs(mount["left_m"]) for mount in mounts.values()]
        return (max(forward) if forward and max(forward) >= 1.0 else self.front_m,
                -min(forward) if forward and min(forward) <= -1.0 else self.rear_m,
                max(left) + 0.1 if left and max(left) >= 1.0 else self.half_width_m)

    def stopping_m(self, speed_mps):
        """Distance covered before standstill: reaction time, then braking."""
        speed = abs(speed_mps)
        return self.reaction_s * speed + speed * speed / (2.0 * self.brake_mps2)


class TerrainIndex:
    """Cell lookup over one published terrain snapshot."""

    def __init__(self, snapshot, young_s=3.0):
        self.cell_m = float(snapshot.get("cell_m") or 1.0)
        cells = snapshot.get("cells") or []
        ages = snapshot.get("age_s") or [None] * len(cells)
        self.cells = {}
        hazards = {}
        for (x, y, ground, category), age in zip(cells, ages):
            key = (math.floor(x / self.cell_m), math.floor(y / self.cell_m))
            # Cells the map met moments ago are still settling ("mapping").
            mature = age is None or age >= young_s
            self.cells[key] = (category, mature, ground)
            if mature and category in TERRAIN_NAMES:
                hazards.setdefault(category, []).append(key)
        self._hazards = {category: (keys, set(keys),
                                    (np.array(keys, dtype=np.float64) + 0.5) * self.cell_m)
                         for category, keys in hazards.items()}
        self._centres = np.array([cell[:3] for cell in cells], dtype=np.float64).reshape(-1, 3)

    def _entry(self, x, y):
        return self.cells.get((math.floor(x / self.cell_m), math.floor(y / self.cell_m)))

    def hazard_at(self, x, y):
        entry = self._entry(x, y)
        if entry is None or not entry[1]:
            return None
        return TERRAIN_NAMES.get(entry[0])

    def is_mapped(self, x, y):
        return self._entry(x, y) is not None

    def ground_at(self, x, y, settled=False):
        """Ground height of the cell there; settled=True ignores cells the
        map met moments ago, whose height still rests on few returns."""
        entry = self._entry(x, y)
        return None if entry is None or (settled and not entry[1]) else entry[2]

    def ground_near(self, x, y, radius_m=12.0):
        """Typical ground height around a point (the ground under the truck
        itself is never seen), or None when nothing is mapped there."""
        if not len(self._centres):
            return None
        near = np.hypot(self._centres[:, 0] - x, self._centres[:, 1] - y) <= radius_m
        return float(np.median(self._centres[near, 2])) if near.any() else None

    def is_frontier(self, x, y):
        """True on ground the map has not learned yet (where false tracks appear)."""
        entry = self._entry(x, y)
        return entry is None or not entry[1]

    def nearest(self, x, y, max_m):
        """{name: (x, y)} of the nearest cell of each hazard category within max_m.

        A cell counts only with two same-category neighbours: single stray
        cells are too often noise to be worth mentioning."""
        found = {}
        for category, (keys, members, centres) in self._hazards.items():
            distance = np.hypot(centres[:, 0] - x, centres[:, 1] - y)
            for index in np.argsort(distance)[:60]:
                if distance[index] > max_m:
                    break
                i, j = keys[index]
                support = sum((i + di, j + dj) in members
                              for di in (-1, 0, 1) for dj in (-1, 0, 1)) - 1
                if support >= 2:
                    found[TERRAIN_NAMES[category]] = (centres[index, 0], centres[index, 1])
                    break
        return found


class ViewBuilder:
    """Pose + tracks + terrain -> a dict of facts.

    Which tracks count mirrors the cabin HUD (web/app.js), so the assistant
    talks about the same things the operator sees on the glass."""

    def __init__(self, vehicle=None, path_start_m=5.0, path_reach_m=40.0, path_samples=40,
                 max_curvature=0.15, path_max_turn_deg=45.0, min_confidence=0.5, firm_confidence=0.6,
                 mover_speed_mps=0.7, terrain_range_m=60.0, unmapped_gap_m=6.0,
                 drop_min_m=1.5, drop_grade=0.5):
        self.vehicle = vehicle or Vehicle()
        self.drop_min_m = drop_min_m          # a fall in the mapped ground of at least this much,
        self.drop_grade = drop_grade          # and at least this steep, is a drop-off edge
        self.path_start_m = path_start_m
        self.path_reach_m = path_reach_m      # the danger zone: how far along the path is checked
        self.path_samples = path_samples
        self.max_curvature = max_curvature
        # While steering, the path is followed only this far round the turn:
        # nobody holds the wheel through a quarter circle, and a longer arc
        # sweeps over ground the truck is not going to.
        self.path_max_turn_deg = path_max_turn_deg
        self.min_confidence = min_confidence
        self.firm_confidence = firm_confidence
        self.mover_speed_mps = mover_speed_mps
        self.terrain_range_m = terrain_range_m
        self.unmapped_gap_m = unmapped_gap_m  # corridor length without any cell = map ends
        self.reset()

    def reset(self):
        self._streak = {}        # track_id -> consecutive windows it passed the gate
        self._last_motion = None  # (time_s, speed) of the previous look, for acceleration
        self._accel = 0.0

    def note_tracks(self, tracks, terrain):
        """Call once per tracker window: counts how long each track has held up."""
        streak = {}
        for track in tracks:
            if self._eligible(track, terrain):
                streak[track["track_id"]] = self._streak.get(track["track_id"], 0) + 1
        self._streak = streak

    def _eligible(self, track, terrain):
        if track.get("significant") is False:
            return False
        label = track.get("class")
        if label in ("clutter", "ghost"):
            return False
        gait = bool(track.get("gait_confirmed"))
        if not gait and (track.get("class_confidence") or 0.0) < self.min_confidence:
            return False
        if gait or label in CLASS_NAMES:
            return True
        # Anything else must be a real mover on ground the map already knows.
        if (track.get("speed_mps") or 0.0) < self.mover_speed_mps:
            return False
        x, y = track["position_m"][:2]
        return terrain is not None and not terrain.is_frontier(x, y)

    def _firm(self, track):
        """Stricter than the display: good enough to announce unprompted."""
        if track.get("gait_confirmed"):
            return True
        if track.get("coasting"):
            return False
        held = self._streak.get(track["track_id"], 0)
        if track.get("class") in CLASS_NAMES:
            return (track.get("class_confidence") or 0.0) >= self.firm_confidence and held >= 2
        return held >= 3

    def build(self, time_s, pose, tracks, terrain, map_live, map_age_s=None):
        mounts = self.vehicle.mounts()
        front_m, rear_m, half_width = self.vehicle.extent(mounts)
        x0, y0 = pose["position_m"][:2]
        yaw = math.radians(pose.get("yaw_deg") or 0.0)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        velocity = pose.get("velocity_mps") or (0.0, 0.0)
        speed = velocity[0] * cos_yaw + velocity[1] * sin_yaw  # signed along the heading
        moving = abs(speed) > 0.5
        direction = -1 if moving and speed < 0 else 1
        where = "behind" if direction < 0 else "ahead"

        # Speeding up or slowing down, from the change since the previous look.
        if self._last_motion is None or time_s is None or time_s < self._last_motion[0]:
            self._last_motion, self._accel = (time_s, speed), 0.0
        elif time_s - self._last_motion[0] >= 0.2:
            elapsed = time_s - self._last_motion[0]
            self._accel = (abs(speed) - abs(self._last_motion[1])) / elapsed if elapsed < 5 else 0.0
            self._last_motion = (time_s, speed)
        yaw_rate = pose.get("yaw_rate_radps") or 0.0
        turning = None
        if moving and abs(yaw_rate) > 0.03:
            turning = {"side": "left" if yaw_rate * direction > 0 else "right",
                       "radius_m": round(abs(speed / yaw_rate))}

        def relative(x, y):
            dx, dy = x - x0, y - y0
            forward, left = dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw
            sector = SECTORS[round(math.atan2(left, forward) / (math.pi / 4)) % 8]
            ahead = max(0.0, forward - front_m, -rear_m - forward)
            aside = max(0.0, abs(left) - half_width)
            return round(math.hypot(ahead, aside)), sector

        objects = []
        for track in tracks or ():
            if not self._eligible(track, terrain):
                continue
            x, y = track["position_m"][:2]
            distance, sector = relative(x, y)
            label = track.get("class")
            track_speed = track.get("speed_mps") or 0.0
            objects.append({
                "kind": CLASS_NAMES.get(label, "person" if track.get("gait_confirmed")
                                        else "moving object"),
                "class": label, "distance_m": distance, "sector": sector,
                "moving": track_speed >= self.mover_speed_mps,
                "speed_kmh": round(track_speed * 3.6), "gait": bool(track.get("gait_confirmed")),
                "firm": self._firm(track), "track_id": track["track_id"], "x": x, "y": y,
                # Filled in by the path scan, per direction ("ahead"/"behind"):
                # clearance to the object if it stands on the path, otherwise
                # how far to the side of the truck's swept width it stands.
                "on_path": {}, "beside_m": {}})
        objects.sort(key=lambda item: item["distance_m"])

        # Predicted path: a straight corridor, or an arc while steering. Both
        # directions are checked so "can I reverse?" has an answer while the
        # truck is standing or driving forward.
        curvature = 0.0
        if moving:
            curvature = max(-self.max_curvature, min(self.max_curvature, yaw_rate / speed))

        def scan(direction, curvature):
            side = "behind" if direction < 0 else "ahead"
            reach = min(self.path_reach_m, max(
                self.path_start_m + 2.0,
                math.radians(self.path_max_turn_deg) / max(abs(curvature), 1e-6)))
            step = (reach - self.path_start_m) / (self.path_samples - 1)
            end = rear_m if direction < 0 else front_m
            found = {"reach_m": round(reach), "hazards": [], "hazard": None, "firm": None,
                     "mapped_m": None, "grade": None}
            if not map_live:
                return found
            samples = []
            for index in range(self.path_samples):
                distance = self.path_start_m + index * step
                along = direction * distance
                heading = yaw + curvature * along
                if abs(curvature) < 1e-4:
                    x, y = x0 + along * cos_yaw, y0 + along * sin_yaw
                else:
                    x = x0 + (math.sin(heading) - sin_yaw) / curvature
                    y = y0 + (cos_yaw - math.cos(heading)) / curvature
                samples.append((distance, x, y, -math.sin(heading), math.cos(heading)))
            hazards = []
            if terrain is not None:
                # Every kind of terrain hazard in the corridor, at its first cell.
                kinds, heights, upper = set(), [], None
                for distance, x, y, nx, ny in samples:
                    across = [(x + lateral * half_width * nx, y + lateral * half_width * ny)
                              for lateral in (-1, 0, 1)]
                    for point in across:
                        kind = terrain.hazard_at(*point)
                        if kind and kind not in kinds:
                            kinds.add(kind)
                            hazards.append({"kind": kind, "distance_m": max(0, round(distance - end)),
                                            "where": side, "source": "map", "firm": True})
                    # Walls and obstacles stand above the ground around them:
                    # stepping down from one is not a drop-off.
                    grounds = [ground for point, ground in
                               ((point, terrain.ground_at(*point, settled=True)) for point in across)
                               if ground is not None
                               and terrain.hazard_at(*point) not in ("wall", "obstacle")]
                    if not grounds:
                        continue
                    # The mapped ground itself falling away: the radar looks
                    # down a slope or onto a bench below. Seen from further
                    # off than the edge is classified, and it also covers the
                    # case where the ground below IS mapped, so the map never
                    # "ends". Placed half a cell back: the fall lies somewhere
                    # between the two cells.
                    low = min(grounds)
                    if (upper is not None and "drop-off edge" not in kinds
                            and all(terrain.hazard_at(*point) != "pit" for point in across)):  # a pit says so itself
                        run = max(distance - upper[0], terrain.cell_m)
                        if upper[1] - low >= max(self.drop_min_m, self.drop_grade * run):
                            kinds.add("drop-off edge")
                            hazards.append({
                                "kind": "drop-off edge", "where": side, "source": "map", "firm": True,
                                "distance_m": max(0, round(upper[0] - end - terrain.cell_m / 2))})
                    upper = (distance, low)
                    ground = terrain.ground_at(x, y)
                    if ground is not None:
                        heights.append((distance, ground))
                # Where the map stops: the first stretch of the corridor with
                # no ground cell at all. Radar gets no return from beyond a
                # drop-off or a crest, so "the map ends here" is known long
                # before the edge itself is classified. Checked from just
                # past the truck's own end (the ground under it is never seen).
                gap_from = None
                for distance, x, y, nx, ny in samples:
                    if distance < end + 1.0:
                        continue
                    if any(terrain.is_mapped(x + lateral * half_width * nx,
                                             y + lateral * half_width * ny)
                           for lateral in (-1, 0, 1)):
                        gap_from = None
                        continue
                    gap_from = distance if gap_from is None else gap_from
                    if distance - gap_from >= self.unmapped_gap_m:
                        # Counted to the near side of the last mapped cell: the
                        # ground is only known to end somewhere within it.
                        found["mapped_m"] = max(0, round(gap_from - end - terrain.cell_m))
                        break
                if len(heights) >= 2 and heights[-1][0] - heights[0][0] >= 8.0:
                    found["grade"] = {"rise_m": round(heights[-1][1] - heights[0][1], 1),
                                      "over_m": round(heights[-1][0] - heights[0][0])}
            for item in objects:
                gaps = [math.hypot(item["x"] - x, item["y"] - y) for _d, x, y, _nx, _ny in samples]
                hit = next((index for index, gap in enumerate(gaps)
                            if gap <= half_width + 1.0), None)
                if hit is not None:
                    item["on_path"][side] = max(0, round(samples[hit][0] - end))
                    hazards.append({"kind": item["kind"], "distance_m": item["on_path"][side],
                                    "where": side, "source": "track", "firm": item["firm"],
                                    "moving": item["moving"]})
                    continue
                nearest = min(range(len(gaps)), key=gaps.__getitem__)
                # Only an object alongside the checked stretch has a meaningful
                # sideways distance (not one before its start or past its end).
                if 0 < nearest < len(gaps) - 1:
                    item["beside_m"][side] = round(gaps[nearest] - half_width)
            hazards.sort(key=lambda hazard: hazard["distance_m"])
            found["hazards"] = hazards
            found["hazard"] = hazards[0] if hazards else None
            found["firm"] = next((hazard for hazard in hazards if hazard["firm"]), None)
            return found

        travel = scan(direction, curvature)
        paths = {where: travel, "ahead" if direction < 0 else "behind": scan(-direction, 0.0)}

        terrain_near, cab_height = [], None
        if map_live and terrain is not None:
            for kind, (x, y) in terrain.nearest(x0, y0, self.terrain_range_m).items():
                distance, sector = relative(x, y)
                terrain_near.append({"kind": kind, "distance_m": distance, "sector": sector})
            terrain_near.sort(key=lambda item: item["distance_m"])
            ground = terrain.ground_near(x0, y0)
            if ground is not None and len(pose["position_m"]) > 2:
                cab_height = round(pose["position_m"][2] - ground, 1)

        return {"time_s": time_s, "speed_mps": abs(speed), "speed_kmh": round(abs(speed) * 3.6),
                "position_m": (x0, y0), "yaw_deg": math.degrees(yaw),
                "motion": "stopped" if not moving else "reversing" if direction < 0 else "forward",
                "where": where,
                "accel": ("speeding up" if self._accel > 0.3 else
                          "slowing down" if self._accel < -0.3 else "steady") if moving else None,
                "turning": turning,
                "stopping_m": math.ceil(self.vehicle.stopping_m(speed)) if moving else 0,
                "map_live": bool(map_live), "map_age_s": map_age_s, "paths": paths,
                "path_hazard": travel["hazard"], "path_hazard_firm": travel["firm"],
                "objects": objects, "terrain": terrain_near,
                "terrain_range_m": round(self.terrain_range_m),
                "danger_zone_m": round(self.path_reach_m),
                "cab_height_m": cab_height, "mounts": mounts,
                "length_m": round(front_m + rear_m, 1), "width_m": round(2 * half_width, 1)}


# ---------------------------------------------------------------------------
# The facts as text, for the language model.
# ---------------------------------------------------------------------------

def _count(count, noun):
    return f"{count} {noun if count == 1 else {'person': 'people'}.get(noun, noun + 's')}"


def _facing(yaw_deg):
    for angle, name in ((0, "forward"), (90, "to the left"), (-90, "to the right"), (180, "to the rear"),
                        (-180, "to the rear")):
        if abs(yaw_deg - angle) <= 5:
            return f"facing {name}"
    return f"turned {abs(yaw_deg)} degrees to the {'left' if yaw_deg > 0 else 'right'} of forward"


def vehicle_text(vehicle, view=None):
    """The truck and its radars. Changes only when a radar is re-aimed."""
    mounts = view["mounts"] if view else vehicle.mounts()
    front_m, rear_m, half_width = vehicle.extent(mounts)
    top_kmh = round(vehicle.max_speed_mps * 3.6)
    lines = [
        f"- Haul truck, about {round(front_m + rear_m, 1)} m long and {round(2 * half_width, 1)} m wide. "
        f"The cab is {front_m} m behind the front bumper and {rear_m} m ahead of the tail.",
        f"- Top speed {top_kmh} km/h. It gains {vehicle.accel_mps2} m/s every second and brakes at "
        f"{vehicle.brake_mps2} m/s every second: from top speed it needs "
        f"{math.ceil(vehicle.stopping_m(vehicle.max_speed_mps))} m to stop, counting "
        f"{vehicle.reaction_s} s for the operator to react.",
        f"- Tightest turn: {vehicle.min_turn_radius_m:g} m radius at low speed, widening to "
        f"{round(max(vehicle.min_turn_radius_m, vehicle.max_speed_mps ** 2 / vehicle.lateral_accel_mps2))}"
        " m at top speed. It cannot turn on the spot.",
    ]
    cab_height = view.get("cab_height_m") if view else None
    for radar_id, mount in mounts.items():
        where = []
        if abs(mount["forward_m"]) >= 0.5:
            where.append(f"{abs(mount['forward_m'])} m {'ahead of' if mount['forward_m'] > 0 else 'behind'} the cab")
        if abs(mount["left_m"]) >= 0.5:
            where.append(f"{abs(mount['left_m'])} m to the {'left' if mount['left_m'] > 0 else 'right'}")
        where = ", ".join(where) or "at the cab"
        height = (f", {round(cab_height + mount['up_m'], 1)} m above the ground"
                  if cab_height is not None else "")
        tilt = ("level" if abs(mount["pitch_deg"]) < 1 else
                f"tilted {abs(mount['pitch_deg'])} degrees {'down' if mount['pitch_deg'] < 0 else 'up'}")
        extra = vehicle.radar_specs.get(radar_id) or {}
        sees = ""
        if extra.get("horizontal_fov_deg") and extra.get("max_range_m"):
            sees = (f", sees {round(extra['horizontal_fov_deg'])} degrees wide "
                    f"out to {round(extra['max_range_m'])} m")
        lines.append(f"- {radar_id}: {where}{height}, {_facing(mount['yaw_deg'])}, {tilt}{sees}.")
    if not mounts:
        lines.append("- Radar mounts: not reported yet.")
    return "\n".join(lines)


def conditions_text(conditions):
    """Weather and light as the cabin reports them (None when unknown)."""
    if not conditions or conditions.get("fog") is None:
        return None
    fog, night = bool(conditions.get("fog")), bool(conditions.get("night"))
    sky = ("dense fog and darkness" if fog and night else "dense fog" if fog else
           "darkness, no fog" if night else "good visibility, no fog")
    sight = ("The operator can see almost nothing by eye and depends on the radar"
             if fog else "The operator sees only what the headlights reach" if night
             else "The operator can also see by eye")
    return f"{sky}. {sight}; radar is not affected by fog or darkness."


def present_kinds(view):
    """Every kind of thing the situation holds anywhere (objects, hazards, terrain)."""
    if view is None:
        return set()
    kinds = {item["kind"] for item in view["objects"]} | {item["kind"] for item in view["terrain"]}
    for path in view["paths"].values():
        kinds |= {hazard["kind"] for hazard in path["hazards"]}
    return kinds


def _hazard_line(hazard, view, side):
    line = f"- {hazard['kind']} on the path, {hazard['distance_m']} m {side}"
    if hazard["source"] == "track":
        line += ", moving" if hazard.get("moving") else ", not moving"
    if view["motion"] != "stopped" and side == view["where"] and view["speed_mps"] >= 1.0:
        seconds = round(hazard["distance_m"] / view["speed_mps"])
        if 1 <= seconds <= 60:
            line += f", reached in about {seconds} s at this speed"
        line += (" - INSIDE the stopping distance, brake now"
                 if hazard["distance_m"] <= view["stopping_m"] else " - the truck can still stop before it")
    return line


def _shown_distance(item, view):
    """An object's distance as given to the model: along the path when it
    stands on it (the figure the HUD shows), otherwise straight to it."""
    for side in (view["where"], "ahead", "behind"):
        if side in item["on_path"]:
            return item["on_path"][side], side
    return item["distance_m"], None


def distance_facts(view):
    """Every distance the situation states, with what it belongs to:
    [{"m": 27, "kind": "wall", "sides": {"ahead"}, "text": "wall, 27 m ahead"}, ...].
    Lets a reply be checked: a distance must go with its own object and side."""
    facts = []
    if view is None:
        return facts
    if view["map_live"]:
        for side, path in view["paths"].items():
            for hazard in path["hazards"]:
                if hazard["source"] == "map":
                    facts.append({"m": hazard["distance_m"], "kind": hazard["kind"], "sides": {side},
                                  "text": f"{hazard['kind']} on the path, {hazard['distance_m']} m {side}"})
            if path["mapped_m"] is not None:
                facts.append({"m": path["mapped_m"], "kind": "mapped ground", "sides": {side},
                              "text": f"ground mapped only to {path['mapped_m']} m {side}"})
        for item in view["terrain"]:
            facts.append({"m": item["distance_m"], "kind": item["kind"],
                          "sides": set(item["sector"].split("-")),
                          "text": f"{item['kind']} {item['distance_m']} m {SECTOR_WORDS[item['sector']]}"})
    for item in view["objects"]:
        distance, _ = _shown_distance(item, view)
        facts.append({"m": distance, "kind": item["kind"], "sides": set(item["sector"].split("-")),
                      "text": f"{item['kind']}, {distance} m {SECTOR_WORDS[item['sector']]}"})
    return facts


def clock_text(clock=None):
    """'06:34, morning' - the operator's local time."""
    clock = time.localtime() if clock is None else clock
    part = ("morning" if 5 <= clock.tm_hour < 12 else "afternoon" if clock.tm_hour < 17
            else "evening" if clock.tm_hour < 21 else "night")
    if clock.tm_hour < 5:
        part = "night"
    return f"{clock.tm_hour:02d}:{clock.tm_min:02d}, {part}"


def situation_text(view, conditions=None, focus=None, clock=None):
    """What the radars currently show, as short plain lines.

    focus: None for everything, or the parts a question is about - any of
    "travel" (the danger zone in the direction of travel), "ahead", "behind",
    "people", "machines", "terrain". Time, conditions and the truck's own
    motion are always given. Fewer lines mean fewer chances for a small
    model to mix facts up."""
    lines = [f"Local time: {clock_text(clock)}."]
    weather = conditions_text(conditions)
    if weather:
        lines.append(f"Conditions: {weather}")
    if conditions and conditions.get("site"):
        lines.append(f"Site: {conditions['site']}.")
    if view is None:
        return "\n".join(lines + ["No radar data has arrived yet: nothing is known about "
                                  "the surroundings."])

    def wanted(*parts):
        return focus is None or any(part in focus for part in parts)

    if view["motion"] == "stopped":
        lines.append("Truck: stopped.")
    else:
        turn = (f", turning {view['turning']['side']} on a {view['turning']['radius_m']} m radius"
                if view["turning"] else "")
        lines.append(f"Truck: {'reversing' if view['motion'] == 'reversing' else 'moving forward'} "
                     f"at {view['speed_kmh']} km/h, {view['accel']}{turn}. "
                     f"From this speed it needs {view['stopping_m']} m to stop.")
    if not view["map_live"]:
        lines.append("Ground map: NOT updating. The path cannot be checked right now.")
    else:
        for side in (view["where"], "behind" if view["where"] == "ahead" else "ahead"):
            if not wanted(side, *(("travel",) if side == view["where"] else ())):
                continue
            path = view["paths"][side]
            travel = " - the direction of travel" if side == view["where"] and view["motion"] != "stopped" else ""
            lines.append(f"Danger zone {side} (the strip the truck would drive over, "
                         f"checked {path['reach_m']} m {side}){travel}:")
            mapped = path["mapped_m"]
            hazards = [hazard for hazard in path["hazards"]
                       if mapped is None or hazard["distance_m"] <= mapped]
            lines += [_hazard_line(hazard, view, side) for hazard in hazards[:5]]
            if mapped is not None:
                lines.append(f"- the ground is mapped only to {mapped} m {side}; beyond that the radar "
                             "gets no ground returns, so what is there is unknown" if mapped > 2 else
                             f"- the ground directly {side} is not mapped: what is there is unknown")
            elif not hazards:
                lines.append("- no hazard mapped or tracked in it")
            grade = path["grade"]
            if grade and abs(grade["rise_m"]) >= 0.5:
                lines.append(f"- the ground {'rises' if grade['rise_m'] > 0 else 'drops'} "
                             f"{abs(grade['rise_m'])} m over the next {grade['over_m']} m")
    kinds_wanted = (None if focus is None else
                    (("person",) if "people" in focus else ())
                    + (("machine", "moving object") if "machines" in focus else ()))
    items = [item for item in view["objects"] if kinds_wanted is None or item["kind"] in kinds_wanted]
    title = ("Tracked objects" if kinds_wanted is None or len(kinds_wanted) > 1 else
             "Tracked people" if kinds_wanted == ("person",) else "Tracked machines")
    if kinds_wanted == ():
        pass
    elif not items:
        lines.append(f"{title}: none.")
    else:
        kinds = {}
        for item in items:
            kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
        lines.append(f"{title}: " + " and ".join(_count(count, kind)
                                                 for kind, count in kinds.items()) + ".")
        for item in items[:8]:
            motion = f"moving at {item['speed_kmh']} km/h" if item["moving"] else "not moving"
            if item["kind"] == "person" and item["gait"]:
                motion = f"walking at {item['speed_kmh']} km/h" if item["moving"] else "standing"
            distance, on_side = _shown_distance(item, view)
            if on_side:
                place = f"ON the truck's path {on_side}"
            else:
                beside = item["beside_m"].get(view["where"])
                place = "NOT on the truck's path" + (
                    f" ({beside} m to the side of it)" if beside is not None and beside <= 25 else "")
            lines.append(f"- {item['kind']}, {distance} m {SECTOR_WORDS[item['sector']]}, "
                         f"{motion}, {place}")
        if len(items) > 8:
            lines.append(f"- and {len(items) - 8} more further away")
    if view["map_live"] and wanted("terrain"):
        near = "; ".join(f"{item['kind']} {item['distance_m']} m {SECTOR_WORDS[item['sector']]}"
                         for item in view["terrain"])
        missing = [name for name in TERRAIN_NAMES.values()
                   if all(item["kind"] != name for item in view["terrain"])]
        lines.append(f"Nearest mapped terrain within {view['terrain_range_m']} m: "
                     + (near or "none")
                     + (f". No {' or '.join(missing)} mapped in that range"
                        if missing else "")
                     + ".")
    return "\n".join(lines)
