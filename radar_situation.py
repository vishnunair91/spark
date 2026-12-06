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

    def __init__(self, max_speed_mps=7.0, accel_mps2=1.0, brake_mps2=2.5, min_turn_radius_m=8.0,
                 top_speed_turn_radius_m=33.0, turns_on_the_spot=True,
                 front_m=3.5, rear_m=6.0, half_width_m=2.6, reaction_s=1.5):
        self.max_speed_mps = max_speed_mps
        self.accel_mps2 = accel_mps2
        self.brake_mps2 = brake_mps2
        self.min_turn_radius_m = min_turn_radius_m              # tightest arc, at creeping pace
        self.top_speed_turn_radius_m = top_speed_turn_radius_m  # tightest arc at top speed
        self.turns_on_the_spot = turns_on_the_spot              # standing, it can swing round slowly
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
                 drop_min_m=1.5, drop_grade=0.5, side_scan_m=16.0, edge_margin_m=1.0):
        self.vehicle = vehicle or Vehicle()
        self.drop_min_m = drop_min_m          # a fall in the mapped ground of at least this much,
        self.drop_grade = drop_grade          # and at least this steep, is a drop-off edge
        self.edge_margin_m = edge_margin_m    # the ground falling this close outside the truck's side is on its path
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
        self.side_scan_m = side_scan_m        # how far out from each flank the ground is checked for a drop-off
        self.side_step_m = 1.0                # spacing of that check
        self.room_scan_m = 20.0               # how far to each side the room to manoeuvre is measured
        self.pass_margin_m = 0.5              # spare room wanted at each side of the truck in a gap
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

        def hazard_kind(px, py, level):
            """What the map calls the cell there, as it matters to a truck
            coming from ground at `level`. The map's "drop-off edge" is a flat
            cell well above a neighbour: the lip of a bench, but just as well
            the flat top of a raised block seen from below - a wall to the
            truck, not a fall. And what it calls a "wall" is anything steep:
            a berm standing on the truck's level, but just as well the face
            going DOWN from a rim - that one is the drop itself ("face")."""
            kind = terrain.hazard_at(px, py)
            if kind in ("drop-off edge", "wall") and level is not None:
                ground = terrain.ground_at(px, py)
                if kind == "drop-off edge" and ground is not None and ground - level >= self.drop_min_m:
                    return "wall"
                if kind == "wall" and ground is not None and level - ground >= self.drop_min_m:
                    return "face"
            return kind

        def rolled_to(level, ground):
            """The level the truck can have rolled to: it follows the ground,
            but not up a step no truck climbs (a bank, a raised block)."""
            return ground if level is None or ground - level < self.drop_min_m else level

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
            def sample(index):
                distance = self.path_start_m + index * step
                along = direction * distance
                heading = yaw + curvature * along
                if abs(curvature) < 1e-4:
                    x, y = x0 + along * cos_yaw, y0 + along * sin_yaw
                else:
                    x = x0 + (math.sin(heading) - sin_yaw) / curvature
                    y = y0 + (cos_yaw - math.cos(heading)) / curvature
                return distance, x, y, -math.sin(heading), math.cos(heading)

            samples = [sample(index) for index in range(self.path_samples)]
            hazards = []
            if terrain is not None:
                # Every kind of terrain hazard in the corridor, at its first cell.
                kinds, heights, level = set(), [], None
                # A cell the map calls an edge is the LIP: flat ground at the
                # truck's level with a fall next to it - and that fall may just
                # as well lie beside the path, as along a haul road that runs
                # down the side of a pit. A lip is no drop-off on the path by
                # itself. The drop-off is where the ground under the truck
                # really falls, so lines along its path are followed each on
                # its own - a face going down, lower ground, or mapped ground
                # that ends on a lip: its left side, centre and right side,
                # and one more just outside each side (edge_margin_m). A side
                # that runs along the very rim of a lip is as good as over it:
                # the cells are metres wide, and of ground that falls away the
                # radar sees only the top.
                reach_out = half_width + self.edge_margin_m
                laterals = (-reach_out, -half_width, 0.0, half_width, reach_out)
                lines = [{"high": None, "gap": None, "cell": None, "from": 0.0, "outside": abs(lateral) > half_width}
                         for lateral in laterals]

                def name(kind, distance):
                    if kind not in kinds:
                        kinds.add(kind)
                        hazards.append({"kind": kind, "distance_m": max(0, round(distance - end)),
                                        "where": side, "source": "map", "firm": True})

                def drop(high, distance):
                    """A drop-off on the path; the nearest one counts. After a
                    lip it is counted from the near side of that lip cell: the
                    radar sees only the top of ground that falls away, so the
                    fall may begin anywhere within it. Otherwise from
                    `distance` (metres from the cab)."""
                    if high is not None and high["lip"]:
                        distance = high["from"]
                    if distance > reach + 1e-6:
                        return  # beyond the checked stretch: not yet
                    name("drop-off edge", distance)
                    known = next(hazard for hazard in hazards if hazard["kind"] == "drop-off edge")
                    known["distance_m"] = min(known["distance_m"], max(0, round(distance - end)))

                # Whether the ground falls beyond a lip near the end of the
                # checked stretch shows only past that end: the lines are
                # followed that much further (not round a turn, though - that
                # is ground the truck is not going to). Nothing out there is
                # named; it only settles what a lip within the stretch is.
                further = ([sample(self.path_samples + index) for index in
                            range(math.ceil((self.unmapped_gap_m + terrain.cell_m) / step))]
                           if reach >= self.path_reach_m else [])
                for distance, x, y, nx, ny in samples + further:
                    inside = distance <= reach + 1e-6
                    across = [(x + lateral * nx, y + lateral * ny) for lateral in laterals]
                    found_here = [hazard_kind(*point, level) for point in across]
                    grounds = []
                    for line, point, kind in zip(lines, across, found_here):
                        cell = (math.floor(point[0] / terrain.cell_m), math.floor(point[1] / terrain.cell_m))
                        if cell != line["cell"]:
                            line["cell"], line["from"] = cell, distance
                        high = line["high"]  # this line's last ground: where, how high, a lip?
                        within = inside and not line["outside"]  # under the truck's own width, in the checked stretch
                        if kind in ("wall", "obstacle"):
                            # They stand above the ground around them:
                            # stepping down from one is not a drop-off.
                            if within:
                                name(kind, distance)
                            line["gap"] = None
                            continue
                        ground = terrain.ground_at(*point, settled=True)
                        if ground is None:
                            if terrain.is_mapped(*point):
                                line["gap"] = None  # a cell the map is still settling
                            elif high is not None and high["lip"]:
                                # No returns from beyond a lip: the face below
                                # it lies in the radar's shadow.
                                line["gap"] = distance if line["gap"] is None else line["gap"]
                                if distance - line["gap"] >= self.unmapped_gap_m:
                                    drop(high, distance)
                            continue
                        line["gap"] = None
                        if within:
                            grounds.append(ground)
                        if kind == "pit":
                            if within:
                                name(kind, distance)  # a pit says so itself
                            continue                  # (and is no level to follow)
                        if kind == "face":
                            drop(high, distance)  # the face going down: the ground has gone by here
                        elif high is not None:
                            # The mapped ground itself falling away: the radar
                            # looks down a slope or onto a bench below. Seen
                            # from further off than the edge is classified,
                            # and it also covers the case where the ground
                            # below IS mapped, so the map never "ends". Placed
                            # half a cell back: the fall lies somewhere between
                            # the two cells. Next to a lip any real fall is the
                            # drop; elsewhere it has to be steep as well.
                            run = max(distance - high["at"], terrain.cell_m)
                            fall = self.drop_min_m if high["lip"] else max(self.drop_min_m, self.drop_grade * run)
                            if high["ground"] - ground >= fall:
                                drop(high, high["at"] - terrain.cell_m / 2)
                        # The line follows the ground the truck can roll to:
                        # down, but not up a step no truck climbs (a bank, a
                        # mound) - stepping back down from that is no drop-off.
                        if high is None or ground - high["ground"] < self.drop_min_m:
                            line["high"] = {"at": distance, "ground": ground, "lip": kind == "drop-off edge",
                                            "from": line["from"]}
                    if not grounds:
                        continue
                    level = rolled_to(level, min(grounds))
                    ground = terrain.ground_at(x, y)
                    if ground is not None:
                        heights.append((distance, ground))
                # A line whose mapped ground ends on a lip and stays unmapped to
                # the end of what was followed, for a cell's length or more.
                for line in lines:
                    if line["gap"] is not None and distance - line["gap"] >= terrain.cell_m:
                        drop(line["high"], line["gap"])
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

        def flanks():
            """The nearest drop-off at each side of the truck: {"left": found
            or None, "right": ...}, found = {"distance_m" from that flank, "x", "y"}.

            Every couple of metres along the truck, from its tail to its
            bumper, the ground is followed outward from the flank. A drop-off
            is where that ground falls away below the truck's own level:
            steeply, or by any real amount next to a cell the map calls an
            edge - also across a strip the radar gets no returns from (the
            face below a rim lies in its shadow). The edge cell itself is not
            the drop: it is the flat lip, and the fall may lie beyond it in
            another direction. A wall ends the search: a berm stands between
            the truck and what is beyond it."""
            found = {"left": None, "right": None}
            if not map_live or terrain is None:
                return found
            low, high = -rear_m, front_m
            step = self.side_step_m
            for name, sign in (("left", 1.0), ("right", -1.0)):
                for index in range(int((high - low) / 2.0) + 2):
                    station = min(low + 2.0 * index, high)
                    cx, cy = x0 + station * cos_yaw, y0 + station * sin_yaw
                    # The level the truck stands on there: a drop-off is ground
                    # that lies below THAT - stepping down from a bank beside
                    # the road is not one. (The ground under a standing truck
                    # is not seen: then the first ground beside it is taken.)
                    base = (None if terrain.hazard_at(cx, cy) in ("wall", "obstacle")
                            else terrain.ground_at(cx, cy, settled=True))
                    upper, upper_out, level = base, 0.0, base
                    # A cell the map calls an edge is the LIP: flat ground at
                    # the truck's level with a fall next to it - in one of
                    # its eight neighbours, not necessarily out this way. The
                    # drop-off is where the ground on this line really falls.
                    lip = hazard_kind(cx, cy, base) == "drop-off edge"
                    at, unmapped_since = None, False
                    for k in range(int(self.side_scan_m / step)):
                        out = (k + 0.5) * step  # metres beyond the flank
                        px = cx - sign * (half_width + out) * sin_yaw
                        py = cy + sign * (half_width + out) * cos_yaw
                        kind = hazard_kind(px, py, level)
                        if kind == "wall":
                            lip = False
                            break
                        if kind == "face":
                            # The face below the rim: the ground has gone by here.
                            at = (upper_out + step / 2) if upper is not None else out - step / 2
                            break
                        ground = None if kind == "obstacle" else terrain.ground_at(px, py, settled=True)
                        if ground is None:
                            unmapped_since = unmapped_since or kind is None
                            continue
                        if base is None:
                            base = ground
                        level = rolled_to(level, ground)
                        run = max(out - upper_out, terrain.cell_m)
                        # Beside a lip any real fall is the drop; elsewhere it
                        # has to be steep as well (a ramp is not a drop-off).
                        # Measured from the last ground still at the truck's
                        # level: where the ground goes down in two steps, the
                        # drop begins at the first.
                        fall = self.drop_min_m if lip else max(self.drop_min_m, self.drop_grade * run)
                        low = base - ground >= self.drop_min_m
                        if upper is not None and low and upper - ground >= fall:
                            at = upper_out + step / 2  # just past the last high ground
                            break
                        if not low:
                            upper, upper_out, lip, unmapped_since = ground, out, kind == "drop-off edge", False
                    else:
                        # The mapped ground ends on a lip: the fall is where it ends.
                        if lip and unmapped_since and upper is not None:
                            at = upper_out + step / 2
                    if at is not None and (found[name] is None or at < found[name]["at"]):
                        found[name] = {"at": at, "distance_m": round(at), "x": float(px), "y": float(py)}
                if found[name] is not None:
                    del found[name]["at"]
            return found

        beside = flanks()

        # ----- room to manoeuvre -------------------------------------------
        # What a person standing beside the truck would call out: how much
        # room in front, how close things are at each side, and whether there
        # is a way past what stands on the path. Measured across the truck's
        # line (straight along its heading); left / right are the truck's own.
        step = self.side_step_m
        scan_cells = int(self.room_scan_m / step)
        strip = math.ceil(half_width / step)   # cells from the centreline to the flank
        solid = ("wall", "obstacle", "pit")
        in_the_way = solid + ("drop-off edge", "person", "machine", "moving object")

        def across(station, sign):
            """The ground across the truck's line `station` metres ahead of
            the cab (negative: behind), out to one side: one entry per
            side_step_m from the centreline, None = ground to drive on,
            otherwise what is there. (A cell the map calls an edge is the
            lip, ground to drive on: the drop-off is where the ground falls.)"""
            cx, cy = x0 + station * cos_yaw, y0 + station * sin_yaw
            level = (None if terrain.hazard_at(cx, cy) in ("wall", "obstacle")
                     else terrain.ground_at(cx, cy, settled=True))
            cells, unknown = [], []
            upper, upper_out, fallen, low_from = level, 0.0, False, None
            lip = hazard_kind(cx, cy, level) == "drop-off edge"
            for k in range(scan_cells):
                out = (k + 0.5) * step
                px, py = cx - sign * out * sin_yaw, cy + sign * out * cos_yaw
                kind = hazard_kind(px, py, level)
                ground = terrain.ground_at(px, py, settled=True)
                if kind in solid:
                    cells.append(kind)
                    lip, low_from = False, None
                elif kind == "face":
                    # The face below a rim: the drop, from where the ground left the truck's level.
                    for index in range(k if low_from is None else low_from, k):
                        cells[index] = "drop-off edge"
                    cells.append("drop-off edge")
                    fallen, lip = True, False
                    low_from = k if low_from is None else low_from
                elif ground is None:
                    unknown.append(k)
                    cells.append("unmapped ground")
                    continue
                else:
                    if level is None:
                        level = upper = ground
                    run = max(out - upper_out, terrain.cell_m)
                    fall = self.drop_min_m if lip else max(self.drop_min_m, self.drop_grade * run)
                    low = level - ground >= self.drop_min_m
                    if low and low_from is None:
                        low_from = unknown[0] if unknown else k
                    if not fallen and low and upper - ground >= fall:
                        # The drop begins where the ground first left the truck's level.
                        fallen = True
                        for index in range(low_from, k):
                            cells[index] = "drop-off edge"
                    elif not low:
                        fallen, low_from = False, None
                    cells.append("drop-off edge" if fallen else None)
                    if not low:
                        upper, upper_out, lip = ground, out, kind == "drop-off edge"
                # A strip without returns: the face below a rim when lower
                # ground follows; a short gap in level ground is just ground.
                if unknown:
                    fill = (cells[-1] if cells[-1] == "drop-off edge" else
                            None if cells[-1] is None and len(unknown) * step <= self.unmapped_gap_m
                            else "unmapped ground")
                    for index in unknown:
                        cells[index] = fill
                    unknown = []
            if unknown and lip and not fallen:
                # The mapped ground ends on a lip: the fall is where it ends.
                for index in unknown:
                    cells[index] = "drop-off edge"
            return cells

        placed = []
        for item in objects:
            dx, dy = item["x"] - x0, item["y"] - y0
            placed.append((dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw,
                           0.5 if item["kind"] == "person" else 1.5, item["kind"]))

        def profile(station):
            """{"left": cells, "right": cells} across the line there, with the tracked objects."""
            lines = {"left": across(station, 1.0), "right": across(station, -1.0)}
            for forward, left, radius, kind in placed:
                if abs(forward - station) > radius + 1.0:
                    continue
                for name, sign in (("left", 1.0), ("right", -1.0)):
                    for k in range(scan_cells):
                        if abs(sign * (k + 0.5) * step - left) <= radius + step / 2:
                            lines[name][k] = kind
            return lines

        def clearance(cells):
            """Free ground beyond the flank, in metres, and what ends it - (None, None) when nothing does."""
            for k in range(strip, scan_cells):
                if cells[k] is not None:
                    return max(0.0, k * step - half_width), cells[k]
            return None, None

        def tightest(stations):
            """The least clearance at each flank over those stations, and the least free width."""
            sides, width = {"left": None, "right": None}, None
            for at, station in stations:
                lines = profile(station)
                found = {name: clearance(lines[name]) for name in lines}
                for name, (metres, kind) in found.items():
                    if metres is not None and (sides[name] is None or math.floor(metres) < sides[name]["m"]):
                        sides[name] = {"m": math.floor(metres), "kind": kind, "at_m": at}
                if None not in (found["left"][0], found["right"][0]):
                    free = math.floor(found["left"][0] + found["right"][0] + 2 * half_width)
                    if width is None or free < width["m"]:
                        width = {"m": free, "at_m": at}
            return sides, width

        def way_past(first, direction, end):
            """Around what stands on the path: the gap at each side of it.
            {"left": {"gap_m", "open", "fits", "spare_m", "shift_m", "to"} or None, "right": ...}"""
            merged, blocked_once = {"left": [None] * scan_cells, "right": [None] * scan_cells}, False
            for offset in range(-2, 13, 2):   # from just before it to 12 m into it
                lines = profile(direction * (end + first["distance_m"] + offset))
                blocked = any(lines[name][k] in in_the_way for name in lines for k in range(strip))
                if blocked_once and not blocked:
                    break                     # the truck's strip is free again: past it
                if blocked or offset <= 0:
                    blocked_once = blocked_once or blocked
                    for name in lines:
                        merged[name] = [old if old is not None else new
                                        for old, new in zip(merged[name], lines[name])]
            if not blocked_once:
                return None
            # One line from far right (negative) to far left; the body is what
            # blocks the truck's strip, with everything joined on to it.
            line = merged["right"][::-1] + merged["left"]
            centre = scan_cells
            body = [index for index in range(centre - strip, centre + strip) if line[index] is not None]
            if not body:
                return None
            gaps = {}
            for name, start, move in (("left", max(body), 1), ("right", min(body), -1)):
                while 0 <= start + move < len(line) and line[start + move] is not None:
                    start += move
                index = start + move
                while 0 <= index < len(line) and line[index] is None:
                    index += move
                cells = abs(index - start) - 1
                if cells <= 0:
                    gaps[name] = None
                    continue
                gap = math.floor(cells * step)
                open_end = not 0 <= index < len(line)
                # The gap's near edge, in metres from the centreline towards that side.
                edge = ((start + 1 - centre) if move > 0 else (centre - start)) * step
                gaps[name] = {"gap_m": gap, "open": open_end,
                              "to": None if open_end else line[index],
                              "fits": gap >= 2 * half_width + 2 * self.pass_margin_m,
                              "spare_m": max(0, math.floor(gap - 2 * half_width)),
                              "shift_m": max(0, math.ceil(edge + self.pass_margin_m + half_width))}
            return gaps

        room = None
        if map_live and terrain is not None:
            body_line = [(0, station) for station in
                         [min(-rear_m + 2.0 * index, front_m) for index in range(int((front_m + rear_m) / 2.0) + 2)]]
            room = {"cell_m": terrain.cell_m, "scan_m": round(self.room_scan_m),
                    "beside": tightest(body_line)[0]}
            for side, direction, end in (("ahead", 1, front_m), ("behind", -1, rear_m)):
                path = paths[side]
                mapped = path["mapped_m"]
                hazards = [hazard for hazard in path["hazards"]
                           if mapped is None or hazard["distance_m"] <= mapped]
                first = hazards[0] if hazards else None
                reach = first["distance_m"] if first else mapped if mapped is not None else path["reach_m"]
                sides, width = tightest([(at, direction * (end + at))
                                         for at in range(0, max(1, int(reach)), 2)])
                room[side] = {"front_m": first["distance_m"] if first else None,
                              "kind": first["kind"] if first else None,
                              "upto_m": reach, "sides": sides, "width": width,
                              # Clearance alongside the truck and over the next few metres
                              # (not into what stands on the path: that is the distance in front).
                              "near": tightest(body_line + [(at, direction * (end + at))
                                                            for at in (0, 2, 4, 6) if at < max(1, reach)])[0],
                              # Nobody is driven round at close quarters: a person has to move first.
                              "past": way_past(first, direction, end)
                              if first and first["kind"] != "person" else None}

        terrain_near, cab_height = [], None
        if map_live and terrain is not None:
            for kind, (x, y) in terrain.nearest(x0, y0, self.terrain_range_m).items():
                distance, sector = relative(x, y)
                terrain_near.append({"kind": kind, "distance_m": distance, "sector": sector,
                                     "x": float(x), "y": float(y)})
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
                # Drop-offs at the truck's flanks: {"left": found or None, "right": ...}.
                "beside": beside, "side_scan_m": round(self.side_scan_m),
                # Room to manoeuvre (None without a live map): clearance at the
                # flanks, the free width ahead / behind, the way past an obstacle.
                "room": room,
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
        f"{round(vehicle.top_speed_turn_radius_m)} m at top speed. "
        + ("Standing still it can turn slowly on the spot." if vehicle.turns_on_the_spot
           else "It cannot turn on the spot."),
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
    if any(view["beside"].values()):
        kinds.add("drop-off edge")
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
        for flank, found in view["beside"].items():
            if found:
                facts.append({"m": found["distance_m"], "kind": "drop-off edge", "sides": {flank},
                              "text": f"drop-off edge beside the truck, {found['distance_m']} m "
                                      f"{SECTOR_WORDS[flank]}"})
    for item in view["objects"]:
        distance, _ = _shown_distance(item, view)
        facts.append({"m": distance, "kind": item["kind"], "sides": set(item["sector"].split("-")),
                      "text": f"{item['kind']}, {distance} m {SECTOR_WORDS[item['sector']]}"})
    return facts


def _clear_text(found, scan_m):
    return (f"{found['m']} m to the {found['kind']}" if found
            else f"nothing within {scan_m} m")


def _gap_text(name, gap, width_m):
    if gap is None:
        return f"on the {name.upper()}: no gap"
    extent = (f"at least {gap['gap_m']} m wide (open ground)" if gap["open"]
              else f"{gap['gap_m']} m wide, up to the {gap['to']}")
    if not gap["fits"]:
        return f"on the {name.upper()}: gap {extent} - too narrow for the truck"
    return (f"on the {name.upper()}: gap {extent} - the truck fits with {gap['spare_m']} m to spare; "
            f"move {gap['shift_m']} m to the {name}")


def room_lines(view, sides=("ahead", "behind")):
    """The room to manoeuvre as lines of text: clearance at the flanks, the
    free width along each way, and the way past what stands on the path."""
    room = view.get("room") if view else None
    if not room:
        return []
    scan = room["scan_m"]
    lines = [f"Room to manoeuvre (from the ground map, in {room['cell_m']:g} m cells: figures are "
             f"\"about\"; the truck is {view['width_m']} m wide):"]
    lines += [f"- {name.upper()} of the truck now: {_clear_text(room['beside'][name], scan)}"
              for name in ("left", "right")]
    for side in sides:
        way = room[side]
        for name in ("left", "right"):
            if way["sides"][name] and way["sides"][name]["m"] != (room["beside"][name] or {}).get("m"):
                lines.append(f"- {name.upper()} along the way {side}: tightest "
                             f"{_clear_text(way['sides'][name], scan)}")
        if way["width"]:
            lines.append(f"- narrowest free width {side}: {way['width']['m']} m")
        if way["past"]:
            lines += [f"- past the {way['kind']} {way['front_m']} m {side}, "
                      + _gap_text(name, way["past"][name], view["width_m"]) for name in ("left", "right")]
    return lines


def room_side_numbers(view, name):
    """The figures that belong to one side ("left" / "right") of the truck."""
    room = view.get("room") if view else None
    numbers = set()
    if room:
        groups = [room["beside"]] + [room[side][key] for side in ("ahead", "behind")
                                     for key in ("sides", "near")]
        numbers |= {group[name]["m"] for group in groups if group[name]}
        for side in ("ahead", "behind"):
            gap = (room[side]["past"] or {}).get(name)
            if gap:
                numbers |= {gap["gap_m"], gap["spare_m"], gap["shift_m"]}
    return {float(number) for number in numbers}


def room_numbers(view):
    """Every figure of the room to manoeuvre: widths and clearances, which
    belong to no single object's distance."""
    room = view.get("room") if view else None
    if not room:
        return set()
    numbers = set()
    for found in room["beside"].values():
        if found:
            numbers.add(found["m"])
    for side in ("ahead", "behind"):
        way = room[side]
        numbers |= {found["m"] for group in (way["sides"], way["near"]) for found in group.values() if found}
        if way["width"]:
            numbers.add(way["width"]["m"])
        for gap in (way["past"] or {}).values():
            if gap:
                numbers |= {gap["gap_m"], gap["spare_m"], gap["shift_m"]}
    return {float(number) for number in numbers}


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
    if view["map_live"] and wanted("terrain", "travel", "self"):
        lines.append(f"Ground at the truck's sides (checked {view['side_scan_m']} m out from each flank): "
                     + "; ".join(
                         f"a drop-off edge {found['distance_m']} m {SECTOR_WORDS[flank]}" if found
                         else f"no drop-off found {SECTOR_WORDS[flank]}"
                         for flank, found in view["beside"].items()) + ".")
    # Only when asked about: many figures, which a small model mixes up.
    if view["map_live"] and focus is not None and "room" in focus:
        lines += room_lines(view, [side for side in (view["where"], "behind" if view["where"] == "ahead" else "ahead")
                                   if side in focus or side == view["where"]])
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
