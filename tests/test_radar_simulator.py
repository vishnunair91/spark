import copy
import io
import json
import math
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

# The modules under test and scenarios/ are in the project folder, one level up.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Radar import Radar
from clustering import clustering as clustering_stage
from dataset_logger import DatasetLogger
from ground_filter import GroundFilter
import micro_doppler
from terrain_map import DRIVABLE, EDGE, OBSTACLE, PIT, SLOPE, TerrainMap, WALL
from tracker import Tracker
from radar_simulator import (
    MATERIALS, Scenario, Simulator, TRUCK_ACCEL_MPS2, TRUCK_BRAKE_MPS2, TRUCK_MAX_YAW_RATE_DEG_S,
    TRUCK_MIN_TURN_RADIUS_M, TRUCK_PIVOT_DEG_S, TRUCK_SPEED_MPS, TRUCK_STEER_RETURN_S, TRUCK_STEER_S,
    ground_height, load_scenarios, measurements, start_servers, turn_radius,
)
from scheduler import scheduler
from stream_reader import world_coordinates
import tuning


def simple_scenario(name="test"):
    return {
        "name": name,
        "seed": 123,
        "duration_s": 2,
        "radar": {
            "position_m": [0, 0, 0],
            "frame_rate_hz": 20,
            # Analytic fixture: tests assert exact per-reflector counts/values,
            # so the physical surface-occlusion model is disabled by default.
            "occlusion": False,
            "noise": {
                "range_std_m": 0, "azimuth_std_deg": 0,
                "elevation_std_deg": 0, "radial_velocity_std_mps": 0,
            },
        },
        "objects": [{
            "id": "target", "position_m": [10, 0, 0],
            "velocity_mps": [-1, 0, 0], "size_m": [1, 1, 1], "reflector_count": 20,
        }],
    }


class SchedulerTests(unittest.TestCase):
    @staticmethod
    def bare_instance():
        instance = scheduler.__new__(scheduler)
        instance.frame_queue = queue.Queue(maxsize=10)
        instance.dropped_frames = 0
        instance.on_pose = None
        instance.on_mount = None
        instance.on_points = None
        instance.on_scenario_change = None
        instance._scenario_epoch = None
        instance.simulator = SimpleNamespace(stop=threading.Event())
        instance.radar = SimpleNamespace(coordinates_queue=queue.Queue())
        return instance

    def test_scheduler_produces_coordinates_for_consumer(self):
        instance = self.bare_instance()
        instance.radar.coordinates_queue.put({
            "simulation_time_s": 0.05,
            "world_detections": [
                {"x_m": 1, "y_m": 2, "z_m": 3, "radial_velocity_mps": 4,
                 "signal_strength_rel": 0.9},
                {"x_m": 5, "y_m": 6, "z_m": 7, "radial_velocity_mps": 8},
            ],
        })
        producer = threading.Thread(target=instance.schedule_task)
        producer.start()
        try:
            record = instance.read_from_queue(timeout=1)
            # signal_strength_rel and rcs_rel ride along as the 5th/6th
            # elements (0.0 if absent).
            self.assertEqual(record, {0.05: [[1, 2, 3, 4, 0.9, 0.0], [5, 6, 7, 8, 0.0, 0.0]]})
            instance.frame_queue.task_done()
        finally:
            instance.simulator.stop.set()
            producer.join(timeout=2)
        self.assertFalse(producer.is_alive())

    def test_scenario_switch_fires_change_hook_once(self):
        instance = self.bare_instance()
        changes = []
        instance.on_scenario_change = lambda name, epoch: changes.append((name, epoch))
        detection = {"x_m": 1, "y_m": 2, "z_m": 3, "radial_velocity_mps": 0}
        for epoch, time_s in ((1, 0.05), (1, 0.10), (2, 0.15), (2, 0.20)):
            instance.radar.coordinates_queue.put({
                "simulation_time_s": time_s, "scenario": f"scene{epoch}",
                "scenario_epoch": epoch, "world_detections": [detection],
            })
        producer = threading.Thread(target=instance.schedule_task)
        producer.start()
        try:
            for _ in range(4):
                instance.read_from_queue(timeout=1)
                instance.frame_queue.task_done()
        finally:
            instance.simulator.stop.set()
            producer.join(timeout=2)
        # No hook call for the first epoch seen; exactly one on the switch.
        self.assertEqual(changes, [("scene2", 2)])

    def test_coordinates_are_available_to_another_thread(self):
        instance = scheduler.__new__(scheduler)
        instance.frame_queue = queue.Queue(maxsize=2)
        instance.dropped_frames = 0
        frames = [(0.05, [[1, 2, 3, 4]]), (0.1, [[5, 6, 7, 8]])]
        for simulation_time, coordinates in frames:
            instance._queue_frame(simulation_time, coordinates)

        received = []
        def consume():
            for _ in frames:
                received.append(instance.read_from_queue(timeout=1))
                instance.frame_queue.task_done()

        consumer = threading.Thread(target=consume)
        consumer.start()
        consumer.join(timeout=2)
        self.assertFalse(consumer.is_alive())
        self.assertEqual(received, [{t: coords} for t, coords in frames])
        self.assertEqual(instance.frame_queue.unfinished_tasks, 0)
        with self.assertRaises(queue.Empty):
            instance.read_from_queue(timeout=0)

    def test_full_queue_drops_oldest_frame(self):
        instance = scheduler.__new__(scheduler)
        instance.frame_queue = queue.Queue(maxsize=2)
        instance.dropped_frames = 0
        with self.assertLogs("scheduler", level="WARNING"):
            for simulation_time in (1, 2, 3):
                instance._queue_frame(simulation_time, [[0, 0, 0, 0]])
        self.assertEqual(instance.dropped_frames, 1)
        self.assertEqual([list(instance.read_from_queue(timeout=0)) for _ in range(2)],
                         [[2], [3]])
        instance.frame_queue.task_done()
        instance.frame_queue.task_done()
        self.assertEqual(instance.frame_queue.unfinished_tasks, 0)


def make_cluster(time_s, x, y, z=1.0, velocity=0.0, count=20, points=None):
    return {"label": 0, "is_noise": False, "count": count,
            "time_start_s": time_s - 0.5, "time_end_s": time_s + 0.5,
            "centroid_m": [x, y, z], "mean_radial_velocity_mps": velocity,
            "mean_probability": 1.0,
            "points": points or [[time_s, x, y, z, velocity]] * count}


class TerrainMapTests(unittest.TestCase):
    def setUp(self):
        self._fill_time = 0.0

    def fill(self, terrain, x, y, z, n=30, z_spread=0.0, snr=None, rcs=None):
        # Advance time per call: the map throttles learning per cell, and a
        # real stream never delivers two batches at the identical timestamp.
        self._fill_time += 0.2
        extra = [] if snr is None else ([snr] if rcs is None else [snr, rcs])
        rows = [[self._fill_time, x + 0.1 * (i % 5), y + 0.1 * (i % 7),
                 z + z_spread * (i % 5) / 4, 0.0] + extra
                for i in range(n)]
        terrain.observe(rows)

    @staticmethod
    def categories(terrain):
        snapshot = terrain.snapshot()
        return {(x, y): category for x, y, _, category in snapshot["cells"]}

    def test_flat_ground_is_drivable_and_sparse_cells_are_unknown(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0)
        self.fill(terrain, 6, 2, 0.0)
        self.fill(terrain, 10, 2, 0.0, n=5)  # too few observations
        categories = self.categories(terrain)
        self.assertEqual(categories[(2.0, 2.0)], DRIVABLE)
        self.assertEqual(categories[(6.0, 2.0)], DRIVABLE)
        self.assertNotIn((10.0, 2.0), categories)

    def test_tall_returns_classify_as_wall(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, z_spread=6.0)  # returns from 0 up the face
        self.assertEqual(self.categories(terrain)[(2.0, 2.0)], WALL)

    def test_cell_statistics_follow_its_newest_samples_only(self):
        # Each cell keeps a rolling window of heights: once newer samples push
        # the old ones out the cell is reclassified, while a cell that received
        # nothing since the previous snapshot keeps its classification.
        terrain = TerrainMap(cell_m=4, per_cell_cap=40)
        self.fill(terrain, 2, 2, 0.0, z_spread=6.0)
        self.fill(terrain, 6, 2, 0.0)
        self.assertEqual(self.categories(terrain), {(2.0, 2.0): WALL, (6.0, 2.0): DRIVABLE})
        for _ in range(3):  # 90 newer flat samples overwrite the 40-sample window
            self.fill(terrain, 2, 2, 0.0)
        snapshot = terrain.snapshot()
        cells = {(x, y): (z, category) for x, y, z, category in snapshot["cells"]}
        self.assertEqual(cells[(2.0, 2.0)], (0.0, DRIVABLE))
        self.assertEqual(cells[(6.0, 2.0)], (0.0, DRIVABLE))

    def test_map_age_tracks_first_observation(self):
        terrain = TerrainMap(cell_m=4)
        self.assertIsNone(terrain.map_age_s(2, 2, now=10.0))  # never seen
        terrain.observe([[10.0, 2.0, 2.0, 0.0, 0.0]])
        self.assertAlmostEqual(terrain.map_age_s(2, 2, now=10.0), 0.0)
        self.assertAlmostEqual(terrain.map_age_s(2, 2, now=14.5), 4.5)
        # Re-observing does not refresh the birth time.
        terrain.observe([[14.0, 2.0, 2.0, 0.0, 0.0]])
        self.assertAlmostEqual(terrain.map_age_s(2, 2, now=14.5), 4.5)
        terrain.reset()
        self.assertIsNone(terrain.map_age_s(2, 2, now=15.0))

    def test_snapshot_reports_seconds_since_each_cell_was_last_seen(self):
        terrain = TerrainMap(cell_m=4)
        terrain.observe([[10.0, 2.0, 2.0, 0.0, 0.0]] * 25)
        terrain.observe([[14.0, 6.0, 2.0, 0.0, 0.0]] * 25)
        snapshot = terrain.snapshot()
        seen = {(x, y): s for (x, y, _, _), s in zip(snapshot["cells"], snapshot["seen_s"])}
        self.assertEqual(seen, {(2.0, 2.0): 4.0, (6.0, 2.0): 0.0})

    def test_bright_cell_in_wall_chain_is_a_machine(self):
        # A metal machine parked against a rock wall merges geometrically into
        # the WALL chain - but it returns far more energy. The reflectivity
        # split relabels the bright cell OBSTACLE.
        terrain = TerrainMap(cell_m=4, obstacle_min_samples=30)
        for index in range(10):  # chain longer than obstacle_max_cells
            snr = 3.0 if index == 5 else 1.0
            self.fill(terrain, 2 + 4 * index, 2, 0.0, z_spread=6.0, snr=snr)
        categories = self.categories(terrain)
        self.assertEqual(categories[(22.0, 2.0)], OBSTACLE)
        self.assertEqual(categories[(2.0, 2.0)], WALL)
        self.assertEqual(categories[(38.0, 2.0)], WALL)

    def test_rcs_split_is_immune_to_range_falloff(self):
        # Received strength falls with range, so the near end of a long wall is
        # always "brighter" than the far end. RCS is range-compensated: a flat
        # RCS profile must yield NO machines even with a steep strength
        # gradient, while one high-RCS cell is still split out.
        terrain = TerrainMap(cell_m=4)
        for index in range(10):
            snr = 4.0 / (1 + index)  # misleading range falloff
            self.fill(terrain, 2 + 4 * index, 2, 0.0, z_spread=6.0, snr=snr, rcs=1.0)
        categories = self.categories(terrain)
        self.assertTrue(all(categories[(2.0 + 4 * i, 2.0)] == WALL for i in range(10)))
        terrain = TerrainMap(cell_m=4, obstacle_min_samples=30)
        for index in range(10):
            snr = 4.0 / (1 + index)
            self.fill(terrain, 2 + 4 * index, 2, 0.0, z_spread=6.0,
                      snr=snr, rcs=3.0 if index == 5 else 1.0)
        categories = self.categories(terrain)
        self.assertEqual(categories[(22.0, 2.0)], OBSTACLE)
        self.assertEqual(categories[(2.0, 2.0)], WALL)

    def _pothole_map(self, center_z):
        # 3x3 of observed ground with a center cell at center_z: a pit when
        # center_z is clearly below, level terrain when equal.
        terrain = TerrainMap(cell_m=4)
        for _ in range(2):
            for cx in (2, 6, 10):
                for cy in (2, 6, 10):
                    self.fill(terrain, cx, cy, center_z if (cx, cy) == (6, 6) else 0.0)
        return terrain

    def test_basin_below_surroundings_is_a_pit(self):
        categories = self.categories(self._pothole_map(center_z=-2.5))
        self.assertEqual(categories[(6.0, 6.0)], PIT)
        # Ring cells border the basin, so SLOPE is legitimate there too.
        self.assertIn(categories[(2.0, 2.0)], (DRIVABLE, SLOPE))
        # Depth is published through the cell's ground height: the viewer
        # computes (border ground - floor) from these values.
        snapshot = self._pothole_map(center_z=-2.5).snapshot()
        floor = {(x, y): z for x, y, z, c in snapshot["cells"]}[(6.0, 6.0)]
        self.assertAlmostEqual(floor, -2.5, delta=0.1)

    def test_shallow_dip_is_not_a_pit(self):
        # Below the pit_min_depth_m threshold: normal terrain, not a hazard.
        categories = self.categories(self._pothole_map(center_z=-0.5))
        self.assertEqual(categories[(6.0, 6.0)], DRIVABLE)

    def test_doppler_guard_void_below_ground(self):
        # Mirror ghosts carry convincing Doppler but live below the surface,
        # where nothing real can move - the residual guard must not save them.
        terrain = TerrainMap(cell_m=4)
        for _ in range(2):
            self.fill(terrain, 2, 2, 0.0, z_spread=0.3)
        terrain.snapshot()
        rows = [[9.0, 2.0, 2.0, -1.0, 3.0],   # "moving" below ground: ghost
                [9.1, 2.0, 2.0, 1.5, 3.0]]    # moving above ground: person
        survivors = terrain.residual(rows, radar_position=(0, 0, 4),
                                     radar_velocity=(0, 0, 0))
        self.assertEqual([row[3] for row in survivors], [1.5])

    def test_gentle_rise_classifies_as_slope(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0)
        self.fill(terrain, 6, 2, 1.5)  # tan = 1.5/4 ~ 21 deg: between 15 and 40
        categories = self.categories(terrain)
        self.assertEqual(categories[(2.0, 2.0)], SLOPE)
        self.assertEqual(categories[(6.0, 2.0)], SLOPE)

    def test_bench_drop_marks_high_side_as_edge(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0)
        self.fill(terrain, 6, 2, -4.0)  # bench below
        categories = self.categories(terrain)
        self.assertEqual(categories[(2.0, 2.0)], EDGE)
        self.assertNotEqual(categories[(6.0, 2.0)], EDGE)

    def test_smooth_steep_slope_is_slope_not_wall(self):
        # ~32 deg loose-ground slope: in-cell span exceeds wall_height, but a
        # planar slope at the measured gradient explains it -> SLOPE, not WALL.
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, z_spread=2.5)
        self.fill(terrain, 6, 2, -2.5, z_spread=2.5)
        self.fill(terrain, 10, 2, -5.0, z_spread=2.5)
        self.assertEqual(self.categories(terrain)[(6.0, 2.0)], SLOPE)

    def test_continuous_steep_slope_is_not_peppered_with_edges(self):
        # Neighbor ground drops >= edge_drop, but the cell itself is mid-slope
        # (large own span), so it is not a bench lip.
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, z_spread=3.2)
        self.fill(terrain, 6, 2, -3.2, z_spread=3.2)
        self.fill(terrain, 10, 2, -6.4, z_spread=3.2)
        self.assertEqual(self.categories(terrain)[(6.0, 2.0)], SLOPE)

    def test_parked_vehicle_island_becomes_obstacle_and_survives_residual(self):
        terrain = TerrainMap(cell_m=4)
        for x in (2, 6, 10):
            for y in (2, 6, 10):
                self.fill(terrain, x, y, 0.0)        # flat yard all around
        self.fill(terrain, 6, 6, 0.0, z_spread=4.0)  # truck-height returns, centre cell
        # A thinly sampled island is still a WALL hazard: far-field fragments
        # look exactly like this, so the OBSTACLE verdict waits for evidence.
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], WALL)
        for _ in range(4):                           # 150 samples: a real object
            self.fill(terrain, 6, 6, 0.0, z_spread=4.0)
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], OBSTACLE)
        # Unlike WALL, an OBSTACLE clamps at ground: its returns keep flowing
        # to clustering instead of being absorbed into the static map.
        survivors = terrain.residual([[1.0, 6.0, 6.0, 3.0, 0.0]])
        self.assertEqual(len(survivors), 1)

    def test_long_berm_stays_wall(self):
        terrain = TerrainMap(cell_m=4)
        for i in range(12):                          # 48 m wall chain
            self.fill(terrain, 2 + 4 * i, 2, 0.0, z_spread=6.0)
            self.fill(terrain, 2 + 4 * i, 6, 0.0)    # open ground alongside
        self.assertEqual(self.categories(terrain)[(22.0, 2.0)], WALL)

    def test_wall_fragment_in_patchy_coverage_is_not_an_obstacle(self):
        # A tall fragment with mostly unobserved surroundings is likely a
        # partially seen bench face, not a parked machine: it must stay WALL.
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 6, 6, 0.0, z_spread=6.0)  # lone tall cell
        self.fill(terrain, 2, 6, 0.0)                # single known neighbor
        # Other three neighbors stay unknown -> unknown border majority.
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], WALL)

    def test_wall_fragment_amid_slope_is_not_an_obstacle(self):
        # A tall fragment surrounded by observed slope is pit-wall terrain
        # (machines park on flat ground), so it must stay WALL.
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 6, 6, 0.0, z_spread=6.0)       # tall centre cell
        for x, y, z in ((2, 6, 1.5), (10, 6, -1.5), (6, 2, 1.5), (6, 10, -1.5)):
            self.fill(terrain, x, y, z)                   # sloped surroundings
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], WALL)

    def test_bench_face_between_flat_terraces_is_not_an_obstacle(self):
        # A cell straddling a 4 m bench face tops out level with the upper
        # terrace: no rise above surrounding ground, so it is terrain.
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 6, 6, 0.0, z_spread=4.0)       # the face cell
        self.fill(terrain, 2, 6, 4.0)                     # upper flat bench
        self.fill(terrain, 10, 6, 0.0)                    # lower flat bench
        self.fill(terrain, 6, 2, 4.0)
        self.fill(terrain, 6, 10, 0.0)
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], WALL)

    def yard(self, terrain, columns, rows, skip=()):
        for x in columns:
            for y in rows:
                if (x, y) not in skip:
                    self.fill(terrain, x, y, 0.0)

    def test_object_that_hides_its_own_ground_stands_on_the_ground_around_it(self):
        # Of a machine the radar often gets the body and nothing of the ground
        # under it, so the lowest height in its cells lies on the machine. It
        # is an object all the same, and its echoes are judged against the
        # ground seen around it.
        terrain = TerrainMap(cell_m=4)
        body = [(10, 10), (14, 10)]
        self.yard(terrain, (2, 6, 10, 14, 18, 22), (2, 6, 10, 14, 18), skip=body)
        for _ in range(5):
            for x, y in body:
                self.fill(terrain, x, y, 6.0, z_spread=1.0)
        categories = self.categories(terrain)
        self.assertEqual([categories[(10.0, 10.0)], categories[(14.0, 10.0)]], [OBSTACLE, OBSTACLE])
        survivors = terrain.residual([[9.0, 10.0, 10.0, 3.0, 0.0], [9.0, 10.0, 10.0, 0.2, 0.0]])
        self.assertEqual([row[3] for row in survivors], [3.0])

    def test_truck_seen_over_a_berm_is_an_object_and_the_berm_is_not(self):
        terrain = TerrainMap(cell_m=4)
        for i in range(12):
            self.fill(terrain, 2 + 4 * i, 2, 0.0)                 # the road
            self.fill(terrain, 2 + 4 * i, 6, 0.0, z_spread=3.0)   # a 3 m berm along it
        for _ in range(5):
            for x in (18, 22):                                    # behind it, only what
                self.fill(terrain, x, 10, 3.0, z_spread=4.0)      # shows above the berm
        categories = self.categories(terrain)
        self.assertEqual([categories[(18.0, 10.0)], categories[(22.0, 10.0)]], [OBSTACLE, OBSTACLE])
        self.assertEqual(categories[(2.0, 6.0)], WALL)
        self.assertNotIn(OBSTACLE, [categories[(2.0 + 4 * i, 6.0)] for i in range(12)])
        self.assertEqual(len(terrain.residual([[9.0, 18.0, 10.0, 5.0, 0.0]])), 1)

    def test_berm_with_a_gap_in_its_coverage_is_still_one_berm(self):
        # Where two radar fans do not quite meet, a stretch of berm is never
        # seen. The short piece on this side of the gap is not a boulder.
        terrain = TerrainMap(cell_m=4)
        for i in range(12):
            self.fill(terrain, 2 + 4 * i, 2, 0.0)
            if i != 3:
                for _ in range(5):
                    self.fill(terrain, 2 + 4 * i, 6, 0.0, z_spread=3.0)
        categories = self.categories(terrain)
        self.assertEqual([categories[(2.0 + 4 * i, 6.0)] for i in (0, 1, 2)], [WALL, WALL, WALL])

    def test_object_stays_an_object_when_terrain_is_mapped_beside_it_later(self):
        body = [(10, 10), (14, 10)]

        def machine(terrain):
            self.yard(terrain, (2, 6, 10, 14), (2, 6, 10, 14, 18), skip=body)
            for _ in range(5):
                for x, y in body:
                    self.fill(terrain, x, y, 6.0, z_spread=1.0)

        def face(terrain):
            for y in (6, 10, 14):
                self.fill(terrain, 18, y, 0.0, z_spread=9.0)

        terrain = TerrainMap(cell_m=4)
        machine(terrain)
        self.assertEqual(self.categories(terrain)[(10.0, 10.0)], OBSTACLE)
        machine(terrain)                              # it stands there for a while
        face(terrain)                                 # a third of what is around it is higher now
        self.assertEqual(self.categories(terrain)[(10.0, 10.0)], OBSTACLE)
        # Met for the first time against that face, it is not taken for an object.
        terrain = TerrainMap(cell_m=4)
        face(terrain)
        machine(terrain)
        self.assertNotEqual(self.categories(terrain)[(10.0, 10.0)], OBSTACLE)

    def test_person_whose_ground_is_not_seen_is_kept_and_is_no_hazard_cell(self):
        # Ground echoes are sparse: a cell can hold a person standing still
        # and nothing else. The person must not become that cell's ground.
        terrain = TerrainMap(cell_m=4)
        self.yard(terrain, (2, 6, 10), (2, 6, 10), skip=[(6, 6)])
        for _ in range(5):
            self.fill(terrain, 6, 6, 0.9, z_spread=0.8)
        self.assertEqual(self.categories(terrain)[(6.0, 6.0)], DRIVABLE)
        self.assertEqual(len(terrain.residual([[9.0, 6.0, 6.0, 1.2, 0.0]])), 1)

    def test_people_spread_wider_than_a_machine_are_not_removed_as_one_big_obstacle(self):
        # Several people (or a person beside a container) form a patch too
        # large to be a machine. That must never remove more than before.
        terrain = TerrainMap(cell_m=4)
        crowd = [(x, y) for x in (10, 14, 18, 22, 26) for y in (10, 14, 18, 22)]
        self.yard(terrain, range(2, 38, 4), range(2, 34, 4), skip=crowd)
        for _ in range(5):
            for x, y in crowd:
                self.fill(terrain, x, y, 0.0, z_spread=1.8)
        terrain.snapshot()
        self.assertEqual(len(terrain.residual([[9.0, 18.0, 14.0, 1.2, 0.0]])), 1)

    def test_obstacle_larger_than_a_machine_stays_out_of_the_object_stream(self):
        # A building is an obstacle on the map, but its echoes are not passed
        # on to be clustered: 20 m by 8 m is no machine.
        terrain = TerrainMap(cell_m=4)
        roof = [(x, y) for x in (10, 14, 18, 22, 26) for y in (10, 14)]
        self.yard(terrain, range(2, 38, 4), range(2, 26, 4), skip=roof)
        for _ in range(5):
            for x, y in roof:
                self.fill(terrain, x, y, 6.0, z_spread=1.0)
        categories = self.categories(terrain)
        self.assertTrue(all(categories[(float(x), float(y))] == OBSTACLE for x, y in roof))
        survivors = terrain.residual([[9.0, 18.0, 10.0, 3.0, 0.0], [9.0, 18.0, 10.0, 9.0, 0.0]])
        self.assertEqual([row[3] for row in survivors], [9.0])

    def test_doppler_guard_keeps_walker_beside_wall(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, z_spread=6.0)  # wall cell clamps to its top
        terrain.snapshot()
        static_radar = ((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
        walker = [1.0, 2.0, 2.0, 1.2, 1.1]   # person-height, moving 1.1 m/s
        still = [1.0, 2.0, 2.0, 1.2, 0.0]    # same spot, static -> wall return
        self.assertEqual(len(terrain.residual([walker], *static_radar)), 1)
        self.assertEqual(len(terrain.residual([still], *static_radar)), 0)

    def test_doppler_guard_compensates_ego_motion(self):
        terrain = TerrainMap(cell_m=4)
        for x in (38, 42, 46):
            self.fill(terrain, x, 2, 0.0)
        terrain.snapshot()
        position, velocity = (0.0, 2.0, 2.0), (2.0, 0.0, 0.0)  # driving +x at 2 m/s
        # Static ground ahead measures v = -(v_ego . u) ~ -2: explained, dropped.
        static_ground = [1.0, 42.0, 2.0, 0.1, -2.0]
        # A worker ahead walking toward the truck measures a different Doppler: kept.
        worker = [1.0, 42.0, 2.0, 0.1, -3.5]
        self.assertEqual(len(terrain.residual([static_ground], position, velocity)), 0)
        self.assertEqual(len(terrain.residual([worker], position, velocity)), 1)

    def test_residual_fails_open_before_first_snapshot(self):
        terrain = TerrainMap(cell_m=4)
        rows = [[0.0, 2.0, 2.0, 0.1, 0.0]]
        self.assertEqual(terrain.residual(rows), rows)

    def test_residual_drops_known_ground_but_keeps_objects_and_unknown_cells(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0)
        terrain.snapshot()  # refresh the learned surface
        rows = [[1.0, 2.0, 2.0, 0.2, 0.0],    # on the learned road -> explained
                [1.0, 2.0, 2.0, 1.4, 0.0],    # person-height above road -> kept
                [1.0, 50.0, 50.0, 0.0, 0.0]]  # unmapped cell -> kept (fail open)
        survivors = terrain.residual(rows)
        self.assertEqual(survivors, rows[1:])

    def test_residual_suppresses_wall_faces_up_to_their_top(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, z_spread=6.0)  # wall cell: returns 0..6 m
        terrain.snapshot()
        rows = [[1.0, 2.0, 2.0, 3.0, 0.0],   # mid-face return -> explained
                [1.0, 2.0, 2.0, 8.0, 0.0]]   # well above the wall top -> kept
        survivors = terrain.residual(rows)
        self.assertEqual(survivors, [rows[1]])

    def test_residual_keeps_stationary_person_on_flat_ground_indefinitely(self):
        terrain = TerrainMap(cell_m=4)
        self.fill(terrain, 2, 2, 0.0, n=200)
        # A person stands in the cell long enough to enter the map's buckets.
        person = [[0.0, 2.0, 2.0, 1.0 + 0.7 * (i % 2), 0.0] for i in range(40)]
        terrain.observe(person)
        terrain.snapshot()
        # Flat cells clamp at ground, not top, so the person still survives.
        survivors = terrain.residual([[1.0, 2.0, 2.0, 1.5, 0.0]])
        self.assertEqual(len(survivors), 1)


class DatasetLoggerTests(unittest.TestCase):
    def make_logger(self):
        logger = DatasetLogger(path="unused")
        logger._file = io.StringIO()
        logger.set_scene([
            {"id": "worker_01", "kind": "worker", "size_m": [0.6, 0.6, 1.8]},
            {"id": "haul_truck_01", "kind": "haul_truck", "size_m": [11, 6, 7]},
        ])
        logger.ingest_truth(1.0, [
            {"id": "worker_01", "position_m": [10, 5, 1], "velocity_mps": [1, 0, 0]},
            {"id": "haul_truck_01", "position_m": [50, 0, 3], "velocity_mps": [0, 0, 0]},
        ])
        return logger

    def samples(self, logger):
        return [json.loads(line) for line in logger._file.getvalue().splitlines()]

    def test_clusters_labeled_by_truth_match_and_distance(self):
        logger = self.make_logger()
        logger.log_clusters([make_cluster(1.0, 10.2, 5.1),      # on the worker
                             make_cluster(1.0, 200.0, 200.0)])  # empty desert
        human, clutter = self.samples(logger)
        self.assertEqual((human["label"], human["object_id"]), ("human", "worker_01"))
        self.assertLess(human["match_distance_m"], 1.0)
        self.assertEqual((clutter["label"], clutter["object_id"]), ("clutter", None))
        self.assertIn("mean_snr", human["features"])

    def test_cluster_of_ghost_returns_is_labeled_ghost(self):
        logger = self.make_logger()
        ghost_rows = [[30.0 + 0.1 * i, 2.0, -1.0, 0.0, 0.1] for i in range(10)]
        logger.observe_ghosts(1.0, ghost_rows)
        points = [[1.0, r[0], r[1], r[2], 0.0, 0.1] for r in ghost_rows]
        logger.log_clusters([make_cluster(1.0, 30.5, 2.0, points=points)])
        self.assertEqual(self.samples(logger)[0]["label"], "ghost")

    def test_tracks_and_map_components_labeled(self):
        logger = self.make_logger()
        logger.log_tracks([{"track_id": 7, "position_m": [49.5, 0.3, 3.0],
                            "velocity_mps": [0.1, 0.0], "speed_mps": 0.1,
                            "hits": 5, "misses": 0, "age_windows": 6, "confirmed": True,
                            "coasting": False, "ghost_suspect": False, "count": 40,
                            "time_s": 1.0}])
        # Obstacle island over the truck; wall chain far from any object.
        logger.log_terrain({"cell_m": 4.0, "cells": [
            [50.0, 2.0, 0.0, 5], [50.0, -2.0, 0.0, 5],
            [120.0, 80.0, -8.0, 3], [124.0, 80.0, -8.0, 3],
        ]})
        track, island, wall = self.samples(logger)
        self.assertEqual((track["kind"], track["label"]), ("track", "machine"))
        self.assertEqual((island["kind"], island["label"]), ("map_component", "machine"))
        self.assertEqual(island["features"]["cell_count"], 2)
        self.assertEqual(wall["label"], "terrain")


class ObjectClassifierTests(unittest.TestCase):
    class StubModel:
        classes_ = np.array(["clutter", "human", "machine"])

        def predict_proba(self, vectors):
            # High SNR -> machine, moving -> human, else clutter.
            rows = []
            for vector in vectors:
                if vector[9] > 0.8:        # mean_snr feature
                    rows.append([0.1, 0.1, 0.8])
                elif vector[7] > 0.5:      # abs velocity feature
                    rows.append([0.2, 0.7, 0.1])
                else:
                    rows.append([0.6, 0.3, 0.1])
            return np.asarray(rows)

    def stub_classifier(self):
        from object_classifier import ObjectClassifier
        instance = ObjectClassifier.__new__(ObjectClassifier)
        instance.model = self.StubModel()
        instance.classes = list(self.StubModel.classes_)
        return instance

    def test_classify_attaches_labels_and_skips_noise(self):
        points = [[1.0, 10, 5, 1, 0.0, 1.2]] * 10
        clusters = [{**make_cluster(1.0, 10, 5, points=points), "mean_snr": 1.2},
                    {**make_cluster(1.0, 0, 0), "is_noise": True}]
        self.stub_classifier().classify(clusters, vehicle_position=(0, 0, 2))
        self.assertEqual(clusters[0]["class"], "machine")
        self.assertIn("class_probs", clusters[0])
        self.assertNotIn("class", clusters[1])

    def test_track_labels_stabilize_by_temporal_fusion(self):
        from object_classifier import TrackLabelAggregator
        aggregator = TrackLabelAggregator()
        track = {"track_id": 1, "position_m": [10, 5, 1]}
        # Four windows say machine, one noisy window says clutter.
        votes = ["machine"] * 2 + ["clutter"] + ["machine"] * 2
        for winner in votes:
            probs = {"clutter": 0.2, "human": 0.1, "machine": 0.2}
            probs[winner] = 0.7
            cluster = {**make_cluster(1.0, 10.2, 5.1), "class_probs": probs}
            aggregator.update([track], [cluster])
        self.assertEqual(track["class"], "machine")
        self.assertGreater(track["class_confidence"], 0.5)
        # Dropped tracks are forgotten.
        aggregator.update([], [])
        self.assertEqual(aggregator._scores, {})

    def test_gait_confirmation_boosts_human_label(self):
        from object_classifier import TrackLabelAggregator
        aggregator = TrackLabelAggregator()
        track = {"track_id": 1, "position_m": [10, 5, 1], "gait_confirmed": True}
        # The shape classifier is mildly wrong (rock); gait evidence wins.
        for _ in range(4):
            cluster = {**make_cluster(1.0, 10.2, 5.1),
                       "class_probs": {"rock": 0.4, "human": 0.3, "clutter": 0.3}}
            aggregator.update([track], [cluster])
        self.assertEqual(track["class"], "human")

    def test_significance_alarm_policy(self):
        from object_classifier import TrackLabelAggregator
        aggregator = TrackLabelAggregator()

        def window(probs, **extra):
            track = {"track_id": 1, "position_m": [10, 5, 1], "speed_mps": 0.0, **extra}
            cluster = {**make_cluster(1.0, 10.2, 5.1), "class_probs": probs}
            aggregator.update([track], [cluster])
            return track

        # Static track with a sustained confident clutter verdict: suppressed.
        for _ in range(5):
            track = window({"clutter": 0.9, "human": 0.05, "machine": 0.05})
        self.assertFalse(track["significant"])
        # Static confidently-labeled machine: significant only after 3 windows.
        aggregator = TrackLabelAggregator()
        seen = [window({"machine": 0.8, "clutter": 0.2})["significant"] for _ in range(4)]
        self.assertEqual(seen, [False, False, True, True])
        # Motion always wins, whatever the label says.
        aggregator = TrackLabelAggregator()
        track = window({"clutter": 1.0}, speed_mps=1.5)
        self.assertTrue(track["significant"])
        # Gait confirmation always wins.
        aggregator = TrackLabelAggregator()
        track = window({"clutter": 1.0}, gait_confirmed=True)
        self.assertTrue(track["significant"])


class PointNetTests(unittest.TestCase):
    def test_cluster_to_tensor_pads_and_subsamples(self):
        from pointnet_classifier import MAX_POINTS, cluster_to_tensor
        sparse = [[0.0, 10 + i * 0.1, 5.0, 1.0, 0.5, 2.0] for i in range(7)]
        tensor = cluster_to_tensor(sparse, [10.3, 5.0, 1.0])
        self.assertEqual(tensor.shape, (MAX_POINTS, 5))
        # Centered on the centroid: mean x offset near zero.
        self.assertLess(abs(tensor[:, 0].mean()), 0.5)
        dense = [[0.0, 10 + i * 0.01, 5.0, 1.0, 0.5, 2.0] for i in range(600)]
        self.assertEqual(cluster_to_tensor(dense, [13, 5, 1]).shape, (MAX_POINTS, 5))

    def test_model_roundtrip_classifies_clusters(self):
        import torch
        from pointnet_classifier import PointNetObjectClassifier, build_model
        classes = ["clutter", "human", "machine"]
        model = build_model(len(classes))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pointnet.pt"
            torch.save({"classes": classes, "state_dict": model.state_dict()}, path)
            classifier = PointNetObjectClassifier(str(path))
        cluster = make_cluster(1.0, 10, 5, velocity=1.2)
        noise = {**make_cluster(1.0, 0, 0), "is_noise": True, "label": -1}
        result = classifier.classify([cluster, noise])
        self.assertIn(cluster["class"], classes)
        self.assertAlmostEqual(sum(cluster["class_probs"].values()), 1.0, places=2)
        self.assertNotIn("class", noise)  # noise is never labeled

    def test_hybrid_blend_handles_weights_and_class_orders(self):
        from object_classifier import blend_probabilities
        # Different class orders, one label unique to each model.
        blended = blend_probabilities(["human", "rock"], [0.8, 0.2], 0.25,
                                      ["rock", "human", "ghost"], [0.5, 0.3, 0.2])
        self.assertAlmostEqual(blended["human"], 0.25 * 0.8 + 0.75 * 0.3)
        self.assertAlmostEqual(blended["rock"], 0.25 * 0.2 + 0.75 * 0.5)
        self.assertAlmostEqual(blended["ghost"], 0.75 * 0.2)
        self.assertAlmostEqual(sum(blended.values()), 1.0)
        # Weight extremes reduce to the single models.
        only_a = blend_probabilities(["human"], [1.0], 1.0, ["rock"], [1.0])
        self.assertEqual(only_a["rock"], 0.0)
        self.assertEqual(only_a["human"], 1.0)


class MicroDopplerTests(unittest.TestCase):
    @staticmethod
    def history(seconds=3.0, torso_v=1.3, limb_amp=1.8, stride_hz=1.4, window_s=0.5):
        """Synthetic track point history: rigid torso + two antiphase limbs."""
        windows = []
        t = 0.0
        while t < seconds:
            points = []
            for k in range(int(window_s * 20)):
                now = t + k / 20.0
                swing = limb_amp * math.sin(2 * math.pi * stride_hz * now)
                for _ in range(5):
                    points.append([now, 10.0, 5.0, 1.0, torso_v, 1.0])
                points.append([now, 10.0, 5.0, 0.5, torso_v + swing, 1.0])
                points.append([now, 10.0, 5.0, 0.5, torso_v - swing, 1.0])
            windows.append((t, points))
            t += window_s
        return windows

    def test_walking_human_signature_is_recognized(self):
        result = micro_doppler.analyze(self.history())
        self.assertIsNotNone(result)
        self.assertTrue(result["human_like"])
        # Limbs swing forward AND back each stride: cadence = 2x stride rate.
        self.assertAlmostEqual(result["cadence_hz"], 2.8, delta=0.5)
        self.assertGreater(result["doppler_spread_mps"], 0.5)

    def test_rigid_machine_is_not_gait_confirmed(self):
        result = micro_doppler.analyze(self.history(limb_amp=0.0, torso_v=2.0))
        self.assertIsNotNone(result)
        self.assertFalse(result["human_like"])
        self.assertLess(result["doppler_spread_mps"], 0.1)

    def test_short_history_returns_none(self):
        self.assertIsNone(micro_doppler.analyze(self.history(seconds=0.5)))

    def test_tracker_emits_gait_fields(self):
        tracker = Tracker()
        windows = self.history(seconds=4.0)
        tracks = []
        for time_s, points in windows:
            cluster = make_cluster(time_s, 10.0, 5.0, velocity=1.3)
            cluster["points"] = points
            cluster["count"] = len(points)
            tracks = tracker.update([cluster], vehicle_position=(0, 0, 4))
        self.assertTrue(tracks and tracks[0]["gait_confirmed"])
        self.assertAlmostEqual(tracks[0]["micro_doppler"]["cadence_hz"], 2.8, delta=0.5)


class TrackerTests(unittest.TestCase):
    def test_moving_object_gets_one_persistent_confirmed_track(self):
        tracker = Tracker()
        ids = set()
        for step in range(6):
            tracks = tracker.update([make_cluster(step * 1.0, 10 + step * 1.2, 5.0, velocity=1.2)],
                                    vehicle_position=(0, 0, 4))
            ids.update(t["track_id"] for t in tracks)
        self.assertEqual(len(ids), 1)
        final = tracks[0]
        self.assertTrue(final["confirmed"])
        self.assertFalse(final["ghost_suspect"])
        self.assertAlmostEqual(final["position_m"][0], 10 + 5 * 1.2, delta=1.0)
        self.assertAlmostEqual(final["velocity_mps"][0], 1.2, delta=0.5)

    def test_flickering_clutter_is_never_confirmed(self):
        tracker = Tracker()
        # One-off clusters at random, far-apart spots never repeat.
        spots = [(40, 30), (-25, 60), (70, -45), (-60, -10), (15, 80), (90, 20)]
        for step, (x, y) in enumerate(spots):
            tracks = tracker.update([make_cluster(step * 1.0, x, y)])
            self.assertEqual(tracks, [])

    def test_track_coasts_through_missed_windows(self):
        tracker = Tracker()
        tracker.update([make_cluster(0.0, 10, 5, velocity=1.0)])
        tracker.update([make_cluster(1.0, 11, 5, velocity=1.0)])
        tracks = tracker.update([make_cluster(2.0, 12, 5, velocity=1.0)])
        self.assertTrue(tracks[0]["confirmed"])
        # Object misses two windows: track survives, coasting on prediction.
        tracks = tracker.update([make_cluster(3.0, 500, 500)])
        self.assertTrue(any(t["coasting"] for t in tracks))
        tracks = tracker.update([make_cluster(4.0, 500, 500)])
        survivor = [t for t in tracks if t["coasting"]][0]
        self.assertGreater(survivor["position_m"][0], 12)  # prediction kept moving
        # Reappears near the prediction: same identity resumes.
        tracks = tracker.update([make_cluster(5.0, 15, 5, velocity=1.0)])
        resumed = [t for t in tracks if not t["coasting"]]
        self.assertEqual(resumed[0]["track_id"], survivor["track_id"])

    def test_track_deleted_after_max_misses(self):
        tracker = Tracker(max_misses=2)
        for step in range(3):
            tracker.update([make_cluster(step * 1.0, 10, 5)])
        for step in range(3, 7):
            tracks = tracker.update([make_cluster(step * 1.0, 500, 500)])
        self.assertFalse(any(t["position_m"][0] < 100 for t in tracks))

    def test_colocated_velocity_split_clusters_merge_into_one_track(self):
        tracker = Tracker()
        for step in range(3):
            limbs = [make_cluster(step * 1.0, 10.0, 5.0, velocity=1.5, count=20),
                     make_cluster(step * 1.0, 10.4, 5.3, velocity=-2.5, count=8),
                     make_cluster(step * 1.0, 9.7, 4.8, velocity=-0.8, count=6)]
            tracks = tracker.update(limbs)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["count"], 34)

    def test_mirrored_ghost_gets_flagged_by_doppler_inconsistency(self):
        tracker = Tracker()
        # A "stationary" cluster whose Doppler claims fast motion (mirror artifact).
        for step in range(5):
            tracks = tracker.update([make_cluster(step * 1.0, 30, 10, velocity=3.0)],
                                    vehicle_position=(0, 0, 4))
        self.assertTrue(tracks[0]["ghost_suspect"])


class ClusteringTests(unittest.TestCase):
    def test_max_cluster_size_prevents_mega_merge(self):
        # A uniform lattice merges into one mega cluster by default; the cap
        # splits it so individual objects cannot be swallowed whole.
        rows = [[0.1, float(x), float(y), 0.0, 0.0] for x in range(40) for y in range(40)]
        uncapped = clustering_stage(window_s=1.0)
        uncapped.add({0.1: [row[1:] for row in rows]})
        biggest = max(c["count"] for c in uncapped.flush() if not c["is_noise"])
        self.assertGreater(biggest, 400)
        capped = clustering_stage(window_s=1.0, max_cluster_size=400)
        capped.add({0.1: [row[1:] for row in rows]})
        clusters = capped.flush()
        self.assertTrue(all(c["count"] <= 400 for c in clusters if not c["is_noise"]))

    def test_snr_rides_through_parse_and_cluster_output(self):
        stage = clustering_stage(window_s=1.0, min_cluster_size=5)
        coords = [[10 + 0.01 * i, 5 + 0.01 * i, 0.0, 0.0, 1.4] for i in range(8)]
        coords.append([10.03, 5.03, 0.0, 0.0])  # legacy 4-element coordinate
        rows = stage.parse({0.1: coords})
        self.assertTrue(all(len(r) == 6 for r in rows))
        self.assertEqual(rows[0][5], 1.4)
        self.assertEqual(rows[-1][5], 0.0)   # absent snr defaults to 0.0
        stage.add({0.1: coords})
        clusters = stage.flush()
        self.assertTrue(clusters)
        for cluster in clusters:  # snr column survives into every output
            self.assertTrue(all(len(p) == 6 for p in cluster["points"]))
            self.assertAlmostEqual(
                cluster["mean_snr"],
                sum(p[5] for p in cluster["points"]) / cluster["count"], places=6)


class GroundFilterTests(unittest.TestCase):
    @staticmethod
    def flat_batch(t0=0.0, count=30, x=9.0, y=9.0, z=0.0):
        # All points land in one 4 m cell with small height jitter.
        return [[t0 + i * 0.01, x + 0.05 * (i % 5), y + 0.05 * (i % 7),
                 z + 0.05 * (i % 3), 0.0] for i in range(count)]

    def test_below_ground_and_overhead_returns_are_removed(self):
        ground = GroundFilter()
        ground.apply(self.flat_batch())
        rows = [[1.0, 9, 9, -2.5, 0],   # below-ground ghost
                [1.0, 9, 9, 0.4, 0],    # real near-surface return
                [1.0, 9, 9, 15.0, 0]]   # implausibly high
        kept = ground.apply(rows)
        self.assertEqual([row[3] for row in kept], [0.4])
        self.assertEqual(ground.dropped_below, 1)
        self.assertEqual(ground.dropped_above, 1)

    def test_fails_open_without_evidence(self):
        ground = GroundFilter()
        rows = [[0.0, 100, 100, -30.0, 0], [0.0, 100, 100, 50.0, 0]]
        self.assertEqual(len(ground.apply(rows)), 2)

    def test_stale_observations_expire(self):
        ground = GroundFilter(window_s=10)
        ground.apply(self.flat_batch(t0=0.0))
        # Much later the old evidence is outside the window: fail open again.
        kept = ground.apply([[100.0, 9, 9, -5.0, 0]])
        self.assertEqual(len(kept), 1)

    def test_neighbor_slope_guard_resists_poisoned_cells(self):
        ground = GroundFilter(cell_m=4, max_slope_deg=40)
        for offset_x in (1, 5, 9):  # Train three adjacent cells of real ground at z=0.
            ground.apply(self.flat_batch(x=offset_x, y=2))
        # A pool cell next door fills with dense below-ground ghosts at -8 m.
        ghosts = [[1.0 + i * 0.01, 13 + 0.05 * (i % 5), 2, -8.0, 0.0] for i in range(30)]
        kept = ground.apply(ghosts)
        # Neighbours at 0 m floor the estimate (max drop tan40*4m ~ 3.4m), so the
        # ghosts at -8 m stay below the acceptance band and are rejected.
        self.assertEqual(kept, [])


class MeasurementTests(unittest.TestCase):
    def test_geometry_and_doppler_sign(self):
        distance, azimuth, elevation, velocity = measurements((3, 4, 12), (-3, -4, -12))
        self.assertAlmostEqual(distance, 13)
        self.assertAlmostEqual(azimuth, math.atan2(4, 3))
        self.assertAlmostEqual(elevation, math.atan2(12, 5))
        self.assertAlmostEqual(velocity, -13)
        self.assertEqual(measurements((10, 0, 0), (0, 5, 0))[3], 0)
        self.assertEqual(measurements((10, 0, 0), (2, 0, 0))[3], 2)
        self.assertEqual(measurements((10, 0, 0), (0, 0, 0))[3], 0)
        self.assertIsNone(measurements((0, 0, 0), (0, 0, 0)))

    def test_radar_translation_and_yaw(self):
        distance, azimuth, elevation, velocity = measurements(
            (1, 12, 3), (0, -2, 0), (1, 2, 3), 90)
        self.assertAlmostEqual(distance, 10)
        self.assertAlmostEqual(azimuth, 0)
        self.assertAlmostEqual(elevation, 0)
        self.assertAlmostEqual(velocity, -2)

    def test_moving_radar_relative_doppler(self):
        self.assertEqual(measurements((20, 0, 0), (0, 0, 0),
                                      radar_velocity=(8, 0, 0))[3], -8)
        self.assertEqual(measurements((20, 0, 0), (8, 0, 0),
                                      radar_velocity=(8, 0, 0))[3], 0)
        self.assertEqual(measurements((20, 0, 0), (0, 0, 0),
                                      radar_velocity=(-8, 0, 0))[3], 8)

    def test_pitch_and_world_conversion_round_trip(self):
        pose = {"position_m": [5, -3, 4], "yaw_deg": 70, "pitch_deg": -20}
        target = (18, 8, 0)
        distance, azimuth, elevation, velocity = measurements(
            target, (0, 0, 0), pose["position_m"], pose["yaw_deg"], pitch_deg=pose["pitch_deg"])
        world = world_coordinates({"range_m": distance, "azimuth_rad": azimuth,
                                   "elevation_rad": elevation, "radial_velocity_mps": velocity}, pose)
        for key, expected in zip(("x_m", "y_m", "z_m"), target):
            self.assertAlmostEqual(world[key], expected)
        downward = measurements((10, 0, -10), (0, 0, 0), pitch_deg=-45)
        self.assertAlmostEqual(downward[2], 0)


class MultiRadarTests(unittest.TestCase):
    def scenario(self):
        data = json.loads((ROOT / "scenarios" / "mining.json").read_text())
        data["radar"]["position_m"] = [0, 0, 4]
        data["radar"]["detection_probability"] = 1
        data["radar"]["noise"] = simple_scenario()["radar"]["noise"]
        data["objects"] = []
        data["ground"] = {"x_min_m": -15, "x_max_m": 15, "y_min_m": -15,
                          "y_max_m": 15, "spacing_m": 1}
        data["duration_s"] = 0.1
        return Scenario(data)

    def test_five_lines_share_timestamp_and_bottom_observes_ground(self):
        scenario = self.scenario()
        simulator = Simulator({"mining": scenario}, "mining")
        subscriber = simulator.subscribe()
        simulator.tick()
        frames = [json.loads(line) for line in subscriber.get_nowait().splitlines()]
        expected = {"radar_front_top", "radar_front_bottom", "radar_left", "radar_right", "radar_rear"}
        self.assertEqual({frame["radar_id"] for frame in frames}, expected)
        self.assertEqual(len({(f["frame_id"], f["simulation_time_s"], f["scenario_time_s"])
                              for f in frames}), 1)
        self.assertTrue(all(set(frame["radar_ids"]) == expected for frame in frames))
        self.assertTrue(all(frame["detections"] for frame in frames))
        bottom = frames[1]
        self.assertEqual(bottom["radar_pose"]["pitch_deg"], -20)
        self.assertAlmostEqual(bottom["radar_pose"]["position_m"][2], 0.8)
        for point in bottom["detections"]:
            self.assertAlmostEqual(world_coordinates(point, bottom["radar_pose"])["z_m"], 0)
        # The ground lies above a downward-pointing boresight in sensor-local angles.
        self.assertTrue(any(point["elevation_rad"] > 0 for point in bottom["detections"]))
        self.assertEqual(json.loads(json.dumps(simulator.view_frame()["radars"])), frames)

    def test_offset_rotation_velocity_and_doppler(self):
        scenario = self.scenario()
        simulator = Simulator({"mining": scenario}, "mining")
        simulator.truck_velocity, simulator.steering = (TRUCK_SPEED_MPS, 0.0), 1.0  # full speed, full lock
        simulator.set_controls({"forward": 1, "turn": 1, "scenario_epoch": simulator.epoch})
        simulator.tick()
        primary, bottom, left, right, rear = simulator.latest_frames
        px, py, _ = primary["radar_pose"]["position_m"]
        vx, vy, _ = primary["radar_pose"]["velocity_mps"]
        omega = TRUCK_SPEED_MPS / turn_radius(TRUCK_SPEED_MPS)
        for frame in (bottom, left, right, rear):
            pose = frame["radar_pose"]
            ox, oy = pose["position_m"][0] - px, pose["position_m"][1] - py
            self.assertAlmostEqual(pose["velocity_mps"][0], vx - omega * oy)
            self.assertAlmostEqual(pose["velocity_mps"][1], vy + omega * ox)
            point = frame["detections"][0]
            world = world_coordinates(point, pose)
            expected = measurements((world["x_m"], world["y_m"], world["z_m"]), (0, 0, 0),
                                    pose["position_m"], pose["yaw_deg"], pose["velocity_mps"],
                                    pose["pitch_deg"])
            self.assertAlmostEqual(point["radial_velocity_mps"], expected[3])
        self.assertTrue(any(abs(p["radial_velocity_mps"]) > 0.1 for p in left["detections"]))
        # One 20 Hz tick of full-lock steering turns every mount with the truck.
        self.assertAlmostEqual(left["radar_pose"]["yaw_deg"], 90 + math.degrees(omega) / 20)
        self.assertAlmostEqual(right["radar_pose"]["yaw_deg"], -90 + math.degrees(omega) / 20)

    def test_all_sensors_repeat_deterministically_and_switch_to_one(self):
        scenario = self.scenario()
        legacy = Scenario(simple_scenario())
        simulator = Simulator({"mining": scenario, "test": legacy}, "mining")
        simulator.tick()
        initial = [frame["detections"] for frame in simulator.latest_frames]
        simulator.tick()
        simulator.tick()
        self.assertEqual([frame["detections"] for frame in simulator.latest_frames], initial)
        simulator.select("test")
        subscriber = simulator.subscribe()
        simulator.tick()
        lines = subscriber.get_nowait().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["radar_id"], "radar_01")

    def test_invalid_mounts_are_rejected(self):
        for sensors in ([], [{"radar_id": "a"}, {"radar_id": "a"}],
                        [{"radar_id": "a", "pitch_deg": -91}],
                        [{"radar_id": "a", "offset_m": [0, 0]}]):
            data = simple_scenario()
            data["radar"]["sensors"] = sensors
            with self.subTest(sensors=sensors), self.assertRaises(ValueError):
                Scenario(data)


class TruckTests(unittest.TestCase):
    def simulator(self, yaw=0):
        data = simple_scenario()
        data["radar"]["yaw_deg"] = yaw
        data["objects"][0]["velocity_mps"] = [0, 0, 0]
        scenario = Scenario(data)
        return Simulator({scenario.name: scenario}, scenario.name)

    def command(self, simulator, forward=0, left=0, turn=0):
        simulator.set_controls({"forward": forward, "left": left, "turn": turn,
                                "scenario_epoch": simulator.epoch})

    def test_free_directions_and_normalised_diagonal_speed(self):
        s = TRUCK_SPEED_MPS
        for forward, left, yaw, expected in (
                (1, 0, 0, (s, 0)), (-1, 0, 0, (-s, 0)), (0, 1, 0, (0, s)),
                (0, -1, 0, (0, -s)), (1, 0, 90, (0, s)), (0, 1, 90, (-s, 0))):
            with self.subTest(forward=forward, left=left, yaw=yaw):
                simulator = self.simulator(yaw)
                simulator.truck_velocity = (s * forward, s * left)  # already at full speed
                self.command(simulator, forward, left)
                frame = simulator.tick()
                velocity = frame["radar_pose"]["velocity_mps"]
                self.assertAlmostEqual(velocity[0], expected[0])
                self.assertAlmostEqual(velocity[1], expected[1])
                self.assertAlmostEqual(frame["radar_pose"]["position_m"][0], expected[0] / 20)
                self.assertAlmostEqual(frame["radar_pose"]["position_m"][1], expected[1] / 20)
        simulator = self.simulator()
        simulator.truck_velocity = (s / math.sqrt(2), s / math.sqrt(2))
        self.command(simulator, forward=1, left=1)
        self.assertAlmostEqual(simulator.tick()["truck"]["speed_mps"], TRUCK_SPEED_MPS)

    def test_speed_ramps_up_under_throttle_and_brakes_when_released(self):
        simulator = self.simulator()
        with patch("radar_simulator.time.monotonic", return_value=100):
            self.command(simulator, forward=1)
            speeds = [simulator.tick()["truck"]["speed_mps"] for _ in range(3)]
            np.testing.assert_allclose(speeds, [TRUCK_ACCEL_MPS2 / 20 * n for n in (1, 2, 3)])
            simulator.truck_velocity = (TRUCK_SPEED_MPS - 0.01, 0.0)
            self.assertAlmostEqual(simulator.tick()["truck"]["speed_mps"], TRUCK_SPEED_MPS)  # no overshoot
            self.command(simulator)  # controls released: brakes, quicker than it sped up
            slowing = [simulator.tick()["truck"]["speed_mps"] for _ in range(2)]
        np.testing.assert_allclose(slowing, [TRUCK_SPEED_MPS - TRUCK_BRAKE_MPS2 / 20 * n for n in (1, 2)])

    def test_the_heading_swings_gently_at_every_speed_and_the_wheel_takes_time(self):
        def swing(simulator, speed, turn=1):
            """Yaw rate after one tick while the truck holds that speed."""
            simulator.truck_velocity = (speed, 0.0)
            self.command(simulator, forward=speed / TRUCK_SPEED_MPS, turn=turn)
            simulator.tick()
            return simulator.platform_pose()["yaw_rate_radps"]

        limit, pivot = math.radians(TRUCK_MAX_YAW_RATE_DEG_S), math.radians(TRUCK_PIVOT_DEG_S)
        simulator = self.simulator()
        with patch("radar_simulator.time.monotonic", return_value=100):
            # The wheel goes to full lock over TRUCK_STEER_S, not at once.
            full = TRUCK_SPEED_MPS / turn_radius(TRUCK_SPEED_MPS)
            self.assertAlmostEqual(swing(simulator, TRUCK_SPEED_MPS), full / (20 * TRUCK_STEER_S))
            for _ in range(int(20 * TRUCK_STEER_S)):
                locked = swing(simulator, TRUCK_SPEED_MPS)
            self.assertAlmostEqual(locked, full)
            # At full lock the heading never swings faster than the limit,
            # whatever the speed - also not just after pulling away.
            rates = [swing(simulator, speed / 10) for speed in range(0, 71)]
            self.assertLessEqual(max(rates), limit + 1e-9)
            self.assertAlmostEqual(swing(simulator, 3.0), limit)
            # Standing, it turns slowly on the spot; rolling off, the swing
            # grows from there without a jump.
            self.assertAlmostEqual(rates[0], pivot)
            self.assertTrue(all(b >= a - 1e-9 for a, b in zip(rates[:20], rates[1:21])))
            # Creeping, it follows its tightest arc; backing up, the same
            # wheel angle swings the heading the other way.
            crawl = pivot * TRUCK_MIN_TURN_RADIUS_M + 0.1  # just past where the pivot has faded out
            self.assertAlmostEqual(swing(simulator, crawl), crawl / TRUCK_MIN_TURN_RADIUS_M)
            self.assertAlmostEqual(swing(simulator, -crawl), -crawl / TRUCK_MIN_TURN_RADIUS_M)
            # Released, the wheel straightens - quicker than it was turned.
            released = [swing(simulator, 2.0, turn=0) for _ in range(int(20 * TRUCK_STEER_RETURN_S))]
            self.assertLess(0, released[0])
            self.assertAlmostEqual(released[-1], 0)

    def test_driving_changes_streamed_geometry_and_static_object_doppler(self):
        simulator = self.simulator()
        before = simulator.tick()
        simulator.truck_velocity, simulator.steering = (TRUCK_SPEED_MPS, 0.0), 1.0  # full speed, full lock
        self.command(simulator, forward=1, turn=1)
        after = simulator.tick()
        self.assertAlmostEqual(after["radar_pose"]["yaw_deg"],
                               math.degrees(TRUCK_SPEED_MPS / turn_radius(TRUCK_SPEED_MPS)) / 20)
        self.assertLess(after["detections"][0]["range_m"], before["detections"][0]["range_m"])
        self.assertNotEqual(after["detections"][0]["azimuth_rad"], before["detections"][0]["azimuth_rad"])
        # Approaching Doppler scales with the drive speed: just over half of
        # it projects onto the widest-angle reflectors of the object ahead.
        self.assertTrue(all(p["radial_velocity_mps"] < -0.52 * TRUCK_SPEED_MPS
                            for p in after["detections"]))
        self.assertEqual(simulator.view_frame()["frame"]["frame_id"], after["frame_id"])

    def test_expired_controls_brake_and_scenario_switch_resets_pose(self):
        simulator = self.simulator()
        with patch("radar_simulator.time.monotonic", return_value=100):
            self.command(simulator, forward=1)
            simulator.tick()
        position = simulator.radar_position
        with patch("radar_simulator.time.monotonic", return_value=100.6):
            frame = simulator.tick()
        self.assertEqual(frame["radar_pose"]["position_m"], position)
        self.assertEqual(frame["radar_pose"]["velocity_mps"], (0, 0, 0))
        self.assertFalse(frame["truck"]["control_active"])
        old_epoch = simulator.epoch
        simulator.select("test")
        self.assertEqual(simulator.radar_position, (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "Scenario changed"):
            simulator.set_controls({"forward": 1, "scenario_epoch": old_epoch})

    def test_pit_terrain_and_truck_ground_following(self):
        data = simple_scenario()
        data["radar"]["position_m"] = [-12, 0, 4]
        data["ground"] = {"x_min_m": -15, "x_max_m": 15, "y_min_m": -15, "y_max_m": 15,
                          "spacing_m": 2, "pit": {"center_xy_m": [0, 0], "radius_m": 10,
                                                 "depth_m": 5, "terraces": 4}}
        scenario = Scenario(data)
        self.assertEqual(ground_height(scenario.ground_spec, 0, 0), -5)
        self.assertEqual(ground_height(scenario.ground_spec, 12, 0), 0)
        self.assertTrue(any(point[2] < 0 for point in scenario.ground))
        simulator = Simulator({"test": scenario}, "test")
        simulator.truck_velocity = (TRUCK_SPEED_MPS, 0.0)  # already at full speed
        with patch("radar_simulator.time.monotonic", return_value=100):
            self.command(simulator, forward=1)
            for _ in range(20):
                frame = simulator.tick()
        x, y, z = frame["radar_pose"]["position_m"]
        self.assertAlmostEqual(z, ground_height(scenario.ground_spec, x, y) + 4)
        self.assertLess(z, 4)


class ScenarioTests(unittest.TestCase):
    def test_approaching_surface_returns_and_acceleration(self):
        data = simple_scenario()
        data["objects"][0]["acceleration_mps2"] = [-1, 0, 0]
        scenario = Scenario(data)
        initial, _ = scenario.generate(0, np.random.default_rng(1))
        later, truth = scenario.generate(1, np.random.default_rng(1))
        self.assertEqual(len(initial), 20)
        self.assertEqual(len(later), 20)
        self.assertLess(sum(p["range_m"] for p in later), sum(p["range_m"] for p in initial))
        self.assertTrue(all(p["radial_velocity_mps"] < 0 for p in later))
        self.assertEqual(truth[0]["position_m"], (8.5, 0, 0))
        self.assertEqual(truth[0]["velocity_mps"], (-2, 0, 0))
        self.assertNotIn("id", later[0])

    def test_fov_range_and_missed_detection_filters(self):
        for field, value in (("position_m", [-10, 0, 0]), ("position_m", [200, 0, 0]),
                             ("position_m", [10, 0, 100])):
            data = simple_scenario()
            data["objects"][0][field] = value
            points, _ = Scenario(data).generate(0, np.random.default_rng(1))
            self.assertEqual(points, [])
        data = simple_scenario()
        data["radar"]["detection_probability"] = 0
        self.assertEqual(Scenario(data).generate(0, np.random.default_rng(1))[0], [])

    def test_ground_is_static_and_in_radar_coordinates(self):
        data = simple_scenario()
        data["objects"] = []
        data["radar"]["position_m"] = [0, 0, 1]
        data["ground"] = {"x_min_m": 10, "x_max_m": 12,
                          "y_min_m": 0, "y_max_m": 2, "spacing_m": 2}
        points, truth = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertEqual(len(points), 4)
        self.assertEqual(truth, [])
        self.assertTrue(all(p["elevation_rad"] < 0 and p["radial_velocity_mps"] == 0
                            for p in points))

    def test_reproducibility_loops_and_switching(self):
        first = simple_scenario()
        first["duration_s"] = 0.1
        first["radar"]["noise"]["range_std_m"] = 0.1
        a = Scenario(first)
        b = Scenario(simple_scenario("other"))
        simulator = Simulator({a.name: a, b.name: b}, a.name)
        subscriber = simulator.subscribe()
        initial = simulator.tick()
        simulator.tick()
        looped = simulator.tick()
        self.assertEqual(looped["loop_index"], 1)
        self.assertEqual(initial["detections"], looped["detections"])
        previous_epoch = looped["scenario_epoch"]
        simulator.select("other")
        self.assertTrue(subscriber.empty())
        switched = simulator.tick()
        self.assertEqual(switched["scenario_time_s"], 0)
        self.assertEqual(switched["scenario_epoch"], previous_epoch + 1)
        self.assertGreater(switched["frame_id"], looped["frame_id"])
        self.assertGreater(switched["simulation_time_s"], looped["simulation_time_s"])
        self.assertEqual(json.loads(subscriber.get())["scenario"], "other")
        simulator.select(a.name)
        self.assertEqual(simulator.tick()["detections"], initial["detections"])

    def test_slow_consumer_is_explicitly_disconnected(self):
        scenario = Scenario(simple_scenario())
        simulator = Simulator({scenario.name: scenario}, scenario.name)
        subscriber = simulator.subscribe()
        with self.assertLogs("radar", level="WARNING") as log:
            for _ in range(65):
                simulator.tick()
        self.assertIn("overflow", log.output[0])
        self.assertNotIn(subscriber, simulator.subscribers)
        self.assertIsNone(subscriber.get_nowait())

    def test_invalid_scenarios_fail_with_context(self):
        mutations = (
            lambda d: d["radar"].update({"frame_rate_hz": 0}),
            lambda d: d["radar"].update({"detection_probability": 1.1}),
            lambda d: d["objects"][0].update({"size_m": [1, 0, 1]}),
            lambda d: d["objects"][0].update({"reflector_count": True}),
            lambda d: d["objects"][0].update({"position_m": [float("nan"), 0, 0]}),
            lambda d: d["objects"].append(copy.deepcopy(d["objects"][0])),
            lambda d: d.update({"radra": {}}),
            lambda d: d.update({"ground": {"spacing_m": 0.001}}),
        )
        for mutate in mutations:
            data = simple_scenario()
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                Scenario(data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, "No JSON"):
                load_scenarios(path)
            (path / "broken.json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "broken.json"):
                load_scenarios(path)

    def test_custom_json_scenario_is_loaded_and_streamed(self):
        data = simple_scenario("my_custom_scene")
        data["objects"][0]["position_m"] = [30, 0, 0]
        data["objects"][0]["velocity_mps"] = [3, 0, 0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "custom.json").write_text(json.dumps(data), encoding="utf-8")
            scenarios = load_scenarios(path)
            simulator = Simulator(scenarios, "my_custom_scene")
            subscriber = simulator.subscribe()
            simulator.tick()
            frame = json.loads(subscriber.get_nowait())
            self.assertEqual(frame["scenario"], "my_custom_scene")
            self.assertTrue(all(29 < p["range_m"] < 31 for p in frame["detections"]))
            self.assertTrue(all(p["radial_velocity_mps"] > 2.9 for p in frame["detections"]))


class MineFeaturesTests(unittest.TestCase):
    def terrain_data(self):
        data = simple_scenario()
        data["radar"].update(position_m=[-5, 0, 2], horizontal_fov_deg=360, vertical_fov_deg=180)
        data["ground"] = {
            "x_min_m": -5, "x_max_m": 35, "y_min_m": -10, "y_max_m": 20, "spacing_m": 5,
            "depressions": [{"center_xy_m": [10, 0], "radius_m": 2, "depth_m": 1, "spacing_m": 0.5}],
            "road": {"centerline_m": [[0, 0], [15, 0], [30, 15]], "width_m": 8,
                     "wall_height_m": 6, "sample_spacing_m": 2, "surface_segments": ["hard", "mud"]},
        }
        return data

    def walker_data(self, moving=False):
        data = simple_scenario()
        data["objects"][0].update(kind="worker", position_m=[10, 0, 0.9],
                                  size_m=[0.6, 0.6, 1.8], reflector_count=120,
                                  velocity_mps=[1, 0.2, 0] if moving else [0, 0, 0],
                                  walk={"stride_hz": 1.4, "swing_deg": 30, "travel_distance_m": 8})
        return data

    def test_walls_and_fine_pit_geometry_reach_the_coordinate_stream(self):
        scenario = Scenario(self.terrain_data())
        self.assertEqual(ground_height(scenario.ground_spec, 10, 0), -1)
        self.assertEqual(ground_height(scenario.ground_spec, 12, 0), 0)
        self.assertTrue(any(z < -0.8 for _, _, z in scenario.ground))
        self.assertIn(MATERIALS.index("hard"), scenario.surface_materials)
        self.assertIn(MATERIALS.index("mud"), scenario.surface_materials)
        detections, _ = scenario.generate(0, np.random.default_rng(1))
        pose = {"position_m": scenario.position, "yaw_deg": 0}
        world = [world_coordinates(point, pose) for point in detections]
        walls = [point for point in world if point["z_m"] > 3]
        self.assertGreater(len(walls), 20)
        for y in (-4, 4):
            self.assertTrue(any(abs(point["y_m"] - y) < 1e-8 and point["x_m"] < 12 for point in walls))
        self.assertTrue(any(point["z_m"] < -0.8 for point in world))

    def test_analytic_walking_velocity_matches_motion_in_both_path_directions(self):
        scenario = Scenario(self.walker_data(moving=True))
        epsilon = 1e-5
        for elapsed in (0.13, 9):
            with self.subTest(elapsed=elapsed):
                points, velocities, truth, _ = scenario.world_reflectors(elapsed)
                before = scenario.world_reflectors(elapsed - epsilon)[0]
                after = scenario.world_reflectors(elapsed + epsilon)[0]
                np.testing.assert_allclose(velocities, (after - before) / (2 * epsilon), atol=1e-6)
                self.assertEqual(len(truth[0]["limbs"]), 4)
                self.assertLessEqual(math.dist(truth[0]["position_m"], (10, 0, 0.9)), 8)
                self.assertTrue(np.isfinite(points).all())
        self.assertLess(scenario.world_reflectors(9)[2][0]["velocity_mps"][0], 0)

    def test_stationary_walker_has_oscillating_limb_doppler_without_labels(self):
        scenario = Scenario(self.walker_data())
        elapsed = 0.13
        points, velocities, _, _ = scenario.world_reflectors(elapsed)
        np.testing.assert_array_equal(velocities[np.arange(120) % 6 < 2], 0)
        detections, _ = scenario.generate(elapsed, np.random.default_rng(1))
        expected = np.sum(velocities * points / np.linalg.norm(points, axis=1)[:, None], axis=1)
        np.testing.assert_allclose([point["radial_velocity_mps"] for point in detections], expected)
        self.assertGreater(np.ptp(expected), 1)
        paused, _ = scenario.generate(1 / (4 * 1.4), np.random.default_rng(1))
        self.assertLess(max(abs(point["radial_velocity_mps"]) for point in paused), 1e-9)
        self.assertTrue(all(set(point) == {"range_m", "azimuth_rad", "elevation_rad",
                                          "radial_velocity_mps"} for point in detections))

    def test_detection_budget_does_not_crowd_out_weak_distant_returns(self):
        # A saturated target-list budget is shared among everything detected:
        # strong nearby returns must not take all of it from a weak far target.
        data = simple_scenario()
        data["radar"]["detection_probability"] = 1
        data["radar"]["return_model"] = {"reference_range_m": 50, "threshold_rel": 0.001}
        data["objects"] = [
            {"id": "strong", "position_m": [20, 5, 0], "velocity_mps": [0, 0, 0],
             "size_m": [2, 2, 2], "reflector_count": 200, "material": "metal"},
            {"id": "weak", "position_m": [80, -5, 0], "velocity_mps": [0, 0, 0],
             "size_m": [2, 2, 2], "reflector_count": 40, "material": "human"},
        ]
        unlimited, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertEqual(len(unlimited), 240)
        data["radar"]["max_detections_per_frame"] = 60
        capped, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertEqual(len(capped), 60)
        far = sum(d["range_m"] > 60 for d in capped)
        self.assertGreater(far, 0)
        self.assertLess(far, 40)  # still a budget: the far target is thinned too

    def test_solid_obstacles_shadow_reflectors_behind_them(self):
        data = simple_scenario()
        data["radar"]["detection_probability"] = 1
        data["radar"]["occlusion"] = True
        data["objects"] = [{"id": "far", "position_m": [30, 0, 0], "velocity_mps": [0, 0, 0],
                            "size_m": [1, 4, 4], "reflector_count": 60}]
        open_view, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertGreater(sum(d["range_m"] > 25 for d in open_view), 10)
        # A large solid machine between radar and target shadows it completely.
        data["objects"].append({"id": "blocker", "position_m": [15, 0, 0],
                                "velocity_mps": [0, 0, 0], "size_m": [1, 8, 8],
                                "reflector_count": 200})
        blocked, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertEqual(sum(d["range_m"] > 25 for d in blocked), 0)
        self.assertGreater(len(blocked), 60)  # the blocker itself is seen
        # occlusion=false restores the idealized see-through stream.
        data["radar"]["occlusion"] = False
        see_through, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertGreater(sum(d["range_m"] > 25 for d in see_through), 50)

    def test_road_profile_is_graded_and_potholes_carve_the_road(self):
        ground = {"height_m": 0, "x_min_m": -10, "x_max_m": 120, "y_min_m": -30, "y_max_m": 30,
                  "pit": {"center_xy_m": [100, 0], "radius_m": 60, "depth_m": 30, "terraces": 5},
                  "road": {"centerline_m": [[0, 0], [40, 0], [80, 0]], "width_m": 10,
                           "wall_height_m": 1, "wall_thickness_m": 1, "sample_spacing_m": 2,
                           "surface_segments": ["hard", "hard"]},
                  "depressions": [{"center_xy_m": [20, 0], "radius_m": 4, "depth_m": 2,
                                   "spacing_m": 1}]}
        # The raw terrain drops over bench faces; the road must not exceed the
        # design grade anywhere along its centerline.
        for x in range(0, 80, 2):
            rise = abs(ground_height(ground, x + 2.0, 0) - ground_height(ground, x, 0))
            if not 16 <= x <= 26:  # outside the pothole
                self.assertLessEqual(rise / 2.0, 0.11, f"road grade exceeded at x={x}")
        # The pothole is carved into the graded road surface itself.
        road_level = ground_height(ground, 28, 0)
        self.assertLess(ground_height(ground, 20, 0), road_level - 1.5)

    def test_relative_material_returns_and_threshold_at_identical_ranges(self):
        data = simple_scenario()
        data["radar"]["return_model"] = {"threshold_rel": 0}
        data["objects"][0].update(material="hard", velocity_mps=[0, 0, 0])
        data["objects"].append({**data["objects"][0], "id": "mud", "material": "mud"})
        scenario = Scenario(data)
        world = (np.array([[10, 0, 0], [10, 0, 0]]), np.zeros((2, 3)), [],
                 np.array([MATERIALS.index("hard"), MATERIALS.index("mud")]))
        detections, _ = scenario.generate(0, np.random.default_rng(1), world=world)
        hard, mud = detections
        self.assertEqual(hard["range_m"], mud["range_m"])
        self.assertAlmostEqual(hard["signal_strength_rel"], 4 * mud["signal_strength_rel"])
        self.assertNotIn("material", hard)
        simulator = Simulator({"test": scenario}, "test")
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "threshold_rel": 0.5})
        self.assertEqual(len(simulator.tick()["detections"]), 20)
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "threshold_rel": 0,
                              "material_strengths": {"hard": 0, "mud": 0}})
        self.assertEqual(simulator.tick()["detections"], [])

    def test_invalid_new_scene_geometry_and_walking_parameters_are_rejected(self):
        mutations = (
            lambda d: d["ground"]["road"].update(centerline_m=[[0, 0], [0, 0]]),
            lambda d: d["ground"]["road"].update(centerline_m=[[0, 0], [10, 0], [0, 0]]),
            lambda d: d["ground"]["road"].update(surface_segments=["unknown", "mud"]),
            lambda d: d["ground"]["depressions"][0].update(depth_m=float("nan")),
            lambda d: d["objects"][0].update(walk={"stride_hz": 1}),
            lambda d: d["objects"][0].update(kind="worker", velocity_mps=[0, 0, 1], walk={}),
            lambda d: d["objects"][0].update(material="water"),
            lambda d: d["ground"]["road"].update(wall_height_m=30, sample_spacing_m=0.5,
                                                 centerline_m=[[0, 0], [500, 0], [1000, 500]]),
        )
        for mutate in mutations:
            data = self.terrain_data()
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                Scenario(data)


class MultipathTests(unittest.TestCase):
    def scenario_data(self):
        data = simple_scenario()
        data["radar"]["return_model"] = {}
        data["multipath"] = {
            "ghost_probability": 1.0, "reflectivity": 0.5, "elevation_jitter_scale": 1,
            "mirrors": [{"kind": "horizontal", "center_xy_m": [10, 0], "radius_m": 5, "z_m": -1}],
        }
        return data

    def test_horizontal_mirror_creates_attenuated_below_plane_ghosts(self):
        scenario = Scenario(self.scenario_data())
        detections, _ = scenario.generate(0, np.random.default_rng(1))
        ghosts = [d for d in detections if d.get("ghost")]
        reals = [d for d in detections if not d.get("ghost")]
        self.assertTrue(ghosts)
        self.assertTrue(reals)
        for ghost in ghosts:
            # Target spans z in [-0.5, 0.5]; images across z=-1 land in [-2.5, -1.5].
            z = ghost["range_m"] * math.sin(ghost["elevation_rad"])
            self.assertLess(z, -1.0)
        self.assertLess(np.mean([g["signal_strength_rel"] for g in ghosts]),
                        np.mean([r["signal_strength_rel"] for r in reals]))

    def test_vertical_mirror_reflects_position_and_velocity(self):
        data = self.scenario_data()
        data["multipath"]["mirrors"] = [{"kind": "vertical", "start_xy_m": [5, 5],
                                         "end_xy_m": [15, 5], "max_distance_m": 20}]
        scenario = Scenario(data)
        detections, _ = scenario.generate(0, np.random.default_rng(2))
        ghosts = [d for d in detections if d.get("ghost")]
        self.assertTrue(ghosts)
        for ghost in ghosts:
            # Target at (10, 0) mirrors across y=5 to (10, ~10): positive azimuth.
            self.assertGreater(ghost["azimuth_rad"], 0.3)
            # Velocity (-1, 0, 0) is parallel to the mirror, so radial speed matches
            # the geometry of the image position rather than an impossible value.
            self.assertTrue(math.isfinite(ghost["radial_velocity_mps"]))

    def test_invalid_multipath_configs_are_rejected(self):
        for mutate in (
                lambda d: d["multipath"].update(mirrors=[]),
                lambda d: d["multipath"]["mirrors"][0].update(kind="diagonal"),
                lambda d: d["multipath"].update(reflectivity=2),
                lambda d: d["multipath"]["mirrors"][0].pop("z_m")):
            data = self.scenario_data()
            mutate(data)
            with self.subTest(data=data["multipath"]), self.assertRaises(ValueError):
                Scenario(data)

    def test_ghost_probability_is_live_tunable(self):
        simulator = Simulator({"test": Scenario(self.scenario_data())}, "test")
        self.assertTrue(simulator.tuning()["multipath_enabled"])
        self.assertEqual(simulator.tuning()["ghost_probability"], 1.0)
        self.assertTrue(any(d.get("ghost") for d in simulator.tick()["detections"]))
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "ghost_probability": 0})
        self.assertEqual(simulator.tuning()["ghost_probability"], 0)
        self.assertFalse(any(d.get("ghost") for d in simulator.tick()["detections"]))
        plain = Simulator({"test": Scenario(simple_scenario())}, "test")
        self.assertFalse(plain.tuning()["multipath_enabled"])
        self.assertIsNone(plain.tuning()["ghost_probability"])
        with self.assertRaisesRegex(ValueError, "multipath"):
            plain.set_tuning({"scenario_epoch": plain.epoch, "ghost_probability": 0.5})

    def test_weak_materials_do_not_spawn_ghosts(self):
        # A human-material target must not create ghosts with the default material list.
        data = self.scenario_data()
        data["objects"][0]["material"] = "human"
        detections, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertTrue(detections)
        self.assertFalse(any(d.get("ghost") for d in detections))
        # Explicitly allowing the material restores its ghosts.
        data["multipath"]["ghost_materials"] = ["human"]
        detections, _ = Scenario(data).generate(0, np.random.default_rng(1))
        self.assertTrue(any(d.get("ghost") for d in detections))
        data["multipath"]["ghost_materials"] = []
        with self.assertRaises(ValueError):
            Scenario(data)

    def test_wet_patch_carves_pit_like_hole_in_ground_clutter(self):
        data = self.scenario_data()
        data["objects"][0]["position_m"] = [30, 0, 0]
        data["ground"] = {"x_min_m": 5, "x_max_m": 15, "y_min_m": -5, "y_max_m": 5,
                          "spacing_m": 1, "material": "rock"}
        data["multipath"]["mirrors"] = [{"kind": "horizontal", "center_xy_m": [10, 0],
                                         "radius_m": 3, "z_m": 0, "surface_suppression": 1.0}]
        detections, _ = Scenario(data).generate(0, np.random.default_rng(1))
        inside = outside = 0
        for det in detections:
            if det.get("ghost"):
                continue
            x = det["range_m"] * math.cos(det["elevation_rad"]) * math.cos(det["azimuth_rad"])
            y = det["range_m"] * math.cos(det["elevation_rad"]) * math.sin(det["azimuth_rad"])
            if math.hypot(x - 10, y) <= 2.5:
                inside += 1
            elif math.hypot(x - 10, y) <= 7:
                outside += 1
        self.assertEqual(inside, 0)  # Full suppression: the wet patch looks like a hole.
        self.assertGreater(outside, 0)  # Surrounding ground still returns normally.

    def test_scenarios_without_multipath_have_no_ghosts(self):
        scenario = Scenario(simple_scenario())
        detections, _ = scenario.generate(0, np.random.default_rng(1))
        self.assertTrue(detections)
        self.assertFalse(any(d.get("ghost") for d in detections))


class TuningTests(unittest.TestCase):
    def simulator(self, materials=True):
        data = simple_scenario()
        data["duration_s"] = 100
        data["radar"]["noise"]["range_std_m"] = 0.4
        if materials:
            data["radar"]["return_model"] = {}
        data["radar"]["sensors"] = [
            {"radar_id": "front", "max_range_m": 30}, {"radar_id": "bottom", "max_range_m": 20}]
        scenario = Scenario(data)
        return Simulator({"test": scenario}, "test")

    def test_invalid_tuning_is_atomic_and_loaded_scenarios_are_unchanged(self):
        simulator = self.simulator()
        initial = simulator.tuning()
        for update in ({"max_range_m": 5, "noise_scale": -1}, {"max_range_m": 5, "frame_rate_hz": 0},
                       {"material_strengths": {"hard": 2, "mud": float("nan")}},
                       {"radar_id": "missing", "frame_rate_hz": 5},
                       {"material_strengths": {}}, {"unknown": 1},
                       {"scenario_epoch": simulator.epoch + 1, "max_range_m": 5}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                simulator.set_tuning({"scenario_epoch": simulator.epoch, **update})
            self.assertEqual(simulator.tuning(), initial)
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "radar_id": "front",
                              "max_range_m": 10, "material_strengths": {"hard": 2}})
        self.assertEqual(simulator.scenario.sensors[0]["max_range_m"], 30)
        self.assertEqual(simulator.scenario.return_model["material_strengths"]["hard"], 1)
        self.assertEqual(simulator.tuning()["sensors"][1], initial["sensors"][1])
        simulator.select("test")
        self.assertEqual(simulator.tuning()["sensors"], initial["sensors"])
        legacy = self.simulator(materials=False)
        with self.assertRaisesRegex(ValueError, "does not enable"):
            legacy.set_tuning({"scenario_epoch": legacy.epoch, "threshold_rel": 0.5})

    def test_live_sensor_range_fov_probability_and_noise_filters(self):
        simulator = self.simulator()
        epoch = simulator.epoch
        simulator.set_tuning({"scenario_epoch": epoch, "radar_id": "front", "max_range_m": 5})
        simulator.tick()
        self.assertEqual(simulator.latest_frames[0]["detections"], [])
        self.assertTrue(simulator.latest_frames[1]["detections"])
        simulator.set_tuning({"scenario_epoch": epoch, "radar_id": "front",
                              "max_range_m": 30, "noise_scale": 0})
        simulator.tick()
        expected, _ = simulator.scenario.generate(
            simulator.latest_frame["scenario_time_s"], np.random.default_rng(1),
            sensor=simulator.sensor_settings[0])
        self.assertEqual(simulator.latest_frames[0]["detections"], expected)
        self.assertNotEqual(simulator.latest_frames[1]["detections"], expected)
        simulator.set_tuning({"scenario_epoch": epoch, "radar_id": "front", "horizontal_fov_deg": 1})
        simulator.tick()
        self.assertLess(len(simulator.latest_frames[0]["detections"]), 20)
        simulator.set_tuning({"scenario_epoch": epoch, "detection_probability": 0})
        simulator.tick()
        self.assertTrue(all(not frame["detections"] for frame in simulator.latest_frames))

    def test_mounting_tuning_updates_pose_and_requires_specific_sensor(self):
        simulator = self.simulator()
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "radar_id": "front",
                              "pitch_deg": -20, "yaw_deg": 15, "offset_m": [1.5, 0, -2]})
        sensor = simulator.tuning()["sensors"][0]
        self.assertEqual(sensor["pitch_deg"], -20)
        self.assertEqual(sensor["yaw_deg"], 15)
        self.assertEqual(tuple(sensor["offset_m"]), (1.5, 0, -2))
        pose = simulator.sensor_pose(simulator.sensor_settings[0])
        self.assertEqual(pose["pitch_deg"], -20)
        for update in ({"pitch_deg": -20}, {"offset_m": [0, 0, 40]}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                simulator.set_tuning({"scenario_epoch": simulator.epoch,
                                      "radar_id": "all" if "pitch_deg" in update else "front",
                                      **update})

    def test_rate_changes_preserve_motion_clock_and_synchronized_ticks(self):
        simulator = self.simulator()
        simulator.tick()
        simulator.tick()
        simulator.set_controls({"scenario_epoch": simulator.epoch, "forward": 1})
        before_position = simulator.radar_position
        simulator.set_tuning({"scenario_epoch": simulator.epoch, "frame_rate_hz": 10})
        frame = simulator.tick()
        self.assertAlmostEqual(frame["scenario_time_s"], 0.1)
        self.assertAlmostEqual(simulator.latest_truth["objects"][0]["position_m"][0], 9.9)
        self.assertAlmostEqual(simulator.radar_position[0] - before_position[0],
                               TRUCK_ACCEL_MPS2 / 100)  # one 0.1 s tick of the throttle ramp
        self.assertEqual(len({(f["frame_id"], f["scenario_time_s"], f["simulation_time_s"],
                               f["tuning_revision"], f["frame_rate_hz"]) for f in simulator.latest_frames}), 1)
        self.assertEqual(simulator.latest_frames[0]["frame_rate_hz"], 10)
        self.assertAlmostEqual(simulator.tick()["scenario_time_s"], 0.2)
        self.assertEqual([sensor["max_range_m"] for sensor in simulator.tuning()["sensors"]], [30, 20])


class PipelineTuningTests(unittest.TestCase):
    def test_defaults_build_every_stage(self):
        registry = tuning.Registry()
        ground = GroundFilter(**registry.constructor_kwargs("ground_filter"))
        terrain = TerrainMap(**registry.constructor_kwargs("terrain_map"))
        tracker = Tracker(**registry.constructor_kwargs("tracker"))
        window = clustering_stage(**registry.constructor_kwargs("clustering"))
        # Spot-check the historic behavior is preserved by the schema defaults.
        self.assertEqual(ground.cell_m, 4.0)
        self.assertAlmostEqual(terrain.tan_slope, math.tan(math.radians(15.0)))
        self.assertEqual(tracker.confirm_hits, 3)
        self.assertEqual((window.window_s, window.max_points, window.max_cluster_size),
                         (1.0, 4000, 2000))

    def test_load_merges_and_validates_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline_tuning.json"
            path.write_text(json.dumps({"clustering": {"min_cluster_size": 9}}))
            values = tuning.load(path)
            self.assertEqual(values["clustering"]["min_cluster_size"], 9)
            self.assertEqual(values["tracker"]["max_misses"], 3)  # untouched default
            path.write_text(json.dumps({"clustering": {"min_cluster_size": 100000}}))
            with self.assertRaisesRegex(ValueError, "outside"):
                tuning.load(path)
            path.write_text(json.dumps({"made_up_stage": {}}))
            with self.assertRaisesRegex(ValueError, "Unknown tuning stage"):
                tuning.load(path)

    def test_live_update_applies_transforms_and_flags_restart(self):
        registry = tuning.Registry()
        terrain = registry.register("terrain_map",
                                    TerrainMap(**registry.constructor_kwargs("terrain_map")))
        result = registry.update({"terrain_map": {"wall_slope_deg": 50.0,
                                                  "residual_margin_m": 0.8,
                                                  "cell_m": 2.0}})
        self.assertAlmostEqual(terrain.tan_wall, math.tan(math.radians(50.0)))
        self.assertAlmostEqual(terrain.residual_margin, 0.8)
        self.assertEqual(terrain.cell_m, 4.0)  # construction-only: untouched
        self.assertIn("terrain_map.wall_slope_deg", result["applied"])
        self.assertEqual(result["restart_required"], ["terrain_map.cell_m"])
        self.assertEqual(registry.values["terrain_map"]["cell_m"], 2.0)  # stored for restart
        with self.assertRaisesRegex(ValueError, "must be a number"):
            registry.update({"terrain_map": {"wall_height_m": "tall"}})

    def test_save_roundtrips_through_load(self):
        registry = tuning.Registry()
        registry.update({"clustering": {"min_cluster_size": 8, "min_samples": 3}})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pipeline_tuning.json"
            registry.save(path)
            values = tuning.load(path)
        self.assertEqual(values["clustering"]["min_cluster_size"], 8)
        # 0-means-auto parameters survive the roundtrip and build the stage.
        restored = tuning.Registry(values)
        self.assertEqual(restored.constructor_kwargs("clustering")["min_samples"], 3)
        self.assertIsNone(tuning.Registry().constructor_kwargs("clustering")["min_samples"])


class CoordinateQueueTests(unittest.TestCase):
    def test_full_queue_keeps_latest_frames(self):
        radar = Radar(max_frames=2)
        stop = threading.Event()
        frames = ({"frame_id": number, "radar_id": "radar_01",
                   "world_detections": [{"x_m": number}]} for number in range(3))
        with patch.object(radar, "Receive_Coordinates", return_value=frames):
            with self.assertLogs("radar", level="WARNING"), patch("builtins.print") as output:
                receiver = radar.start_receiving(stop)
                receiver.join(timeout=3)
        self.assertFalse(receiver.is_alive())
        self.assertEqual(radar.dropped_frames, 1)
        self.assertEqual([radar.coordinates_queue.get_nowait()["frame_id"] for _ in range(2)],
                         [1, 2])
        self.assertEqual(output.call_count, 3)
        output.assert_any_call("frame=2 radar=radar_01 coordinates=[{'x_m': 2}]", flush=True)

    def test_receiver_error_stops_simulator(self):
        radar = Radar()
        stop = threading.Event()
        with patch.object(radar, "Receive_Coordinates", side_effect=ConnectionError("disconnected")):
            with self.assertLogs("radar", level="ERROR"):
                receiver = radar.start_receiving(stop)
                receiver.join(timeout=3)
        self.assertFalse(receiver.is_alive())
        self.assertTrue(stop.is_set())
        self.assertIsInstance(radar.receiver_error, ConnectionError)

    def test_receiver_reconnects_to_external_stream(self):
        # reconnect=True (two-process mode): a dropped stream is retried with
        # backoff instead of stopping the pipeline; frames keep flowing.
        radar = Radar()
        stop = threading.Event()

        def first_connection(host, port):
            yield {"frame_id": 0, "radar_id": "radar_01", "world_detections": []}
            raise ConnectionError("dropped: slow consumer")

        def second_connection(host, port):
            yield {"frame_id": 1, "radar_id": "radar_01", "world_detections": []}
            stop.set()
            raise ConnectionError("stream closed")

        connections = [first_connection, second_connection]
        with patch.object(radar, "Receive_Coordinates",
                          side_effect=lambda host, port: connections.pop(0)(host, port)):
            with self.assertLogs("radar", level="WARNING"):
                receiver = radar.start_receiving(stop, reconnect=True)
                receiver.join(timeout=5)
        self.assertFalse(receiver.is_alive())
        self.assertEqual([radar.coordinates_queue.get_nowait()["frame_id"] for _ in range(2)],
                         [0, 1])
        self.assertIsNone(radar.receiver_error)


class LiveStreamingTests(unittest.TestCase):
    def setUp(self):
        scenarios = load_scenarios(ROOT / "scenarios")
        self.simulator = Simulator(scenarios, "approaching")
        self.stream_server, self.control_server = start_servers(self.simulator, "127.0.0.1", 0, 0)
        self.worker = threading.Thread(target=self.simulator.run)
        self.worker.start()
        self.base_url = f"http://127.0.0.1:{self.control_server.server_address[1]}"

    def tearDown(self):
        self.simulator.stop.set()
        self.worker.join(timeout=5)
        for server in (self.stream_server, self.control_server):
            server.shutdown()
            server.server_close()
        self.assertFalse(self.worker.is_alive())

    def request(self, endpoint, data=None):
        encoded = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(self.base_url + endpoint, data=encoded,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.load(response)

    def test_radar_receives_multiple_world_coordinate_frames(self):
        reader = Radar().Receive_Coordinates("127.0.0.1", self.stream_server.server_address[1])
        try:
            first = next(reader)
            second = next(reader)
        finally:
            reader.close()
        self.assertGreater(second["frame_id"], first["frame_id"])
        self.assertTrue(first["detections"])
        expected = [world_coordinates(point, first["radar_pose"])
                    for point in first["detections"]]
        rows = first["world_rows"]
        self.assertEqual(rows.shape, (len(expected), 6))
        for row, point in zip(rows, expected):
            self.assertAlmostEqual(row[0], point["x_m"], places=9)
            self.assertAlmostEqual(row[1], point["y_m"], places=9)
            self.assertAlmostEqual(row[2], point["z_m"], places=9)
            self.assertAlmostEqual(row[3], point["radial_velocity_mps"], places=9)
        self.assertFalse(first["ghost_flags"].any())

    def test_radar_reports_stream_closure(self):
        with patch("Radar.socket.create_connection") as connect:
            connection = connect.return_value.__enter__.return_value
            connection.makefile.return_value.__enter__.return_value = io.StringIO("")
            with self.assertRaisesRegex(ConnectionError, "Radar stream closed"):
                next(Radar().Receive_Coordinates())

    def test_receiver_thread_queues_all_mining_sensors(self):
        self.request("/scenario", {"name": "mining"})
        radar = Radar()
        with patch("builtins.print"):
            receiver = radar.start_receiving(
                self.simulator.stop, "127.0.0.1", self.stream_server.server_address[1])
            try:
                frames = [radar.coordinates_queue.get(timeout=10) for _ in range(5)]
                self.assertEqual({frame["radar_id"] for frame in frames}, {
                    "radar_front_top", "radar_front_bottom", "radar_left", "radar_right", "radar_rear"})
                self.assertTrue(all(len(frame["world_rows"]) for frame in frames))
            finally:
                self.simulator.stop.set()
                receiver.join(timeout=10)
        self.assertFalse(receiver.is_alive())
        self.assertIsNone(radar.receiver_error)

    def test_continuous_tcp_frames_and_live_http_switch(self):
        port = self.stream_server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
            with client.makefile("r", encoding="utf-8") as stream:
                frames = [json.loads(stream.readline())]
                started = time.monotonic()
                for _ in range(5):
                    frames.append(json.loads(stream.readline()))
                elapsed = time.monotonic() - started
                self.assertGreater(elapsed, 0.15)
                self.assertLess(elapsed, 0.8)
                for previous, current in zip(frames, frames[1:]):
                    self.assertEqual(current["frame_id"], previous["frame_id"] + 1)
                    self.assertAlmostEqual(current["simulation_time_s"]
                                           - previous["simulation_time_s"], 0.05)
                self.assertTrue(frames[-1]["detections"])
                self.assertEqual(set(frames[-1]["detections"][0]), {
                    "range_m", "azimuth_rad", "elevation_rad", "radial_velocity_mps"})
                self.assertEqual(set(self.request("/scenarios")["scenarios"]),
                                 {"approaching", "crossing", "mixed", "mining", "openpit"})
                switched = self.request("/scenario", {"name": "crossing"})
                for _ in range(10):
                    frame = json.loads(stream.readline())
                    if frame["scenario_epoch"] == switched["scenario_epoch"]:
                        break
                self.assertEqual(frame["scenario"], "crossing")
                self.assertTrue(frame["detections"])
                truth = self.request("/ground-truth")
                self.assertEqual(truth["scenario"], "crossing")
                self.assertEqual({obj["id"] for obj in truth["objects"]},
                                 {"pedestrian_1", "vehicle_1"})
                self.assertEqual(self.request("/status")["clients"], 1)
                self.request("/scenario", {"name": "mixed"})
                for _ in range(10):
                    frame = json.loads(stream.readline())
                    if frame["scenario"] == "mixed":
                        break
                self.assertEqual(frame["scenario"], "mixed")
                self.assertGreater(len(frame["detections"]), 100)

    def test_bad_http_request_does_not_change_scenario(self):
        for body in ({"name": "missing"}, {"name": []}, {"name": "mixed", "extra": True}):
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.request("/scenario", body)
            self.assertEqual(raised.exception.code, 400)
            self.assertIn("error", json.load(raised.exception))
        self.assertEqual(self.request("/status")["scenario"], "approaching")
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self.request("/missing")
        self.assertEqual(raised.exception.code, 404)
        raised.exception.close()

    def test_cabin_assets_scene_and_truck_control_http_api(self):
        with urllib.request.urlopen(self.base_url + "/", timeout=3) as response:
            self.assertIn("text/html", response.headers["Content-Type"])
            self.assertIn(b'id="world"', response.read())
        for path in ("/app.js", "/style.css"):
            with urllib.request.urlopen(self.base_url + path, timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertGreater(len(response.read()), 100)
        self.request("/scenario", {"name": "mining"})
        scene = self.request("/scene")
        self.assertEqual(scene["name"], "mining")
        self.assertIn("pit", scene["ground"])
        self.assertTrue(any(obj["kind"] == "haul_truck" for obj in scene["objects"]))
        self.request("/truck-control", {"forward": 1, "scenario_epoch": scene["scenario_epoch"]})
        port = self.stream_server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
            with client.makefile("r", encoding="utf-8") as stream:
                frame = json.loads(stream.readline())
                self.assertEqual(frame["scenario"], "mining")
                self.assertTrue(frame["truck"]["control_active"])
                self.assertGreater(frame["radar_pose"]["velocity_mps"][0], 0)  # ramping up
                self.assertGreater(frame["radar_pose"]["position_m"][0], -30)
        preview = self.request("/view-frame")
        self.assertEqual({obj["id"] for obj in preview["objects"]},
                         {obj["id"] for obj in scene["objects"]})
        self.assertEqual(preview["frame"]["scenario_epoch"], scene["scenario_epoch"])
        self.assertEqual(len(preview["radars"]), 5)
        for body in ({"forward": 2, "scenario_epoch": scene["scenario_epoch"]},
                     {"left": None, "scenario_epoch": scene["scenario_epoch"]},
                     {"forward": 1, "scenario_epoch": scene["scenario_epoch"] - 1}):
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.request("/truck-control", body)
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()

    def test_live_five_radar_synchronization_and_pacing(self):
        self.request("/scenario", {"name": "mining"})
        port = self.stream_server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
            with client.makefile("r", encoding="utf-8") as stream:
                groups = []
                start = None
                for _ in range(6):
                    group = [json.loads(stream.readline()) for _ in range(5)]
                    groups.append(group)
                    if start is None:
                        start = time.monotonic()
                elapsed = time.monotonic() - start
        self.assertGreater(elapsed, 0.15)
        self.assertLess(elapsed, 0.65)
        for group in groups:
            self.assertEqual(len({f["frame_id"] for f in group}), 1)
            self.assertEqual(len({f["simulation_time_s"] for f in group}), 1)
            self.assertEqual(len({f["radar_id"] for f in group}), 5)
            self.assertTrue(all(f["detections"] for f in group))
        for previous, current in zip(groups, groups[1:]):
            self.assertEqual(current[0]["frame_id"], previous[0]["frame_id"] + 1)
            self.assertAlmostEqual(current[0]["simulation_time_s"] - previous[0]["simulation_time_s"], 0.05)

    def test_live_tuning_http_and_five_sensor_pacing(self):
        self.request("/scenario", {"name": "mining"})
        tuning = self.request("/radar-tuning")
        changed = self.request("/radar-tuning", {
            "scenario_epoch": tuning["scenario_epoch"], "radar_id": "radar_front_top",
            "frame_rate_hz": 10, "detection_probability": 0,
        })
        self.assertEqual(changed["revision"], 1)
        self.assertEqual(self.request("/scene")["tuning_revision"], 1)
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self.request("/radar-tuning", {"scenario_epoch": tuning["scenario_epoch"],
                                           "frame_rate_hz": 5, "noise_scale": -1})
        self.assertEqual(raised.exception.code, 400)
        self.assertIn("noise_scale", json.load(raised.exception)["error"])
        raised.exception.close()
        self.assertEqual(self.request("/radar-tuning"), changed)
        port = self.stream_server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=3) as client:
            with client.makefile("r", encoding="utf-8") as stream:
                groups = [[json.loads(stream.readline()) for _ in range(5)]]
                started = time.monotonic()
                groups.extend([[json.loads(stream.readline()) for _ in range(5)] for _ in range(4)])
        elapsed = time.monotonic() - started
        self.assertGreater(elapsed, 0.3)
        self.assertLess(elapsed, 0.8)
        for group in groups:
            self.assertEqual(len({(f["frame_id"], f["simulation_time_s"], f["tuning_revision"]) for f in group}), 1)
            self.assertTrue(all(f["frame_rate_hz"] == 10 for f in group))
            self.assertFalse(group[0]["detections"])
            self.assertTrue(group[1]["detections"])
            self.assertIn("signal_strength_rel", group[1]["detections"][0])


class VoiceAssistantTests(unittest.TestCase):
    @staticmethod
    def speech(seconds, seed=0):
        """A voice-like sound: a pitched buzz (speech is told from noise by its pitch)."""
        rng = np.random.default_rng(seed)
        t = np.arange(int(16000 * seconds)) / 16000
        buzz = sum(np.sin(2 * np.pi * (120 + 25 * seed) * k * t) / k for k in (1, 2, 3, 4))
        return (buzz * 2500 + rng.standard_normal(len(t)) * 300).astype(np.int16)

    class FakeTranscriber:
        def __init__(self):
            self.calls = []

        def transcribe(self, audio):
            self.calls.append(len(audio))
            return f"words{len(self.calls)}"

    class FakeLlm:
        """Replies in turn (the last one repeats) and records what it was sent."""

        def __init__(self, *replies):
            self.replies = list(replies)
            self.requests = []

        def chat_json(self, messages, timeout_s=None, schema=None):
            self.requests.append(list(messages))
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            return {"say": reply} if isinstance(reply, str) else reply

    def assistant(self, llm=None, **settings):
        import voice_assistant as va
        return va.VoiceAssistant(config=settings, llm=llm, transcriber=self.FakeTranscriber())

    @staticmethod
    def track(track_id, kind, x, y, speed=0.0):
        return {"track_id": track_id, "position_m": [x, y, 1.0], "velocity_mps": [speed, 0.0],
                "speed_mps": speed, "class": kind, "class_confidence": 0.9}

    @staticmethod
    def snapshot(blocks=(), ground=(-45, 70)):
        """Flat mapped ground with terrain patches (category, x0, x1, y0, y1[, ground height]) on it."""
        cells = {(x, y): [x + 0.5, y + 0.5, 0.0, 1] for x in range(*ground) for y in range(-30, 30)}
        for category, x0, x1, y0, y1, *height in blocks:
            cells.update({(x, y): [x + 0.5, y + 0.5, height[0] if height else 0.0, category]
                          for x in range(x0, x1) for y in range(y0, y1)})
        return {"cell_m": 1.0, "cells": list(cells.values()), "age_s": [10.0] * len(cells)}

    @staticmethod
    def pose(speed=0.0, x=0.0):
        return {"position_m": [x, 0, 4], "yaw_deg": 0, "velocity_mps": [speed, 0, 0],
                "yaw_rate_radps": 0.0}

    def scene(self, speed=0.0, tracks=(), blocks=(), ground=(-45, 70)):
        """A truck at the origin heading +x. -> (view builder, view)"""
        import radar_situation
        terrain = radar_situation.TerrainIndex(self.snapshot(blocks, ground))
        builder = radar_situation.ViewBuilder()
        tracks = list(tracks)
        builder.note_tracks(tracks, terrain)
        builder.note_tracks(tracks, terrain)  # held for two windows: firm
        return builder, builder.build(0.0, self.pose(speed), tracks, terrain, True, 0.5)

    def test_nonstop_speech_is_cut_into_bounded_pieces_without_losing_samples(self):
        from speech_input import SpeechSegmenter
        segmenter = SpeechSegmenter(max_segment_s=20.0)
        signal = self.speech(65.01)  # no pause at all, not a whole number of frames
        segments = []
        for start in range(0, len(signal), 4000):
            segments += segmenter.feed(signal[start:start + 4000])
        segments += segmenter.flush()
        self.assertEqual([s["ended_by"] for s in segments], ["forced"] * 3 + ["flush"])
        self.assertTrue(all(s["duration_s"] <= 20.0 for s in segments))
        rejoined = np.concatenate([s["audio"] for s in segments])
        np.testing.assert_array_equal(rejoined, signal.astype(np.float32) / 32768.0)

    def test_pause_ends_an_utterance_and_keeps_the_next_one(self):
        from speech_input import SpeechSegmenter
        segmenter = SpeechSegmenter()
        stream = np.concatenate([self.speech(2.0), np.zeros(16000, np.int16), self.speech(1.5, 1)])
        segments = segmenter.feed(stream) + segmenter.flush()
        self.assertEqual([s["ended_by"] for s in segments], ["silence", "flush"])
        self.assertAlmostEqual(segments[0]["duration_s"], 2.2, delta=0.1)  # speech + short tail
        self.assertAlmostEqual(segments[1]["start_s"], 2.7, delta=0.1)     # 0.3 s pre-roll kept

    def test_loud_sounds_that_are_not_a_voice_do_not_reach_the_recogniser(self):
        from speech_input import SpeechSegmenter
        rng = np.random.default_rng(2)
        quiet = np.zeros(16000, np.int16)
        knock = (rng.standard_normal(8000) * 4000 * np.hanning(8000)).astype(np.int16)  # no pitch in it
        segmenter = SpeechSegmenter()
        stream = np.concatenate([quiet, knock, quiet, knock, quiet, self.speech(1.0), quiet, knock, quiet])
        segments = segmenter.feed(stream) + segmenter.flush()
        self.assertEqual(len(segments), 1)                                  # only the voice
        self.assertAlmostEqual(segments[0]["start_s"], 3.7, delta=0.1)
        # (Without the check every knock would cost a recogniser pass.)
        loose = SpeechSegmenter(min_voiced_s=0)
        self.assertEqual(len(loose.feed(stream) + loose.flush()), 4)

    def test_audio_chunks_enter_exactly_once_and_in_order(self):
        assistant = self.assistant()
        chunk = self.speech(1.0).tobytes()
        self.assertEqual(assistant.push_audio("a", 0, chunk), (200, {"ack": 0, "next": 1}))
        # The sender retries chunk 0 after a lost reply: acknowledged, not reused.
        status, reply = assistant.push_audio("a", 0, chunk)
        self.assertEqual((status, reply["duplicate"], reply["next"]), (200, True, 1))
        # A gap is refused and names the chunk expected next.
        self.assertEqual(assistant.push_audio("a", 2, chunk)[1]["next"], 1)
        self.assertEqual(assistant.push_audio("a", 1, b"", final=True)[0], 200)
        batch = assistant._take_segments()
        self.assertEqual(len(batch), 1)
        self.assertAlmostEqual(batch[0]["duration_s"], 1.0, delta=0.05)
        # Too much speech waiting: the chunk is refused for a retry, not dropped.
        assistant._backlog_s = assistant.max_backlog_s + 1
        status, reply = assistant.push_audio("b", 0, chunk)
        self.assertEqual((status, reply["busy"], reply["next"]), (503, True, 0))

    def test_mid_sentence_pieces_and_waiting_questions_become_one_answer(self):
        llm = self.FakeLlm("I cannot tell that.")
        assistant = self.assistant(llm)
        assistant.update_pose(0.0, {"position_m": [0, 0, 0], "yaw_deg": 0})
        piece = {"audio": np.zeros(1600, np.float32), "duration_s": 0.1}
        # A piece cut mid-sentence is held back until the sentence ends.
        assistant.process_segments([{**piece, "ended_by": "forced"}])
        self.assertFalse(assistant._questions)
        assistant.process_segments([{**piece, "ended_by": "silence"}])
        assistant.ask("and behind me")
        self.assertTrue(assistant.answer_pending())
        self.assertFalse(assistant.answer_pending())
        log = assistant.messages()["messages"]
        heard = [m for m in log if m["kind"] == "heard" and not m.get("partial")]
        self.assertEqual([m["text"] for m in heard], ["words1 words2", "and behind me"])
        answers = [m for m in log if m["kind"] == "answer"]
        self.assertEqual([m["text"] for m in answers], ["I cannot tell that."])
        self.assertEqual(answers[0]["reply_to"], [m["id"] for m in heard])
        self.assertTrue(llm.requests[0][-1]["content"].endswith(
            "OPERATOR SAYS: words1 words2 and behind me"))

    def test_an_answer_overtaken_by_what_the_operator_says_next_is_redone_as_one_fresh_answer(self):
        outer = self

        class Interrupted(self.FakeLlm):
            def chat_json(self, messages, timeout_s=None, schema=None):
                if not self.requests:
                    outer.spoke_again = assistant.ask("no, the time")  # while the first answer is worded
                return super().chat_json(messages, timeout_s, schema)

        llm = Interrupted("One moment please.", "I cannot tell that.")
        assistant = self.assistant(llm)
        assistant.update_pose(0.0, {"position_m": [0, 0, 0], "yaw_deg": 0})
        first = assistant.ask("how fast am I going")
        while assistant.answer_pending():
            pass
        answers = [m for m in assistant.messages()["messages"] if m["kind"] == "answer"]
        # The overtaken answer is never posted; the fresh one covers both, with
        # no trace of the unspoken exchange in what the model is shown.
        self.assertEqual([m["text"] for m in answers], ["I cannot tell that."])
        self.assertEqual(answers[0]["reply_to"], [first, self.spoke_again])
        self.assertTrue(llm.requests[1][-1]["content"].endswith("OPERATOR SAYS: how fast am I going no, the time"))
        self.assertNotIn("One moment please.", json.dumps(llm.requests[1]))
        self.assertEqual(len(llm.requests), 2)

    def test_a_reply_is_spoken_only_if_it_agrees_with_the_radar(self):
        import voice_assistant as va
        from radar_situation import situation_text, vehicle_text
        builder, view = self.scene(tracks=[self.track(1, "machine", 40, 25)],
                                   blocks=[(3, 30, 33, -8, 8)])  # wall across the path
        wall, machine = view["path_hazard"]["distance_m"], view["objects"][0]["distance_m"]
        self.assertEqual((view["path_hazard"]["kind"], view["objects"][0]["sector"]),
                         ("wall", "ahead-left"))
        facts = vehicle_text(builder.vehicle, view) + "\n" + situation_text(view)

        def check(say, **more):
            return va.check_reply({"say": say}, facts, view=view, **more)

        # Accepted, with the units written out for the speech synthesiser.
        self.assertEqual(
            check(f"The machine is off your path, {machine}m ahead on the left. "
                  f"There is a wall {wall} m ahead."),
            (f"The machine is off your path, {machine} metres ahead on the left. "
             f"There is a wall {wall} metres ahead.", None))
        for say, reason in (
                ("The wall is 35 metres ahead.", "35 m"),                     # invented distance
                (f"A worker is {machine} metres ahead.", "wrong thing"),     # that is the machine
                (f"The wall is {wall} metres behind you.", "wrong direction"),
                ("There is a pit close to the truck.", "mentioned a pit"),   # none is mapped
                ("Nothing is in your way ahead.", "nothing is in the way"),  # the wall is
                ("The path is clear.", "nothing is in the way"),             # "clear" is checked like that
                ("It is safe to drive on.", "safe"),                         # never the radar's to say
                ("You can continue driving.", "can go")):
            self.assertIn(reason, check(say)[1], say)
        stop = (str(wall), va.STOP_ORDER)
        self.assertIn("left out the distance", check("Brake!", must_have=stop)[1])
        self.assertIn("did not tell the operator to stop",
                      check(f"Wall {wall} metres ahead.", must_have=stop)[1])

    def test_the_model_writes_the_answer_and_a_rejected_reply_goes_back(self):
        _, view = self.scene(tracks=[self.track(1, "machine", 40, 25)], blocks=[(3, 30, 33, -8, 8)])
        wall = view["path_hazard"]["distance_m"]
        good = f"There is a wall {wall} metres ahead of you."
        llm = self.FakeLlm("The wall is 99 metres ahead.", good)
        assistant = self.assistant(llm)
        say, details = assistant.answer("What is on my path?", view)
        self.assertEqual((say, details["attempts"]), (good, 2))
        first, second = llm.requests
        # The standing briefing: who it is and the truck it rides in.
        self.assertIn("You are JARVIS", first[0]["content"])
        self.assertIn("9.5 m long and 5.2 m wide", first[0]["content"])
        # The question, with the facts it is about - and only those.
        asked = first[-1]["content"]
        self.assertIn(f"- wall on the path, {wall} m ahead", asked)
        self.assertTrue(asked.endswith("OPERATOR SAYS: What is on my path?"))
        self.assertNotIn("machine,", asked)
        # The rejected reply went back with the reason.
        self.assertIn("99 m", second[-1]["content"])
        # Earlier exchanges go along, so a follow-up makes sense.
        assistant.answer("and behind?", view)
        self.assertEqual([message["content"] for message in llm.requests[-1][1:3]],
                         ["OPERATOR SAYS: What is on my path?", json.dumps({"say": good})])
        # Nothing fit to speak: the operator is not left in silence.
        stubborn = self.assistant(self.FakeLlm("The wall is 99 metres ahead."), answer_attempts=2)
        stubborn.ask("what is on my path")
        stubborn.answer_pending()
        notice = stubborn.messages()["messages"][-1]
        self.assertEqual((notice["kind"], notice["source"], notice["text"]),
                         ("answer", "fallback", "Not sure I got that. Say it again?"))
        self.assertIn("99 m", notice["reason"])

    def test_can_i_go_is_answered_with_the_radar_s_own_verdict_in_a_few_words(self):
        llm = self.FakeLlm("not asked for any of this")

        def talk(blocks=(), tracks=()):
            _, view = self.scene(0.0, tracks, blocks)
            assistant = self.assistant(llm)
            return view, lambda text: assistant.answer(text, view)[0]

        _, say = talk()
        self.assertEqual(say("Can I go?"), "Yes. Clear for 40 metres ahead.")
        self.assertEqual(say("I am reversing now."), "Copy. Clear for 40 metres behind.")
        self.assertEqual(say("Okay, thanks."), "Anytime.")
        # A wall right across, close: no - with the reason, the room, and the other way.
        view, say = talk([(3, 11, 13, -30, 30)])
        wall = view["path_hazard"]["distance_m"]
        self.assertEqual(say("I am asking, can I go?"), f"No. Wall {wall} metres ahead, no way past.")
        self.assertEqual(say("Why not?"), f"Wall {wall} metres ahead, no way past.")
        self.assertEqual(say("How much room do I have?"), f"{wall} metres to the wall ahead. Sides open.")
        self.assertEqual(say("And if I reverse?"), "Yes. Clear for 40 metres behind.")
        self.assertEqual(say("Which way should I go?"),
                         f"Wall {wall} metres ahead, no way past. Clear for 40 metres behind.")
        # Further off it is a yes, as far as the wall.
        view, say = talk([(3, 30, 33, -30, 30)])
        self.assertEqual(say("Is my path clear?"), f"Yes. {view['path_hazard']['distance_m']} metres to the wall ahead.")
        # Someone right beside the truck: no, whichever way.
        _, say = talk(tracks=[self.track(1, "human", 1.0, 5.5)])
        self.assertEqual(say("Can I back up?"), "No. Person 3 metres to the left.")
        self.assertEqual(say("Is he moving?"), "Person 3 metres to the left, not moving.")
        self.assertEqual(llm.requests, [])   # none of it waited for the model

    def test_a_way_past_is_measured_offered_and_called_out_while_guiding(self):
        import radar_situation
        # A block on the right half of the path, a wall along the left: a gap between them.
        terrain = radar_situation.TerrainIndex(self.snapshot([(5, 13, 16, -6, 1), (3, -20, 60, 12, 14)]))
        builder = radar_situation.ViewBuilder()

        def at(x, speed=0.0):
            return builder.build(float(x), self.pose(speed, x), [], terrain, True, 0.5)

        view = at(0)
        past = view["room"]["ahead"]["past"]
        self.assertEqual((past["left"]["gap_m"], past["left"]["fits"], past["left"]["to"]), (11, True, "wall"))
        self.assertEqual((past["right"]["open"], past["right"]["fits"]), (True, True))
        self.assertEqual(view["room"]["beside"]["left"], {"m": 9, "kind": "wall", "at_m": 0})
        assistant = self.assistant(self.FakeLlm("not asked"))
        self.assertEqual(assistant.answer("Can I go?", view)[0],
                         "Not straight on. Obstacle 10 metres ahead. Gap on the left, 11 metres. "
                         "Shall I guide you?")
        self.assertEqual(assistant.answer("How wide is the gap?", view)[0],
                         "Gap on the left: 11 metres. Gap on the right: at least 14 metres.")
        assistant.answer("Can I go?", view)
        self.assertEqual(assistant.answer("Yes.", view)[0],
                         "Okay, guiding. Obstacle 10 metres ahead. Gap on the left, 11 metres.")
        self.assertEqual(assistant.state()["guiding"], "ahead")

        def called():
            return [m["text"] for m in assistant.messages()["messages"] if m["kind"] == "guide"]

        # Creeping up to it: the distance in front as it changes, no more
        # often than every few seconds, and "Stop" when it is right there.
        for now, x in ((10.0, 2), (11.0, 3), (13.5, 5), (17.0, 8), (20.5, 8)):
            assistant._guide_step(at(x, 1.5), now)
        self.assertEqual(called(), ["Obstacle ahead, 8 metres.", "Front 5.", "Stop. Front 2."])
        self.assertEqual(assistant.messages()["messages"][-1]["priority"], "critical")
        self.assertEqual(assistant.answer("Thanks, I'm through.", view)[0], "Copy. Guiding off.")
        self.assertIsNone(assistant.state()["guiding"])
        # Guiding is for creeping: at speed it ends and the STOP alerts take over.
        assistant.answer("Guide me past it.", view)
        assistant._guide_step(at(0, 5.0), 30.0)
        self.assertEqual(called()[-1], "Too fast to guide. Guiding off.")
        self.assertIsNone(assistant.state()["guiding"])
        # Nobody is driven round at close quarters; a narrow lane gives its width.
        _, crowded = self.scene(tracks=[self.track(1, "human", 14.0, 0.5)])
        self.assertIsNone(crowded["room"]["ahead"]["past"])
        _, lane = self.scene(blocks=[(3, -40, 60, 5, 7), (1, -40, 60, -30, -5, -4.0)])
        self.assertEqual(lane["room"]["ahead"]["width"]["m"], 10)
        self.assertEqual(self.assistant().answer("How much room on the sides?", lane)[0],
                         "Left: 2 metres to the wall. Right: 2 metres to the drop-off edge.")

    def test_a_reply_is_brisk_and_never_goes_against_the_radar_s_verdict(self):
        import voice_assistant as va
        from radar_situation import situation_text, vehicle_text
        builder, view = self.scene(blocks=[(3, 11, 13, -30, 30)])   # a wall close ahead; behind is free
        announcer = va.HazardAnnouncer()
        checks = {side: va.go_check(view, side, announcer) for side in ("ahead", "behind")}
        self.assertEqual([checks[side]["answer"] for side in checks], ["no", "yes"])
        facts = vehicle_text(builder.vehicle, view) + "\n" + situation_text(view)

        def check(say, **more):
            return va.check_reply({"say": say}, facts, view=view, checks=checks, **more)

        self.assertEqual(check("Operator, clear for 40 metres behind.", address="operator"),
                         ("Clear for 40 metres behind.", None))
        self.assertEqual(check("You can reverse, clear for 40 metres behind.")[1], None)
        self.assertIn("can go, but the RADAR CHECK says: NO", check("You can go.")[1])
        self.assertIn("nothing is in the way ahead", check("Clear ahead.")[1])
        self.assertIn("at most 5", check("There is a wall right ahead.", max_words=5)[1])
        self.assertIn("in one sentence", check("There is a wall right ahead of the truck.", sentence_words=6)[1])

    def test_only_a_stop_is_announced_and_hazards_are_announced_together(self):
        import voice_assistant as va
        crowded = [(3, 18, 20, -4, 4), (6, 31, 36, -5, 5)]  # a wall, then a pit, on the path
        _, view = self.scene(7.0, [self.track(1, "human", 23.5, 0)], crowded)
        announcer = va.HazardAnnouncer()
        event = announcer.update(view, 0.0)
        # One event for everything in the danger zone, nearest first.
        self.assertEqual((event["priority"], [hazard["kind"] for hazard in event["hazards"]]),
                         ("critical", ["wall", "person", "pit"]))
        nearest = event["hazards"][0]["distance_m"]
        self.assertLessEqual(nearest, view["stopping_m"])
        self.assertIsNone(announcer.update(view, 1.0))       # not said again at once,
        self.assertIsNone(announcer.update(view, 4.5))       # nor within five seconds
        self.assertIsNotNone(announcer.update(view, 5.5))    # still critical: repeated
        # The time between announcements is a setting.
        often = va.HazardAnnouncer(every_s=1.0, repeat_s=1.0)
        self.assertIsNotNone(often.update(view, 0.0))
        self.assertIsNotNone(often.update(view, 1.5))
        # Something more serious than the last announcement is not kept waiting.
        _, mild = self.scene(5.5, blocks=[(3, 38, 40, -4, 4)])
        rising = va.HazardAnnouncer("warning")
        self.assertEqual(rising.update(mild, 0.0)["priority"], "warning")
        self.assertEqual(rising.update(view, 1.0)["priority"], "critical")
        # A hazard the truck can still stop for is not announced by default.
        _, far = self.scene(5.5, blocks=[(3, 38, 40, -4, 4)])
        self.assertGreater(far["path_hazard"]["distance_m"], va.HazardAnnouncer().range_m(far))
        self.assertIsNone(va.HazardAnnouncer().update(far, 0.0))
        self.assertEqual(va.HazardAnnouncer("warning").update(far, 0.0)["priority"], "warning")
        # Nor is anything while the truck stands.
        self.assertIsNone(va.HazardAnnouncer().update(self.scene(0.0, blocks=crowded)[1], 0.0))
        # Driving off the end of the mapped ground is a reason to stop.
        _, edge = self.scene(7.0, ground=(-45, 20))
        self.assertEqual([hazard["kind"] for hazard in va.HazardAnnouncer().update(edge, 0.0)["hazards"]],
                         ["unmapped ground"])
        # The model words the announcement...
        worded = f"Stop now, wall {nearest} metres ahead, and two more beyond it."
        assistant = self.assistant(self.FakeLlm(worded))
        assistant.announce(event, view)
        said = assistant.messages()["messages"][-1]
        self.assertEqual((said["kind"], said["priority"], said["source"], said["text"]),
                         ("hazard", "critical", "ollama", worded))
        # ...and if what it wrote cannot be used, the stop is still announced.
        assistant = self.assistant(self.FakeLlm("Careful out there."))
        assistant.announce(event, view)
        said = assistant.messages()["messages"][-1]
        self.assertEqual((said["source"], said["text"]),
                         ("fallback", f"Stop. 3 hazards, nearest: wall {nearest} metres ahead."))

    def test_objects_and_a_drop_off_edge_beside_the_truck_are_announced_close_by(self):
        import voice_assistant as va

        def said(view, **settings):
            event = va.HazardAnnouncer(**settings).update(view, 0.0)
            return event and (event["priority"],
                              [(h["kind"], h["distance_m"], h["where"]) for h in event["hazards"]])

        def edge(x0, x1):
            """A drop-off across the path: the lip the map calls an edge, the ground 4 m lower beyond it."""
            return [(4, x0, x1, -4, 4), (1, x1, 70, -30, 30, -4.0)]

        # A machine beside the moving truck, off its path, 4 m from its side.
        _, view = self.scene(2.0, [self.track(1, "machine", 2, 7)])
        self.assertEqual(view["objects"][0]["on_path"], {})
        self.assertEqual(said(view), ("critical", [("machine", 4, "left")]))
        self.assertIn("machine right beside the truck, 4 m to the left",
                      va.event_task(va.HazardAnnouncer().update(view, 0.0)))
        self.assertIsNone(said(view, side_alert_m=3.0))   # the distance is a setting
        self.assertIsNone(said(view, side_alert_m=0))     # and 0 switches it off
        # One the truck has already driven past (behind its tail) is left alone.
        _, passed = self.scene(2.0, [self.track(1, "machine", -9, 4)])
        self.assertLessEqual(passed["objects"][0]["distance_m"], 5)
        self.assertIsNone(said(passed))
        # A STOP for something the truck is driving AT does not wait behind
        # an alert for something beside it (nor for the 5 s between announcements).
        announcer = va.HazardAnnouncer()
        self.assertIsNotNone(announcer.update(view, 0.0))
        _, wall_too = self.scene(2.0, [self.track(1, "machine", 2, 7)], [(3, 10, 12, -4, 4)])
        self.assertEqual([h["kind"] for h in announcer.update(wall_too, 1.0)["hazards"]], ["wall", "machine"])
        # The same for a drop-off that runs along the truck's side (a lip the map
        # calls an edge, the ground 4 m lower beyond it): each flank is checked on
        # its own, so it is found whatever else is nearer.
        _, rim = self.scene(2.0, blocks=[(4, -2, 6, 4, 6), (1, -2, 6, 6, 30, -4.0)])
        self.assertIsNone(rim["path_hazard"])
        self.assertEqual(said(rim), ("critical", [("drop-off edge", 3, "left")]))
        self.assertIsNone(said(rim, side_edge_alert_m=0))
        self.assertIsNone(said(self.scene(2.0, blocks=[(4, -14, -9, -3, 3)])[1]))  # behind the tail
        # (also when another stretch of edge lies on the path far ahead)
        _, bend = self.scene(2.0, blocks=[(4, -2, 6, 4, 6), (1, -2, 6, 6, 30, -4.0)] + edge(30, 32))
        self.assertEqual(said(bend)[1][0], ("drop-off edge", 3, "left"))
        # A drop-off already announced AHEAD does not hide one that then shows
        # up at the SIDE: that is news. The alert names both - first the one
        # the truck is driving at, then the one beside it - from the radar's
        # own figures.
        announcer = va.HazardAnnouncer()
        _, front = self.scene(2.0, blocks=edge(6, 8))
        self.assertEqual([h["where"] for h in announcer.update(front, 0.0)["hazards"]], ["ahead"])
        _, front_and_side = self.scene(2.0, blocks=edge(6, 8) + [(4, -2, 6, -7, -5), (1, -2, 6, -30, -7, -4.0)])
        self.assertIsNone(announcer.update(front_and_side, 3.0))          # not within five seconds
        event = announcer.update(front_and_side, 6.0)
        self.assertEqual(([(h["distance_m"], h["where"]) for h in event["hazards"]], event["named"]),
                         ([(4, "ahead"), (4, "right")], 2))
        self.assertEqual(va.event_fallback(event),
                         "Stop. Drop-off edge 4 metres ahead. Drop-off edge 4 metres to the right.")
        assistant = self.assistant(self.FakeLlm("Stop. Drop-off edge 4 metres to the right."))
        assistant.announce(event, front_and_side)
        said_both = assistant.messages()["messages"][-1]
        self.assertEqual((said_both["source"], said_both["text"]), ("data", va.event_fallback(event)))
        # Creeping along a drop-off 2 m from the truck's side towards a person:
        # the person it is driving at comes first, the edge is not left out -
        # also while the person is still beyond the range the truck stops in.
        rim_left = [(4, -8, 30, 3, 5), (1, -8, 30, 5, 30, -4.0)]
        for ahead_m in (9.5, 17.5):
            _, towards = self.scene(0.6, [self.track(1, "human", ahead_m, 0)], rim_left)
            event = va.HazardAnnouncer().update(towards, 0.0)
            person_m = event["hazards"][0]["distance_m"]
            self.assertEqual((person_m > va.HazardAnnouncer().range_m(towards), event["priority"], event["named"]),
                             (ahead_m > 10, "critical", 2))
            self.assertEqual(va.event_fallback(event),
                             f"Stop. Person {person_m} metres ahead. Drop-off edge 2 metres to the left.")
        # The edge was announced alone; then someone steps onto the path: said
        # at once, the person first.
        announcer = va.HazardAnnouncer()
        self.assertEqual(va.event_fallback(announcer.update(self.scene(1.0, blocks=rim_left)[1], 0.0)),
                         "Stop. Drop-off edge 2 metres to the left.")
        _, stepped_in = self.scene(1.0, [self.track(1, "human", 9.5, 0)], rim_left)
        self.assertTrue(va.event_fallback(announcer.update(stepped_in, 1.0)).startswith("Stop. Person "))
        # Something far down the path does not lead a STOP that is about the edge beside the truck.
        _, far_wall = self.scene(0.6, blocks=rim_left + [(3, 34, 36, -4, 4)])
        event = va.HazardAnnouncer().update(far_wall, 0.0)
        self.assertEqual(([h["kind"] for h in event["hazards"]], event["named"]), (["drop-off edge", "wall"], 1))
        # On the path itself the nearest hazard stays the one named, also when
        # another kind of hazard turns up further along.
        announcer = va.HazardAnnouncer()
        self.assertIsNotNone(announcer.update(self.scene(7.0, blocks=[(3, 20, 22, -4, 4)])[1], 0.0))
        further = announcer.update(self.scene(7.0, blocks=[(3, 20, 22, -4, 4), (6, 34, 38, -4, 4)])[1], 6.0)
        self.assertEqual([h["kind"] for h in further["hazards"]], ["wall", "pit"])
        # ...while one ON the path is a hazard ahead like any other: a STOP
        # from as far as the truck needs to stop,
        _, ahead = self.scene(7.0, blocks=edge(28, 30))
        found = ahead["path_hazard"]
        self.assertEqual((found["kind"], found["distance_m"] > 20), ("drop-off edge", True))
        self.assertEqual(said(ahead), ("critical", [("drop-off edge", found["distance_m"], "ahead")]))
        # unless it is given a fixed distance of its own: then it is announced
        # only that close, and until then not named in another hazard's STOP.
        self.assertIsNone(said(ahead, path_edge_alert_m=5.0))
        _, close = self.scene(2.0, blocks=edge(7, 9))
        self.assertEqual(said(close, path_edge_alert_m=5.0)[0], "critical")
        _, both = self.scene(7.0, blocks=edge(28, 30) + [(3, 36, 38, -4, 4, -4.0)])
        self.assertEqual([kind for kind, _m, _where in said(both, path_edge_alert_m=5.0)[1]], ["wall"])

    def test_a_lip_is_a_drop_off_on_the_path_only_where_the_ground_under_the_truck_falls(self):
        import voice_assistant as va

        def ahead(view):
            return [(hazard["kind"], hazard["distance_m"]) for hazard in view["paths"]["ahead"]["hazards"]]

        # A haul road down the side of a pit: the lip cells of the drop beside
        # it reach under the truck's right side all the way along, and the
        # ground falls to the right of them - beside the path, not on it.
        alongside = [(4, -8, 60, -4, -2), (1, -8, 60, -30, -4, -4.0)]
        _, view = self.scene(2.0, blocks=alongside)
        self.assertEqual(ahead(view), [])
        self.assertEqual(view["beside"]["right"]["distance_m"], 1)
        event = va.HazardAnnouncer().update(view, 0.0)
        self.assertEqual([(h["kind"], h["where"]) for h in event["hazards"]], [("drop-off edge", "right")])
        # Where the drop then cuts into the road, under the truck's right side
        # alone, it is on the path: counted from the near side of the last lip cell.
        _, view = self.scene(2.0, blocks=alongside + [(4, 18, 20, -4, -1), (1, 20, 60, -30, -1, -4.0)])
        self.assertEqual(ahead(view), [("drop-off edge", 16)])
        # No returns from beyond a lip (the face below it lies in the radar's
        # shadow): the drop is where that mapped ground ends - not just "unmapped".
        _, view = self.scene(7.0, blocks=[(4, 18, 20, -4, 4)], ground=(-45, 20))
        self.assertEqual((ahead(view), view["paths"]["ahead"]["mapped_m"]), ([("drop-off edge", 16)], 16))
        self.assertEqual([hazard["kind"] for hazard in va.HazardAnnouncer().update(view, 0.0)["hazards"]],
                         ["drop-off edge", "unmapped ground"])
        # A mound on the path that no truck climbs: coming down from it is no drop-off.
        _, view = self.scene(2.0, blocks=[(2, 12, 16, -1, 4, 2.7)])
        self.assertEqual(ahead(view), [])
        # A side that comes to run along the very rim is as good as over it
        # (the cells are metres wide): here the ground falls 0.4 m outside the
        # truck's right side from 20 m on, with the side itself still on the lip.
        closing_in = [(4, -8, 20, -6, -5), (1, -8, 20, -30, -6, -4.0), (4, 20, 60, -3, -2), (1, 20, 60, -30, -3, -4.0)]
        _, view = self.scene(2.0, blocks=closing_in)
        self.assertEqual(ahead(view), [("drop-off edge", 15)])
        import radar_situation as situation
        own_width_only = situation.ViewBuilder(edge_margin_m=0.0).build(
            0.0, self.pose(2.0), [], situation.TerrainIndex(self.snapshot(closing_in)), True, 0.5)
        self.assertEqual(ahead(own_width_only), [])
        # A lip at the very end of the checked stretch (40 m): that the ground
        # falls beyond it shows only past that end, and is looked for there.
        _, view = self.scene(2.0, blocks=[(4, 37, 41, -4, 4), (1, 41, 70, -30, 30, -4.0)])
        self.assertEqual([kind for kind, _distance in ahead(view)], ["drop-off edge"])
        _, view = self.scene(2.0, blocks=[(4, 37, 41, -4, 4)])
        self.assertEqual(ahead(view), [])

    def test_ground_falling_away_at_the_truck_s_side_is_a_drop_off_there(self):
        import radar_situation as situation

        def flanks(ground_at, walls=(), edges=()):
            """Flat ground at 0 m, changed by ground_at(y) (None = no radar return there)."""
            cells = []
            for x in range(-20, 30):
                for y in range(-25, 25):
                    ground = ground_at(y)
                    if ground is not None:
                        cells.append([x + 0.5, y + 0.5, ground, 3 if y in walls else 4 if y in edges else 1])
            terrain = situation.TerrainIndex({"cell_m": 1.0, "cells": cells, "age_s": None})
            view = situation.ViewBuilder().build(0.0, self.pose(2.0), [], terrain, True, 0.5)
            return view, {flank: found and found["distance_m"] for flank, found in view["beside"].items()}

        # Level ground: nothing. (The truck's flanks are 2.6 m off its centreline.)
        self.assertEqual(flanks(lambda y: 0.0)[1], {"left": None, "right": None})
        # The ground 4 m lower from 4 m beyond the left flank on: a drop-off there,
        # whether or not the map has called any cell an edge.
        view, found = flanks(lambda y: -4.0 if y >= 7 else 0.0)
        self.assertEqual(found, {"left": 4, "right": None})
        self.assertIn("a drop-off edge 4 m to the left; no drop-off found to the right",
                      situation.situation_text(view))
        self.assertIn("drop-off edge", situation.present_kinds(view))
        # The face below a rim lies in the radar's shadow: no returns for some
        # metres, then ground far below. Still a drop-off, where the high ground ends.
        self.assertEqual(flanks(lambda y: 0.0 if y > -6 else None if y > -12 else -6.0)[1],
                         {"left": None, "right": 2})
        # A gentle slope is not one, and neither is ground that is merely unmapped,
        # nor a bank beside the road that steps back down to the truck's own level.
        self.assertEqual(flanks(lambda y: -0.3 * max(0, y - 4))[1], {"left": None, "right": None})
        self.assertEqual(flanks(lambda y: 0.0 if y < 6 else None)[1], {"left": None, "right": None})
        self.assertEqual(flanks(lambda y: 2.5 if 4 <= y < 7 else 0.0)[1], {"left": None, "right": None})
        # The map calls any flat cell high above a neighbour an edge. At the truck's
        # own level that is the rim; 3 m above it, it is the top of a raised block.
        self.assertEqual(flanks(lambda y: -4.0 if y >= 8 else 0.0, edges=(7,))[1], {"left": 5, "right": None})
        # The edge cell is the flat lip, not the drop: the distance is to where the
        # ground falls (above: 8 m out, 5 m from the flank). The fall next to a lip
        # may lie in another direction - level ground beyond it on this side: no drop
        # here - and where the map ends on a lip, the drop is where it ends.
        self.assertEqual(flanks(lambda y: 0.0, edges=(7,))[1], {"left": None, "right": None})
        self.assertEqual(flanks(lambda y: 0.0 if y < 8 else None, edges=(7,))[1], {"left": 5, "right": None})
        self.assertEqual(flanks(lambda y: 3.0 if 7 <= y < 9 else 0.0, edges=(7, 8))[1],
                         {"left": None, "right": None})
        # ... also where the ground under the standing truck itself was never seen.
        self.assertEqual(flanks(lambda y: None if abs(y) < 3 else 3.0 if 7 <= y < 9 else 0.0, edges=(7, 8))[1],
                         {"left": None, "right": None})
        # ... and where a bank leads up to it: the truck does not get up there.
        self.assertEqual(flanks(lambda y: 2.5 if 5 <= y < 9 else 0.0, edges=(8,))[1], {"left": None, "right": None})

        def ahead(height, beyond=0.0):
            """What the path scan names an "edge" cell 33 m ahead, on ground `height` above the truck's,
            with the ground beyond that cell `beyond` above the truck's."""
            cells = [[x + 0.5, y + 0.5, beyond if x >= 36 else height if x >= 30 else 0.0, 4 if 33 <= x < 36 else 1]
                     for x in range(-20, 60) for y in range(-10, 10)]
            terrain = situation.TerrainIndex({"cell_m": 1.0, "cells": cells, "age_s": None})
            view = situation.ViewBuilder().build(0.0, self.pose(2.0), [], terrain, True, 0.5)
            return [hazard["kind"] for hazard in view["paths"]["ahead"]["hazards"]]

        self.assertEqual(ahead(0.0, beyond=-4.0), ["drop-off edge"])
        self.assertEqual(ahead(2.5), ["wall"])
        # A berm between the truck and the drop: nothing to announce beyond it.
        self.assertEqual(flanks(lambda y: -4.0 if y >= 7 else 0.0, walls=(5,))[1], {"left": None, "right": None})
        # The map calls anything steep a wall - also the face going down from a
        # rim. That one stands on nothing: it is the drop itself.
        self.assertEqual(flanks(lambda y: -4.0 if y >= 7 else 0.0, walls=(7, 8, 9))[1], {"left": 4, "right": None})

    def test_a_stop_allows_for_the_time_to_say_it_and_stands_until_the_hazard_is_left_behind(self):
        import radar_situation
        import voice_assistant as va
        terrain = radar_situation.TerrainIndex(self.snapshot([(3, 30, 32, -4, 4)]))  # a wall across the path
        builder = radar_situation.ViewBuilder()

        def at(time_s, x, speed):
            return builder.build(time_s, self.pose(speed, x), [], terrain, True, 0.5)

        announcer = va.HazardAnnouncer()
        # Rolling steadily the truck can still stop for the wall; speeding up
        # at it from the same place it cannot: the speed it will have reached
        # by the time the alert is worded, heard and acted on is what counts.
        self.assertIsNone(announcer.update(at(0.0, 3, 2.0), 0.0))
        speeding = at(0.5, 4, 3.0)
        first = announcer.update(speeding, 0.5)
        self.assertEqual((speeding["accel"], first["priority"], first["kept"]),
                         ("speeding up", "critical", False))
        self.assertGreater(first["hazards"][0]["distance_m"], speeding["stopping_m"] + 6)
        # More time allowed for the announcement: a longer range.
        self.assertGreater(va.HazardAnnouncer(lead_s=4.0).range_m(speeding), announcer.range_m(speeding))
        # The alert stands while the truck is stopped or backs away a little...
        self.assertIsNone(announcer.update(at(1.5, 10, 0.0), 1.5))
        self.assertIsNone(announcer.update(at(2.5, 6, -1.0), 2.5))
        self.assertEqual(announcer.standing, ["ahead"])
        # ...so driving at the wall again is announced as the same alert,
        # without waiting until the truck is fast enough for the wall to be
        # critical anew - once five seconds have passed since it was said.
        at(3.0, 8, 0.9)
        self.assertIsNone(announcer.update(at(3.5, 8.2, 1.0), 3.5))
        at(6.0, 8.4, 0.9)
        back = at(6.5, 8.6, 1.0)
        again = announcer.update(back, 6.5)
        self.assertEqual((back["accel"], again["priority"], again["kept"], again["alert"]),
                         ("steady", "critical", True, first["alert"]))
        self.assertGreater(again["hazards"][0]["distance_m"], announcer.range_m(back))
        # The model words the alert once; said again, its wording is used
        # with the distance of now, without asking the model.
        was, now = first["hazards"][0]["distance_m"], again["hazards"][0]["distance_m"]
        self.assertNotEqual(was, now)
        llm = self.FakeLlm(f"Stop now, wall on the path {was} metres ahead.")
        assistant = self.assistant(llm)
        assistant.announce(first, speeding)
        assistant.announce(again, back)
        said = assistant.messages()["messages"][-1]
        self.assertEqual((len(llm.requests), said["source"], said["text"]),
                         (1, "kept", f"Stop now, wall on the path {now} metres ahead."))
        # Once the wall is out of the danger zone the alert is dropped; the
        # next approach is a new one.
        self.assertIsNone(announcer.update(at(20.0, -30, 0.0), 20.0))
        self.assertEqual(announcer.standing, [])
        at(30.0, 3, 2.0)
        new = announcer.update(at(30.5, 4, 3.0), 30.5)
        self.assertEqual((new["kept"], new["alert"]), (False, first["alert"] + 1))

    def test_the_greeting_is_given_once_per_run_unless_set_otherwise(self):
        assistant = self.assistant(self.FakeLlm("Good morning, operator."))
        self.assertTrue(assistant.greet())
        self.assertFalse(assistant.greet())   # switched off and on again, or the page reloaded
        always = self.assistant(greeting="always")
        self.assertTrue(always.greet() and always.greet())
        self.assertFalse(self.assistant(greeting="never").greet())

    def test_hands_free_needs_the_wake_word_and_only_answers(self):
        assistant = self.assistant(self.FakeLlm("Good morning operator, how can I help?"))
        self.assertTrue(assistant.wakes("Hey Jarvis, what's up!"))
        self.assertTrue(assistant.wakes("Hey, Jervis."))             # as a recogniser may hear it
        self.assertFalse(assistant.wakes("the service is fine"))
        self.assertTrue(assistant.says_bye("Goodbye, Jarvis."))
        self.assertTrue(assistant.says_bye("By Jarvis."))            # as Whisper heard "Bye Jarvis"
        # Nothing is announced unprompted while hands-free is on.
        assistant.update_pose(0.0, self.pose(7.0))
        assistant.update_terrain(self.snapshot([(3, 18, 20, -4, 4)]))
        assistant.set_settings({"hands_free": True})
        assistant.evaluate_hazards()
        self.assertEqual(assistant.messages()["messages"], [])
        self.assertFalse(assistant.greet())                          # nor a greeting
        # (A setting lets a STOP through in this mode.)
        loud = self.assistant(self.FakeLlm("Stop now, wall 15 metres ahead."), hands_free_announce="critical")
        loud.update_pose(0.0, self.pose(7.0))
        loud.update_terrain(self.snapshot([(3, 18, 20, -4, 4)]))
        loud.set_settings({"hands_free": True})
        loud.evaluate_hazards()
        self.assertEqual([said["kind"] for said in loud.messages()["messages"]], ["hazard"])
        # Speech counts only after the wake word...
        self.assertIsNone(assistant.ask("is the path clear", source="voice"))
        self.assertIsNotNone(assistant.ask("Hey Jarvis, what's up!", source="voice"))
        self.assertTrue(assistant.in_conversation())
        assistant.answer_pending()
        self.assertEqual(assistant.messages()["messages"][-1]["text"],
                         "Good morning operator, how can I help?")
        # ...then the conversation stays open without it,
        self.assertIsNotNone(assistant.ask("is the path clear", source="voice"))
        # until it has been quiet for too long,
        assistant._talk_until = 0.0
        assistant._close_conversation_if_idle()
        self.assertIsNone(assistant.ask("is the path clear", source="voice"))
        # or the operator says goodbye.
        assistant.ask("Hey Jarvis", source="voice")
        assistant.ask("bye Jarvis", source="voice")
        assistant.answer_pending()
        self.assertFalse(assistant.in_conversation())
        self.assertEqual(assistant.state()["talk_until"], 0)

    def test_settings_come_from_a_json_file_and_are_re_read(self):
        import os
        import voice_assistant as va
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "jarvis.json")
            Path(path).write_text(json.dumps({
                "model": "qwen3:14b", "session_idle_s": 5, "temperature": "hot", "bogus": 1}))
            with self.assertLogs("assistant", "WARNING"):
                config = va.load_config(path)
            self.assertEqual((config["model"], config["session_idle_s"]), ("qwen3:14b", 5))
            self.assertEqual(config["temperature"], va.CONFIG_DEFAULTS["temperature"])  # wrong type
            self.assertNotIn("bogus", config)
            with self.assertLogs("assistant", "WARNING"):
                self.assertEqual(va.load_config(path, {"model": "llama3.2:3b"})["model"], "llama3.2:3b")
                assistant = va.VoiceAssistant(config_path=path, llm=self.FakeLlm("Hello."),
                                              transcriber=self.FakeTranscriber())
            self.assertFalse(assistant.reload_config())
            Path(path).write_text(json.dumps({"name": "FRIDAY", "announce": "warning"}))
            os.utime(path, (time.time() + 5, time.time() + 5))
            self.assertTrue(assistant.reload_config())
            self.assertTrue(assistant.wakes("hey Friday"))
            self.assertEqual(assistant.state()["announce"], "warning")
            self.assertIn("You are FRIDAY", assistant.briefing(None))

    def test_announcement_settings_changed_from_the_pipeline_page_apply_at_once_and_are_saved(self):
        import os
        import voice_assistant as va
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "jarvis.json")
            written = '{\n  "_note": "kept as it is",\n\n  "side_edge_alert_m": 5.0,\n  "model": "llama3.2:3b"\n}\n'
            Path(path).write_text(written)
            assistant = va.VoiceAssistant(config_path=path, llm=self.FakeLlm("Hello."),
                                          transcriber=self.FakeTranscriber())
            shown = assistant.describe_settings()["settings"]
            self.assertEqual((shown["side_edge_alert_m"]["value"], shown["announce"]["choices"]),
                             (5.0, ["critical", "warning", "caution"]))
            reply = assistant.update_settings({"side_edge_alert_m": 12, "side_alert_m": 3, "announce": "warning"})
            self.assertEqual((reply["saved"], reply["settings"]["side_edge_alert_m"]["value"]), (path, 12.0))
            self.assertEqual((assistant.announcer.side_edge_alert_m, assistant.announcer.side_alert_m,
                              assistant.state()["announce"]), (12.0, 3.0, "warning"))
            # Only the values change in the file: notes and layout stay, new keys go at the end.
            self.assertEqual(Path(path).read_text(), written.replace("5.0", "12.0").replace(
                '"llama3.2:3b"\n', '"llama3.2:3b",\n  "side_alert_m": 3.0,\n  "announce": "warning"\n'))
            # A wrong value changes nothing, and only announcement settings can be set this way.
            for wrong in ({"side_alert_m": 1, "path_edge_alert_m": -1}, {"announce": "loud"}, {"model": "x"}, {}):
                with self.assertRaises(ValueError):
                    assistant.update_settings(wrong)
            self.assertEqual(assistant.announcer.side_alert_m, 3.0)
        # Without a settings file the change still applies, for this run.
        unsaved = self.assistant()
        self.assertIsNone(unsaved.update_settings({"side_alert_m": 0})["saved"])
        self.assertEqual(unsaved.announcer.side_alert_m, 0.0)

    def test_view_reads_the_map_like_the_hud(self):
        import radar_situation as situation
        cells = [[x + 0.5, y + 0.5, 0.0, 1] for x in range(0, 60) for y in range(-5, 5)]
        cells += [[x + 0.5, y + 0.5, -3.0, 6] for x in range(30, 34) for y in range(-2, 2)]
        ages = [10.0] * len(cells)
        pose = {"position_m": [0, 0, 2], "yaw_deg": 0, "velocity_mps": [5, 0, 0],
                "yaw_rate_radps": 0.0}
        human = {"track_id": 7, "position_m": [12.0, 9.0, 1.0], "speed_mps": 1.2,
                 "class": "human", "class_confidence": 0.9}
        clutter = {**human, "track_id": 8, "class": "clutter"}
        builder = situation.ViewBuilder()
        terrain = situation.TerrainIndex({"cell_m": 1.0, "cells": cells, "age_s": ages})
        builder.note_tracks([human, clutter], terrain)
        view = builder.build(0.0, pose, [human, clutter], terrain, True)
        # Pit starts 30 m from the cab; the front bumper is 3.5 m ahead of it.
        self.assertEqual(view["path_hazard"], {"kind": "pit", "distance_m": 27, "where": "ahead",
                                               "source": "map", "firm": True})
        self.assertEqual([(o["kind"], o["sector"], o["firm"]) for o in view["objects"]],
                         [("person", "ahead-left", False)])  # seen in one window only
        # The person stands 9 m off the centreline: beside the path, not on it.
        self.assertEqual((view["objects"][0]["on_path"], view["objects"][0]["beside_m"]),
                         ({}, {"ahead": 6}))
        builder.note_tracks([human, clutter], terrain)
        self.assertTrue(builder.build(0.0, pose, [human], terrain, True)["objects"][0]["firm"])
        # 18 km/h: 1.5 s to react plus braking at 2.5 m/s2.
        self.assertEqual((view["speed_kmh"], view["stopping_m"]), (18, 13))
        # Cells the map met moments ago are not hazards yet; a stale map is said so.
        young = situation.TerrainIndex({"cell_m": 1.0, "cells": cells, "age_s": [1.0] * len(cells)})
        self.assertIsNone(builder.build(0.0, pose, [], young, True)["path_hazard"])
        self.assertIn("NOT updating", situation.situation_text(builder.build(0.0, pose, [], terrain, False)))
        # The map covers the whole danger zone here; with ground cells only to
        # x = 30 the path counts as mapped to the near side of the last cell
        # (x = 29), 25.5 m past the front bumper.
        self.assertEqual((view["paths"]["ahead"]["reach_m"], view["paths"]["ahead"]["mapped_m"]),
                         (40, None))
        # While steering, the path is followed only so far round the turn, so
        # it does not sweep over ground beside the truck: 45 degrees of the
        # turn by default (here a 12 m radius).
        steering = {**pose, "yaw_rate_radps": view["speed_mps"] / 12.0}
        self.assertEqual(builder.build(0.0, steering, [], terrain, True)["paths"]["ahead"]["reach_m"], 9)
        wide = situation.ViewBuilder(path_max_turn_deg=80.0)
        self.assertEqual(wide.build(0.0, steering, [], terrain, True)["paths"]["ahead"]["reach_m"], 17)
        short = situation.TerrainIndex({"cell_m": 1.0, "cells": [c for c in cells if c[0] < 30 and c[3] == 1],
                                        "age_s": None})
        self.assertEqual(builder.build(0.0, pose, [], short, True)["paths"]["ahead"]["mapped_m"], 26)
        # Mapped ground that falls away (a bench 6 m below, seen past the rim)
        # is a drop-off edge even before the map classifies one.
        bench = [[c[0], c[1], -6.0 if c[0] > 30 else 0.0, 2 if c[0] > 30 else 1] for c in cells if c[3] == 1]
        below = situation.TerrainIndex({"cell_m": 1.0, "cells": bench, "age_s": None})
        self.assertEqual(builder.build(0.0, pose, [], below, True)["path_hazard"],
                         {"kind": "drop-off edge", "distance_m": 25, "where": "ahead",
                          "source": "map", "firm": True})

    def test_the_truck_is_described_from_its_radar_frames(self):
        import radar_situation as situation
        vehicle = situation.Vehicle()
        platform = {"position_m": [10, 20, 4], "yaw_deg": 90}  # heading +y
        for radar_id, (forward, left, up), yaw, pitch in (
                ("radar_front_bottom", (3.5, 0, -3.2), 0, -20), ("radar_left", (-1, 2.5, -1), 90, 0),
                ("radar_right", (-1, -2.5, -1), -90, 0), ("radar_rear", (-6, 0, -1.5), 180, 0)):
            vehicle.note_mount(radar_id, {"position_m": [10 - left, 20 + forward, 4 + up],
                                          "yaw_deg": 90 + yaw, "pitch_deg": pitch}, platform)
        self.assertEqual(vehicle.mounts()["radar_left"], {"forward_m": -1.0, "left_m": 2.5, "up_m": -1.0,
                                                          "yaw_deg": 90, "pitch_deg": 0})
        self.assertEqual(vehicle.extent(), (3.5, 6.0, 2.6))
        text = situation.vehicle_text(vehicle)
        self.assertIn("about 9.5 m long and 5.2 m wide", text)
        self.assertIn("- radar_front_bottom: 3.5 m ahead of the cab, facing forward, "
                      "tilted 20 degrees down.", text)
        self.assertIn("needs 21 m to stop", text)  # 25 km/h: 10.5 m reacting + 9.8 m braking

    def test_message_log_returns_everything_after_the_given_id(self):
        assistant = self.assistant()
        first = assistant._post("hazard", "one")
        assistant._post("hazard", "two")
        reply = assistant.messages(after=first, boot=assistant.boot)
        self.assertEqual([m["text"] for m in reply["messages"]], ["two"])
        self.assertEqual((reply["latest"], reply["missed"]), (2, 0))
        # A client that last spoke to an earlier run starts from the beginning.
        self.assertEqual(len(assistant.messages(after=99, boot="old")["messages"]), 2)


if __name__ == "__main__":
    unittest.main()
