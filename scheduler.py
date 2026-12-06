import argparse
import logging
import pathlib
import queue
import sys
import threading

import clustering as cl
import dataset_logger as dl
import ground_filter as gf
import Radar as radar
import radar_simulator as rs
import terrain_map as tm
import tracker as tr
import tuning
import viz_server

LOG = logging.getLogger("scheduler")

class scheduler:
    """Pumps radar frames into the processing queue and exposes pluggable hooks.

    Every optional stage attaches through a hook attribute; setting a hook to
    None unhooks that stage without affecting the rest of the pipeline."""

    def __init__(self, connect=None):
        # Output of STEP 2: each queue item is one radar frame batch:
        #   {simulation_time_s: [[x_m, y_m, z_m, radial_velocity_mps,
        #                         signal_strength_rel], ...]}
        self.frame_queue = queue.Queue(maxsize=600)
        self.dropped_frames = 0

        # Hook: vehicle pose updates.        unhook: None
        #   input: (simulation_time_s: float,
        #           platform_pose: {"position_m": [x, y, z], "yaw_deg": float, ...})
        self.on_pose = None

        # Hook: where each radar sits on the truck. unhook: None
        #   input: (radar_id: str, radar_pose: {"position_m", "yaw_deg", "pitch_deg", ...},
        #           platform_pose: {...})  - called for every frame, keep it O(1).
        self.on_mount = None

        # Hook: raw per-radar point batches. unhook: None
        #   input: (simulation_time_s: float, radar_id: str,
        #           [[x_m, y_m, z_m, radial_velocity_mps, signal_strength_rel], ...])
        #   Ghost returns arrive in a separate call with radar_id="ghosts".
        self.on_points = None

        # Hook: scenario switch detected in the stream. unhook: None
        #   input: (scenario_name: str, scenario_epoch: int)
        #   Fired when the simulator's scenario_epoch changes, so stateful
        #   stages (terrain map, ground filter, tracker) can reset instead of
        #   merging two different worlds into one map.
        self.on_scenario_change = None
        self._scenario_epoch = None

        # connect=(host, port): attach to an EXTERNAL simulator process over
        # TCP instead of launching one in-process. Two processes mean the
        # simulator physics and this pipeline each get their own GIL/core -
        # the single biggest realtime lever on this CPU-bound workload.
        self.connect = connect
        if connect is None:
            # Launch the simulator in-process and store its components.
            self.simulator, self.stream, self.control, self.worker = rs.launch_simulator()
        else:
            from types import SimpleNamespace
            self.simulator = SimpleNamespace(stop=threading.Event())
            self.stream = self.control = self.worker = None
        self.radar = radar.Radar()

    def get_receiver_thread(self):
        # Read coordinates from the radar receiver in a separate thread.
        if self.connect is not None:
            host, port = self.connect
            # External simulators drop slow consumers under load; reconnect
            # instead of taking the whole pipeline down with the stream.
            return self.radar.start_receiving(self.simulator.stop, host, port, reconnect=True)
        host = "0.0.0.0" if self.stream.server_address[0] == "0.0.0.0" else self.stream.server_address[0]
        return self.radar.start_receiving(self.simulator.stop, host, self.stream.server_address[1])

    def read_from_queue(self, timeout=0.5):
        return self.frame_queue.get(timeout=timeout)

    def _queue_frame(self, simulation_time, coordinates):
        item = {simulation_time: coordinates}
        while True:
            try:
                self.frame_queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    continue
                self.frame_queue.task_done()
                self.dropped_frames += 1
                if self.dropped_frames == 1:
                    LOG.warning("Scheduler queue full; dropping oldest frames")

    def schedule_task(self):
        """STEP 2: radar frames -> frame batches.

        input : frame dicts from radar.coordinates_queue:
                {"simulation_time_s": float, "radar_id": str,
                 "platform_pose": {...},
                 "world_rows": (N, 6) array [x, y, z, v, snr, rcs],
                 "ghost_flags": (N,) bool array}
                (legacy "world_detections" dict lists are still accepted)
        output: frame_queue items {simulation_time_s: [[x, y, z, v, snr, rcs], ...]}
                plus optional on_pose / on_points hook calls."""
        while not self.simulator.stop.is_set():
            try:
                # Read each frame from the radar's coordinate queue.
                frame = self.radar.coordinates_queue.get(timeout=0.5)
                try:
                    # Hook: scenario change -> (scenario_name, scenario_epoch).
                    epoch = frame.get("scenario_epoch")
                    if epoch is not None and epoch != self._scenario_epoch:
                        if self._scenario_epoch is not None and self.on_scenario_change is not None:
                            self.on_scenario_change(frame.get("scenario"), epoch)
                        self._scenario_epoch = epoch
                    # Hook: vehicle pose -> (simulation_time_s, platform_pose).
                    if self.on_pose is not None:
                        self.on_pose(frame["simulation_time_s"], frame["platform_pose"])
                    # Hook: radar mount -> (radar_id, radar_pose, platform_pose).
                    if self.on_mount is not None and frame.get("radar_pose") is not None:
                        self.on_mount(frame.get("radar_id"), frame["radar_pose"],
                                      frame["platform_pose"])
                    # Queue the whole frame as one batch so no detections are lost
                    # to per-coordinate queue churn. Clustering sees ghosts unlabeled
                    # (as a real radar pipeline would); only the viewer gets them
                    # split out as a separate "ghosts" layer.
                    rows_array = frame.get("world_rows")
                    if rows_array is not None:
                        # Fast path: one C-level tolist instead of per-point dicts.
                        coordinates = rows_array.tolist()
                        flags = frame.get("ghost_flags")
                        if flags is not None and flags.any():
                            ghost_coordinates = [coordinates[i] for i in range(len(coordinates))
                                                 if flags[i]]
                            direct = [coordinates[i] for i in range(len(coordinates))
                                      if not flags[i]]
                        else:
                            ghost_coordinates = []
                            direct = coordinates
                    else:
                        coordinates = []
                        ghost_coordinates = []
                        for c in frame["world_detections"]:
                            row = [c["x_m"], c["y_m"], c["z_m"], c["radial_velocity_mps"],
                                   c.get("signal_strength_rel", 0.0), c.get("rcs_rel", 0.0)]
                            coordinates.append(row)
                            if c.get("ghost"):
                                ghost_coordinates.append(row)
                        direct = [row for c, row in zip(frame["world_detections"], coordinates)
                                  if not c.get("ghost")]
                    if coordinates:
                        # Hook: raw points -> (simulation_time_s, radar_id, [[x,y,z,v],...]).
                        if self.on_points is not None:
                            self.on_points(frame["simulation_time_s"], frame["radar_id"], direct)
                            if ghost_coordinates:
                                self.on_points(frame["simulation_time_s"], "ghosts", ghost_coordinates)
                        # Output: one {simulation_time_s: [[x,y,z,v], ...]} queue item.
                        self._queue_frame(frame["simulation_time_s"], coordinates)
                finally:
                    self.radar.coordinates_queue.task_done()
            except queue.Empty:
                continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Radar processing pipeline")
    parser.add_argument("--no-ground-filter", action="store_true",
                        help="Unhook the ground filter (STEP 3) for A/B comparisons")
    parser.add_argument("--no-terrain-residual", action="store_true",
                        help="Unhook the terrain-residual subtraction (STEP 3c): "
                             "clustering then sees the full ground-filtered stream")
    parser.add_argument("--log-dataset", nargs="?", const="", default=None, metavar="PATH",
                        help="Hook the dataset logger (STEP 6b): write truth-labeled "
                             "JSONL samples for classifier training (default path "
                             "datasets/run_<timestamp>.jsonl)")
    parser.add_argument("--classifier", nargs="?", const="hybrid",
                        default=None, metavar="MODEL",
                        help="Hook the object classifier (STEP 5b): label clusters and "
                             "tracks. 'hybrid' (default) soft-votes the PointNet++ and "
                             "HistGradientBoosting models; a .joblib path loads the "
                             "trees only (train_classifier.py); a .pt path loads "
                             "PointNet++ only (train_pointnet.py)")
    parser.add_argument("--connect", nargs="?", const="127.0.0.1:9000", default=None,
                        metavar="HOST:PORT",
                        help="Attach to an externally running radar_simulator.py instead "
                             "of launching one in-process. Running sim and pipeline as "
                             "two processes gives each its own CPU core (recommended "
                             "when the simulation cannot hold its frame rate)")
    parser.add_argument("--tuning", nargs="?", const=tuning.DEFAULT_PATH, default=None,
                        metavar="JSON",
                        help="Load algorithm tuning overrides (JSON written/edited by "
                             f"'python tuning.py'). {tuning.DEFAULT_PATH} is picked up "
                             "automatically when it exists. Live tuning UI: "
                             "http://localhost:9002/pipeline")
    parser.add_argument("--assistant", nargs="?", const="", default=None, metavar="MODEL",
                        help="Hook JARVIS, the cabin voice assistant (STEP 6c): it announces "
                             "critical events and answers the operator, served on the viewer "
                             "port under /voice/. Its settings (model, wake word, ...) come "
                             "from --assistant-config; MODEL, if given, overrides the Ollama "
                             "model named there. Operator speech is transcribed with Whisper")
    parser.add_argument("--assistant-config", metavar="JSON",
                        default=str(pathlib.Path(__file__).resolve().parent / "jarvis_config.json"),
                        help="JARVIS settings file (default jarvis_config.json beside this "
                             "script; re-read while running)")
    parser.add_argument("--whisper-model", default=None, metavar="NAME",
                        help="Override the Whisper model of the settings file (tiny.en, base.en, "
                             "small.en, turbo ...; fetched once into models/whisper if missing)")
    parser.add_argument("--whisper-device", default=None, choices=("auto", "cpu", "cuda"),
                        help="Override where Whisper runs (auto: GPU when the installed "
                             "torch supports it, otherwise CPU)")
    # The simulator launched by scheduler() parses sys.argv itself (--scenario,
    # --stream-port, ...), so strip our own flags and hand the rest through.
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    logging.basicConfig(level=logging.INFO)

    # --- Algorithm tuning: one registry drives stage construction, the live
    # /tuning endpoint on the viewer, and the pipeline.html flow chart.
    tuning_path = args.tuning
    if tuning_path is None and pathlib.Path(tuning.DEFAULT_PATH).exists():
        tuning_path = tuning.DEFAULT_PATH
        LOG.info("Using tuning overrides from %s (rename the file to disable)", tuning_path)
    tuning_registry = tuning.Registry(tuning.load(tuning_path))

    if args.connect is not None:
        host, _, port = args.connect.partition(":")
        scheduler_instance = scheduler(connect=(host or "127.0.0.1", int(port or 9000)))
        LOG.info("Attached to external simulator at %s:%s (two-process mode)",
                 host or "127.0.0.1", port or 9000)
    else:
        scheduler_instance = scheduler()
    receiver = None
    schedule_task_thread = None
    polling_thread = None

    # ======================================================================
    # PIPELINE ASSEMBLY - every stage attaches through a hook. To unhook a
    # stage, set its hook to None (or skip the assignment); the surrounding
    # pipeline keeps running unchanged.
    #
    #   STEP 1 radar receiver  -> radar.coordinates_queue (frame dicts)
    #   STEP 2 scheduler       -> frame_queue             (+ pose/points hooks)
    #   STEP 3 ground filter   -> cleaned rows            (point_filter hook)
    #          3b terrain map  -> drivable/wall/edge cells (same hook, observes)
    #          3c residual     -> map-unexplained rows     (same hook, subtracts)
    #   STEP 4 clustering      -> cluster dicts           (on_clusters hook)
    #   STEP 5 tracker         -> track dicts             (inside clusters_hook)
    #          5b classifier   -> class labels            (--classifier)
    #   STEP 6 consumers       -> 3D viewer / logs
    #          6b dataset logger -> truth-labeled JSONL   (--log-dataset)
    #          6c voice assistant -> spoken warnings/answers (--assistant)
    # ======================================================================

    # --- STEP 5 consumer: three.js viewer on port 9002 --------------------
    # Unhook: skip start() and leave the hooks below as None.
    visualizer = viz_server.ClusterVisualizer()
    visualizer.tuning_registry = tuning_registry  # serves GET/POST /tuning + /pipeline
    visualizer.start()

    # --- STEP 6c: voice assistant (optional) --------------------------------
    # Observes pose/terrain/tracks (the hooks below hand it references only,
    # all its work runs on its own threads) and serves /voice/* through the
    # viewer. It never feeds anything back into the pipeline.
    # Unhook: omit --assistant.
    assistant = None
    if args.assistant is not None:
        import radar_situation
        import voice_assistant as va
        overrides = {key: value for key, value in (
            ("model", args.assistant), ("whisper_model", args.whisper_model),
            ("whisper_device", args.whisper_device)) if value}
        assistant = va.VoiceAssistant(
            config=overrides, config_path=args.assistant_config,
            # The truck's own constants; its size and radar mounts are read
            # from the radar frames (on_mount hook below).
            vehicle=radar_situation.Vehicle(
                max_speed_mps=rs.TRUCK_SPEED_MPS, accel_mps2=rs.TRUCK_ACCEL_MPS2,
                brake_mps2=rs.TRUCK_BRAKE_MPS2, min_turn_radius_m=rs.TRUCK_MIN_TURN_RADIUS_M,
                top_speed_turn_radius_m=rs.turn_radius(rs.TRUCK_SPEED_MPS),
                turns_on_the_spot=rs.TRUCK_PIVOT_DEG_S > 0),
            whisper_root=str(pathlib.Path(__file__).resolve().parent / "models" / "whisper"))
        scheduler_instance.on_mount = assistant.update_mount    # unhook: None
        visualizer.voice_assistant = assistant.start()

    # --- STEP 6b: dataset logger (development-time tap, off by default) ----
    # Observes clusters/tracks/terrain plus the debug ghost stream, polls the
    # simulator's truth API and writes labeled JSONL samples. It never feeds
    # anything back into the pipeline. Unhook: omit --log-dataset.
    data_logger = None
    if args.log_dataset is not None:
        import pathlib
        import time as time_module
        log_path = args.log_dataset or str(
            pathlib.Path("datasets") / f"run_{time_module.strftime('%Y%m%d_%H%M%S')}.jsonl")
        pathlib.Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        data_logger = dl.DatasetLogger(log_path).start()

    # --- STEP 2 hooks: pose + raw per-radar points -------------------------
    # on_pose   input : (simulation_time_s, platform_pose dict)
    # on_points input : (simulation_time_s, radar_id, [[x, y, z, v], ...])
    latest_pose = {"position_m": None, "velocity_mps": None}

    def pose_hook(simulation_time, pose):
        latest_pose["position_m"] = pose["position_m"]  # tracker's Doppler check
        # Platform velocity feeds the residual's ego-motion-compensated Doppler.
        latest_pose["velocity_mps"] = pose.get("velocity_mps")
        visualizer.publish_pose(simulation_time, pose)
        if assistant is not None:
            assistant.update_pose(simulation_time, pose)

    scheduler_instance.on_pose = pose_hook                      # unhook: None

    def points_hook(simulation_time, radar_id, rows):           # unhook: None
        visualizer.publish_points(simulation_time, radar_id, rows)
        # Ghost debug stream feeds the dataset logger's ghost labeling only;
        # the perception stages still see ghosts unlabeled, as real radar would.
        if data_logger is not None and radar_id == "ghosts":
            data_logger.observe_ghosts(simulation_time, rows)

    scheduler_instance.on_points = points_hook

    # --- STEP 2 hook: scenario switch -> reset stateful stages --------------
    # The learned world (ground model, terrain map, tracks, current window)
    # belongs to one scenario; without this reset a scenario switch would
    # merge two different worlds into one map.
    scenario_reset = threading.Event()

    def scenario_change_hook(name, epoch):                      # unhook: None
        LOG.warning("Scenario switched to %r (epoch %s): resetting learned state", name, epoch)
        scenario_reset.set()

    scheduler_instance.on_scenario_change = scenario_change_hook

    # --- STEP 3 hook: ground filter ----------------------------------------
    # input : rows [[t, x, y, z, v, snr, rcs], ...]  (parsed, unfiltered)
    # output: rows [[t, x, y, z, v, snr, rcs], ...]  (below-ground/overhead removed)
    # The raw viewer layers stay unfiltered by design; only clustering input
    # is cleaned.
    ground = tuning_registry.register(
        "ground_filter", gf.GroundFilter(**tuning_registry.constructor_kwargs("ground_filter")))
    terrain = tuning_registry.register(
        "terrain_map", tm.TerrainMap(**tuning_registry.constructor_kwargs("terrain_map")))
    if args.no_ground_filter:
        LOG.warning("Ground filter unhooked (--no-ground-filter)")
    if args.no_terrain_residual:
        LOG.warning("Terrain-residual subtraction unhooked (--no-terrain-residual)")

    def point_filter_hook(rows):                                # unhook: None
        # Consume a pending scenario switch here, in the clustering thread,
        # so stage state is never reset mid-use by another thread.
        if scenario_reset.is_set():
            scenario_reset.clear()
            ground.reset()
            terrain.reset()
            object_tracker.reset()
            clustering_instance.reset()
            visualizer.publish_terrain({"cell_m": terrain.cell_m, "cells": []})
            visualizer.publish_tracks([])
            if assistant is not None:
                assistant.reset()
        if not args.no_ground_filter:
            rows = ground.apply(rows)
        # STEP 3b: static-structure map observes the cleaned stream and
        # periodically publishes drivable/slope/wall/edge cells to the viewer.
        # input : rows [[t, x, y, z, v], ...]; output: rows unchanged.
        snapshot = terrain.observe(rows)
        if snapshot is not None:
            visualizer.publish_terrain(snapshot)
            if assistant is not None:
                assistant.update_terrain(snapshot)
            if data_logger is not None:
                data_logger.log_terrain(snapshot)
        # STEP 3c: terrain-residual subtraction. Points explained by the learned
        # static map are removed so clustering only sees unexplained returns
        # (objects, new obstacles, unmapped areas). Must run AFTER observe() so
        # the map keeps learning from the full stream. Fail-open during warm-up.
        # The pose enables the Doppler guard: moving returns are always kept,
        # even inside WALL cells (person walking beside a berm).
        # input : rows [[t, x, y, z, v], ...]; output: surviving rows.
        if not args.no_terrain_residual:
            rows = terrain.residual(rows, latest_pose["position_m"],
                                    latest_pose["velocity_mps"])
        return rows

    # --- STEP 5 + 6 hook: tracker and consumers ------------------------------
    # clusters input: list of cluster dicts:
    #   {"label": int, "is_noise": bool, "count": int,
    #    "time_start_s": float, "time_end_s": float,
    #    "centroid_m": [x, y, z], "mean_radial_velocity_mps": float,
    #    "mean_snr": float, "mean_probability": float,
    #    "points": [[t, x, y, z, v, snr], ...]}
    # tracker output: list of track dicts:
    #   {"track_id": int, "position_m": [x, y, z], "velocity_mps": [vx, vy],
    #    "speed_mps": float, "hits", "misses", "age_windows", "confirmed": True,
    #    "coasting": bool, "ghost_suspect": bool, "count": int, "time_s": float}
    object_tracker = tuning_registry.register(
        "tracker", tr.Tracker(**tuning_registry.constructor_kwargs("tracker")))

    # --- STEP 5b: object classifier (optional, needs a trained model) -------
    # Labels every non-noise cluster (class/class_confidence/class_probs) and
    # fuses the per-window predictions into stable per-track labels.
    # Backends: 'hybrid' soft-votes PointNet++ and the HistGradientBoosting
    # trees (complementary evidence: raw point geometry vs aggregate features
    # with range context); a .pt path runs PointNet++ alone; anything else
    # loads a GBDT bundle. PointNet/torch failures always fall back to the
    # GBDT so a missing install cannot take the demo down.
    # Unhook: omit --classifier.
    classifier = None
    label_aggregator = None
    if args.classifier is not None:
        import object_classifier as oc
        if args.classifier in ("hybrid",) or args.classifier.endswith(".pt"):
            try:
                if args.classifier == "hybrid":
                    classifier = oc.HybridObjectClassifier()
                else:
                    import pointnet_classifier as pnc
                    classifier = pnc.PointNetObjectClassifier(args.classifier)
            except Exception as error:  # any load failure must not kill the demo
                LOG.warning("%s backend unavailable (%s); falling back to "
                            "models/cluster_classifier.joblib", args.classifier, error)
                classifier = oc.ObjectClassifier("models/cluster_classifier.joblib")
        else:
            classifier = oc.ObjectClassifier(args.classifier)
        label_aggregator = tuning_registry.register(
            "classifier",
            oc.TrackLabelAggregator(**tuning_registry.constructor_kwargs("classifier")))

    def handle_clusters(clusters):
        cl.clustering._log_clusters(clusters)
        # Approach-frontier tag: a burst of clusters appears wherever the
        # terrain map is still learning newly-visible ground (residual fails
        # open there by design). map_age_s lets the viewer dim clusters that
        # sit on terrain younger than a few seconds; moving clusters are
        # never dimmed.
        for cluster in clusters:
            if not cluster["is_noise"]:
                cluster["map_age_s"] = terrain.map_age_s(
                    cluster["centroid_m"][0], cluster["centroid_m"][1],
                    cluster["time_end_s"])
        # STEP 5b: per-window class labels (unhook: run without --classifier).
        if classifier is not None:
            if hasattr(classifier, "pointnet_weight") and label_aggregator is not None:
                # Mirror the live-tuned ensemble weight onto the hybrid.
                classifier.pointnet_weight = label_aggregator.pointnet_weight
            clusters = classifier.classify(clusters, latest_pose["position_m"])
        visualizer.publish_clusters(clusters)
        # STEP 5: persistent object tracks (unhook: delete these two lines).
        tracks = object_tracker.update(clusters, vehicle_position=latest_pose["position_m"])
        if label_aggregator is not None:
            label_aggregator.update(tracks, clusters)
        visualizer.publish_tracks(tracks)
        if assistant is not None:
            assistant.update_tracks(tracks)
        # STEP 6b: record truth-labeled samples (no effect on the pipeline).
        if data_logger is not None:
            data_logger.log_clusters(clusters)
            data_logger.log_tracks(tracks)

    clusters_hook = handle_clusters                             # unhook: None (log-only)

    # --- STEP 4: clustering --------------------------------------------------
    # input : frame_queue items {simulation_time_s: [[x, y, z, v], ...]},
    #         rows passed through point_filter_hook first
    # output: cluster dicts per window, delivered to clusters_hook.
    # Parameter rationale lives in tuning.SCHEMA["clustering"] (1 s windows,
    # max_points subsample guard, max_cluster_size against terrain mega blobs).
    clustering_instance = tuning_registry.register(
        "clustering", cl.clustering(**tuning_registry.constructor_kwargs("clustering")))

    def cluster_coordinates():
        clustering_instance.run(scheduler_instance.frame_queue, scheduler_instance.simulator.stop,
                                on_clusters=clusters_hook, point_filter=point_filter_hook)

    try:
        # --- STEP 1: radar receiver ------------------------------------------
        # output: frame dicts with world_detections into radar.coordinates_queue.
        # Must start before the stages that consume its coordinates.
        receiver = scheduler_instance.get_receiver_thread()

        # --- STEP 2 thread: scheduler ----------------------------------------
        schedule_task_thread = threading.Thread(target=scheduler_instance.schedule_task, daemon=True)
        schedule_task_thread.start()

        # --- STEP 3+4 thread: ground filter + clustering ---------------------
        polling_thread = threading.Thread(target=cluster_coordinates, daemon=True)
        polling_thread.start()

        while not scheduler_instance.simulator.stop.wait(0.5):
            if not schedule_task_thread.is_alive() or not polling_thread.is_alive():
                raise RuntimeError("Scheduler or coordinate consumer stopped unexpectedly")
        raise SystemExit("Simulator or coordinate receiver stopped; check the logs.")
    except KeyboardInterrupt:
        LOG.info("Stopping simulator")
    finally:
        scheduler_instance.simulator.stop.set()
        if assistant is not None:
            assistant.stop()
        visualizer.stop()
        if data_logger is not None:
            data_logger.stop()
        if scheduler_instance.worker is not None:
            scheduler_instance.worker.join()
        for server in (scheduler_instance.stream, scheduler_instance.control):
            if server is not None:
                server.shutdown()
                server.server_close()
        if receiver is not None:
            receiver.join()
        if schedule_task_thread is not None:
            schedule_task_thread.join()
        if polling_thread is not None:
            polling_thread.join()