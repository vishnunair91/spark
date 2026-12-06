"""HTTP + Server-Sent-Events server that streams clustering results to a three.js viewer."""

import json
import logging
import queue
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:  # orjson serializes the dense SSE stream several times faster
    import orjson

    def _dumps(message):
        return orjson.dumps(message, option=orjson.OPT_SERIALIZE_NUMPY)
except ImportError:  # pragma: no cover
    def _dumps(message):
        return json.dumps(message).encode("utf-8")

LOG = logging.getLogger("viz_server")
WEB_DIR = Path(__file__).resolve().parent / "web"

ASSETS = {
    "/": ("clusters.html", "text/html; charset=utf-8"),
    "/clusters.html": ("clusters.html", "text/html; charset=utf-8"),
    "/clusters.js": ("clusters.js", "text/javascript; charset=utf-8"),
    "/radar_overlay.js": ("radar_overlay.js", "text/javascript; charset=utf-8"),
    "/pipeline": ("pipeline.html", "text/html; charset=utf-8"),
    "/pipeline.html": ("pipeline.html", "text/html; charset=utf-8"),
}


class _ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        LOG.debug("%s - %s", self.address_string(), format % args)

    def do_GET(self):
        if self.path == "/events":
            self._serve_events()
            return
        if self.path.startswith("/voice/"):
            self._serve_voice(None)
            return
        if self.path == "/tuning":
            registry = getattr(self.server.visualizer, "tuning_registry", None)
            if registry is None:
                self._respond_json(503, {"error": "No tuning registry attached"})
                return
            self._respond_json(200, registry.describe())
            return
        asset = ASSETS.get(self.path)
        if asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        try:
            body = (WEB_DIR / filename).read_bytes()
        except OSError:
            LOG.exception("Cannot serve viewer asset %s", filename)
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _respond_json(self, status, payload, cross_origin=False):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if cross_origin:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    # --- Voice assistant (scheduler.py --assistant) -------------------------
    # The cabin page is served by the simulator (another origin), so these
    # routes - and only these - answer cross-origin requests.
    #   GET  /voice/messages?after=<id>&boot=<id>&rev=<n>&wait=<s>
    #   POST /voice/audio?session=<id>&seq=<n>&final=<0|1>   body: 16 kHz int16 PCM
    #   POST /voice/ask                                      body: {"text": "..."}
    #   POST /voice/settings                                 body: {"hands_free": bool}
    #   POST /voice/context        body: {"fog": bool, "night": bool, "site": str, "radars": [...]}
    #   POST /voice/hello          the cab switched the assistant on: it greets
    #   GET  /voice/config         the announcement settings, as pipeline.html shows them
    #   POST /voice/config         body: {setting: value}; applied at once, written to the settings file
    def do_OPTIONS(self):
        if not self.path.startswith("/voice/"):
            self.send_error(404)
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def _serve_voice(self, body):
        assistant = getattr(self.server.visualizer, "voice_assistant", None)
        if assistant is None:
            self._respond_json(503, {"error": "Voice assistant is not running "
                                              "(start scheduler.py with --assistant)"}, True)
            return
        route, _, query = self.path.partition("?")
        params = {key: values[-1] for key, values in urllib.parse.parse_qs(query).items()}
        try:
            if body is None and route == "/voice/messages":
                revision = params.get("rev")
                self._respond_json(200, assistant.messages(
                    after=int(params.get("after", 0)), boot=params.get("boot"),
                    revision=None if revision is None else int(revision),
                    wait_s=min(25.0, max(0.0, float(params.get("wait", 0))))), True)
            elif body is None and route == "/voice/config":
                self._respond_json(200, assistant.describe_settings(), True)
            elif body is not None and route == "/voice/config":
                self._respond_json(200, assistant.update_settings(json.loads(body)), True)
            elif body is not None and route == "/voice/audio":
                status, reply = assistant.push_audio(
                    params["session"], int(params["seq"]), body,
                    final=params.get("final") == "1")
                self._respond_json(status, reply, True)
            elif body is not None and route == "/voice/ask":
                text = json.loads(body).get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Body must be {\"text\": \"...\"}")
                self._respond_json(200, {"heard": assistant.ask(text[:1500])}, True)
            elif body is not None and route in ("/voice/settings", "/voice/context"):
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError("Body must be a JSON object")
                apply = assistant.set_settings if route == "/voice/settings" else assistant.set_context
                self._respond_json(200, {"state": apply(data)}, True)
            elif body is not None and route == "/voice/hello":
                # The cab says which mode it is in along with the hello, so
                # the greeting never races the mode setting.
                data = json.loads(body) if body.strip() else {}
                if isinstance(data, dict):
                    assistant.set_settings(data)
                assistant.greet()
                self._respond_json(200, {"state": assistant.state()}, True)
            else:
                self._respond_json(404, {"error": "Unknown voice route"}, True)
        except (KeyError, ValueError, AttributeError) as error:
            self._respond_json(400, {"error": f"Bad voice request: {error}"}, True)
        except OSError:
            pass  # Browser went away during a long poll.

    def do_POST(self):
        if self.path.startswith("/voice/"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 2_000_000:
                    raise ValueError
            except ValueError:
                self._respond_json(400, {"error": "Content-Length must be 0..2000000"}, True)
                return
            self._serve_voice(self.rfile.read(length))
            return
        # Live algorithm tuning from pipeline.html: {stage: {param: value}}.
        if self.path not in ("/tuning", "/tuning-save"):
            self.send_error(404)
            return
        registry = getattr(self.server.visualizer, "tuning_registry", None)
        if registry is None:
            self._respond_json(503, {"error": "No tuning registry attached"})
            return
        if self.path == "/tuning-save":
            try:
                path = registry.save()
            except OSError as error:
                self._respond_json(500, {"error": str(error)})
                return
            self._respond_json(200, {"saved": str(path)})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Content-Length must be 1..65536")
            changes = json.loads(self.rfile.read(length))
            if not isinstance(changes, dict):
                raise ValueError("Body must be a JSON object {stage: {param: value}}")
            result = registry.update(changes)
        except (ValueError, json.JSONDecodeError) as error:
            self._respond_json(400, {"error": str(error)})
            return
        self._respond_json(200, result)

    def _serve_events(self):
        visualizer = self.server.visualizer
        client = visualizer.register()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            # The cabin page (served from the simulator on port 9001) overlays
            # this stream as a radar HUD - a different origin, so CORS applies.
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            while not visualizer.stopping.is_set():
                try:
                    payload = client.get(timeout=5.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(b"data: " + payload + b"\n\n")
                self.wfile.flush()
        except (ConnectionError, OSError):
            pass  # Browser disconnected.
        finally:
            visualizer.unregister(client)


class ClusterVisualizer:
    """Publishes raw detections and cluster results to connected browsers via SSE.

    publish_points/publish_clusters are safe to call from the clustering thread and
    never block it: raw points are coalesced and flushed at raw_rate_hz, and slow
    clients simply drop messages."""

    def __init__(self, host="0.0.0.0", port=9002, raw_rate_hz=10.0, client_queue_size=50,
                 max_raw_per_flush=2000, max_points_per_cluster=400):
        self.host = host
        self.port = port
        self.raw_interval_s = 1.0 / raw_rate_hz
        self.client_queue_size = client_queue_size
        self.max_raw_per_flush = max_raw_per_flush
        self.max_points_per_cluster = max_points_per_cluster
        self.stopping = threading.Event()
        self._lock = threading.Lock()
        self._clients = []
        self._raw_rows = {}  # radar_id -> [[t, x, y, z, v, snr], ...]
        self._pose = None
        self._server = None
        self.voice_assistant = None  # set by scheduler.py --assistant; serves /voice/*

    def start(self):
        self._server = ThreadingHTTPServer((self.host, self.port), _ViewerHandler)
        self._server.visualizer = self
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        threading.Thread(target=self._flush_raw_loop, daemon=True).start()
        LOG.info("Cluster viewer: http://%s:%s/", self.host, self._server.server_address[1])
        return self._server

    def stop(self):
        self.stopping.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def register(self):
        client = queue.Queue(maxsize=self.client_queue_size)
        with self._lock:
            self._clients.append(client)
        return client

    def unregister(self, client):
        with self._lock:
            if client in self._clients:
                self._clients.remove(client)

    def publish_points(self, simulation_time, radar_id, coordinates):
        rows = [[simulation_time, *coordinate] for coordinate in coordinates]
        with self._lock:
            self._raw_rows.setdefault(radar_id, []).extend(rows)

    def publish_pose(self, simulation_time, pose):
        with self._lock:
            self._pose = {"type": "pose", "time_s": simulation_time,
                          "position_m": list(pose["position_m"]),
                          "yaw_deg": pose["yaw_deg"]}

    def publish_clusters(self, clusters):
        # Subsample each cluster's points for display; stats/centroids stay exact.
        slimmed = []
        for cluster in clusters:
            points = cluster["points"]
            if len(points) > self.max_points_per_cluster:
                points = random.sample(points, self.max_points_per_cluster)
            slimmed.append({**cluster, "points": points})
        self._broadcast({"type": "clusters", "clusters": slimmed})

    def publish_tracks(self, tracks):
        """Confirmed tracker output: persistent object IDs with smoothed state."""
        self._broadcast({"type": "tracks", "tracks": tracks})

    def publish_terrain(self, snapshot):
        """Static-structure map: per-cell drivable/slope/wall/edge classification."""
        self._broadcast({"type": "terrain", **snapshot})

    def _flush_raw_loop(self):
        while not self.stopping.wait(self.raw_interval_s):
            with self._lock:
                buffers, self._raw_rows = self._raw_rows, {}
                pose, self._pose = self._pose, None
            if pose:
                self._broadcast(pose)
            if buffers:
                per_radar_cap = max(1, self.max_raw_per_flush // len(buffers))
                for radar_id, rows in buffers.items():
                    if len(rows) > per_radar_cap:
                        rows = random.sample(rows, per_radar_cap)
                    self._broadcast({"type": "points", "radar": radar_id, "points": rows})

    def _broadcast(self, message):
        payload = _dumps(message)
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.put_nowait(payload)
            except queue.Full:
                pass  # Slow client; drop this update rather than block the pipeline.
