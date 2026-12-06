"""Central tuning for every pipeline algorithm.

One schema drives three things, so they can never drift apart:
  1. stage construction  - scheduler builds every stage from these values
                           (file overrides via pipeline_tuning.json / --tuning)
  2. live tuning         - GET/POST /tuning on the viewer (port 9002) reads and
                           applies parameters to the running stages
  3. documentation       - web/pipeline.html renders the flow chart, parameter
                           help and ranges straight from GET /tuning

Parameter metadata:
  default   value used when no override is given (matches historic behavior)
  min/max   accepted range (validated on load and on live updates)
  help      one-line effect description, shown in the flow chart
  live      True: safe to change on a running pipeline (read per call/window).
            False: used to build internal state (e.g. grid keys); needs restart.
  attr      instance attribute name when it differs from the parameter name
  transform optional callable(instance, value) -> attribute value, for
            parameters stored in a derived form (e.g. degrees -> tangent)
"""

import json
import logging
import math
import threading

LOG = logging.getLogger("tuning")

DEFAULT_PATH = "pipeline_tuning.json"


def _num(default, lo, hi, help_text, live=True, step=None, attr=None, transform=None,
         integer=False):
    spec = {"default": default, "min": lo, "max": hi, "help": help_text,
            "live": live, "integer": integer}
    if step is not None:
        spec["step"] = step
    if attr is not None:
        spec["attr"] = attr
    if transform is not None:
        spec["transform"] = transform
    return spec


def _flag(default, help_text, live=True):
    return {"default": default, "help": help_text, "live": live, "boolean": True}


SCHEMA = {
    "ground_filter": {
        "step": "STEP 3",
        "title": "Ground filter",
        "algorithm": "Self-calibrating per-cell ground-height model (robust percentile)",
        "helps": "Learns local ground height from the stream itself and removes "
                 "physically impossible returns: multipath ghosts below ground and "
                 "overhead clutter. Fails open where it lacks evidence.",
        "params": {
            "cell_m": _num(4.0, 1.0, 16.0, "Grid cell size of the learned ground model. "
                           "Smaller follows terrain detail, needs more samples per cell.",
                           live=False),
            "window_s": _num(10.0, 1.0, 60.0, "How long past observations count toward a "
                             "cell's ground estimate. Longer = steadier, slower to adapt."),
            "percentile": _num(5.0, 0.0, 50.0, "Height percentile taken as 'ground'. Lower "
                               "hugs the true floor but is noisier."),
            "margin_m": _num(1.0, 0.0, 5.0, "Allowed depth below the learned ground before a "
                             "point is discarded as a below-ground ghost."),
            "max_height_m": _num(12.0, 2.0, 50.0, "Points higher than this above local ground "
                                 "are discarded as overhead clutter."),
            "min_samples": _num(15, 1, 200, "Evidence needed before a cell starts filtering. "
                                "Below this the cell passes everything (fail-open).",
                                integer=True),
            "max_slope_deg": _num(40.0, 5.0, 80.0, "Steepest believable ground slope between "
                                  "neighboring cells; limits how fast the model may drop.",
                                  attr="slope_drop_m",
                                  transform=lambda stage, v:
                                      math.tan(math.radians(v)) * stage.cell_m),
            "per_cell_cap": _num(256, 16, 4096, "Max stored observations per cell "
                                 "(memory/CPU guard). Applies to newly touched cells.",
                                 integer=True),
            "refresh_interval_s": _num(0.5, 0.05, 10.0, "How often a cell's percentile "
                                       "estimate is recomputed (performance throttle)."),
            "learn_interval_s": _num(0.1, 0.0, 5.0, "Minimum time between learning batches "
                                     "per cell (performance throttle)."),
            "learn_cap_per_batch": _num(64, 1, 1024, "Max samples a cell learns from one "
                                        "batch (performance throttle).", integer=True,
                                        attr="learn_cap"),
        },
    },
    "terrain_map": {
        "step": "STEP 3b + 3c",
        "title": "Terrain map + residual",
        "algorithm": "Static-structure grid map (drivable/slope/wall/edge/obstacle) "
                     "+ map-residual subtraction with ego-compensated Doppler guard",
        "helps": "Classifies the learned static world for the operator map, then "
                 "subtracts map-explained returns so clustering only sees unexplained "
                 "points (objects, new obstacles). Moving returns always survive via "
                 "the Doppler guard.",
        "params": {
            "cell_m": _num(4.0, 1.0, 16.0, "Map cell size. Smaller resolves narrow berms "
                           "but needs more evidence per cell.", live=False),
            "min_samples": _num(20, 1, 500, "Observations a cell needs before it is "
                                "classified at all.", integer=True),
            "publish_interval_s": _num(1.0, 0.2, 30.0, "How often the map snapshot is "
                                       "published to the viewer and the cabin HUD. "
                                       "At 25 km/h the truck covers 7 m per second, so "
                                       "a long interval shows hazards that much later. "
                                       "Each snapshot reclassifies the whole map: on the "
                                       "~4000-cell openpit map 0.7 s kept up with the "
                                       "stream and 0.5 s fell seconds behind."),
            "slope_deg": _num(15.0, 2.0, 45.0, "Grade above which a cell is SLOPE instead "
                              "of DRIVABLE.", attr="tan_slope",
                              transform=lambda stage, v: math.tan(math.radians(v))),
            "wall_slope_deg": _num(40.0, 10.0, 85.0, "Grade above which a cell is WALL "
                                   "(no-go).", attr="tan_wall",
                                   transform=lambda stage, v: math.tan(math.radians(v))),
            "wall_height_m": _num(2.0, 0.3, 10.0, "Vertical span a cell must contain to "
                                  "qualify as WALL.", attr="wall_height"),
            "edge_drop_m": _num(3.0, 0.5, 20.0, "Drop to a neighboring cell that marks a "
                                "drivable cell as EDGE (drop-off hazard).", attr="edge_drop"),
            "flat_span_m": _num(1.0, 0.1, 5.0, "Max vertical span for the flat-lip rule: "
                                "EDGE requires locally flat ground (kills speckle).",
                                attr="flat_span"),
            "obstacle_max_cells": _num(20, 1, 64, "Largest patch of tall cells that can be "
                                       "one OBSTACLE (a parked machine, a building, a "
                                       "row of containers). Anything larger is terrain.",
                                       integer=True),
            "obstacle_rise_m": _num(1.5, 0.3, 10.0, "How far an OBSTACLE must rise above "
                                    "what is seen around it. Cells whose tops lie within "
                                    "this of the highest one form one patch.",
                                    attr="obstacle_rise"),
            "obstacle_min_samples": _num(150, 1, 4096, "Stored heights the cells of a "
                                         "patch need (their median) before it may become "
                                         "an OBSTACLE. Thinly sampled distant ground "
                                         "produces 1-2 cell wall fragments; real machines "
                                         "collect hundreds of returns per cell within a "
                                         "second. Below this the cells stay a WALL "
                                         "hazard.", integer=True),
            "residual_margin_m": _num(0.5, 0.05, 3.0, "Height above the learned static "
                                      "surface a point must exceed to survive residual "
                                      "subtraction. Lower keeps more (small objects, more "
                                      "clutter).", attr="residual_margin"),
            "residual_doppler_mps": _num(0.6, 0.0, 5.0, "Ego-compensated radial speed above "
                                         "which a point always survives the residual "
                                         "(walking person beside a wall).",
                                         attr="residual_doppler"),
            "pit_min_depth_m": _num(1.0, 0.2, 5.0, "PIT flag: a cell whose floor lies at "
                                    "least this far below the median of its observed "
                                    "surroundings is a pothole (negative obstacle too "
                                    "shallow for the EDGE rule). The calculated depth is "
                                    "shown on the map.", attr="pit_min_depth"),
            "pit_min_neighbors": _num(3, 1, 8, "Observed non-wall neighbor cells required "
                                      "as ground reference before the pit depth test "
                                      "applies.", integer=True),
            "obstacle_snr_ratio": _num(1.8, 1.1, 10.0, "A cell inside a WALL chain whose "
                                       "mean RCS (or reflected strength, when the radar "
                                       "reports no RCS) exceeds the reference median "
                                       "by this factor is a metal machine, not rock - "
                                       "splits machines parked against walls."),
            "per_cell_cap": _num(600, 32, 4096, "Max stored heights per map cell.",
                                 integer=True),
            "learn_interval_s": _num(0.1, 0.0, 5.0, "Minimum time between learning batches "
                                     "per cell (performance throttle)."),
            "learn_cap_per_batch": _num(64, 1, 1024, "Max samples a cell learns from one "
                                        "batch (performance throttle).", integer=True,
                                        attr="learn_cap"),
        },
    },
    "clustering": {
        "step": "STEP 4",
        "title": "Clustering",
        "algorithm": "HDBSCAN over sliding time windows (x, y, z, radial velocity)",
        "helps": "Groups the surviving points into object candidates per window "
                 "without a fixed cluster count; velocity as a 4th feature splits "
                 "moving objects from adjacent static returns.",
        "params": {
            "window_s": _num(1.0, 0.2, 10.0, "Window length. Shorter refreshes faster; "
                             "longer accumulates more points per object."),
            "min_cluster_size": _num(5, 2, 100, "Smallest point group that forms a cluster. "
                                     "Raise to suppress clutter, lower to catch small or "
                                     "distant objects.", integer=True),
            "min_samples": {"default": 0, "min": 0, "max": 100, "integer": True, "live": True,
                            "zero_means_none": True,
                            "help": "k for the core-distance density estimate. 0 = auto "
                                    "(HDBSCAN uses min_cluster_size). Higher demands denser "
                                    "neighborhoods, pushing more points into noise."},
            "max_cluster_size": _num(2000, 0, 50000, "Cap on one cluster's points "
                                     "(0 = unlimited); stops uniform terrain from merging "
                                     "into a single mega cluster.", integer=True),
            "max_points": _num(4000, 500, 50000, "Per-window subsample budget before "
                               "HDBSCAN (CPU guard; engages during map warm-up).",
                               integer=True),
            "cluster_selection_epsilon": _num(0.0, 0.0, 5.0, "Merge clusters closer than "
                                              "this (in scaled feature space). 0 keeps "
                                              "HDBSCAN's natural granularity."),
            "use_velocity": _flag(True, "Include radial velocity as a clustering feature "
                                  "(separates movers from static background)."),
            "allow_single_cluster": _flag(True, "Permit the degenerate one-cluster "
                                          "solution when the window really is one blob."),
        },
    },
    "tracker": {
        "step": "STEP 5",
        "title": "Object tracker",
        "algorithm": "Global nearest neighbor association + per-track Kalman filter "
                     "(constant velocity), M-of-N confirmation, ghost gating",
        "helps": "Turns per-window clusters into persistent object tracks with "
                 "smoothed position/velocity, confirmed only after repeated hits; "
                 "sparse/huge terrain fragments never become tracks.",
        "params": {
            "meas_std_m": _num(0.5, 0.05, 5.0, "Assumed centroid measurement noise. Higher "
                               "= smoother but laggier tracks.", attr="meas_std"),
            "accel_std_mps2": _num(1.0, 0.05, 10.0, "Process noise (manoeuvre allowance). "
                                   "Higher follows turns faster but jitters more.",
                                   attr="accel_std"),
            "merge_radius_m": _num(1.5, 0.2, 10.0, "Association gate: a cluster within this "
                                   "distance of a predicted track position updates it.",
                                   attr="merge_radius"),
            "confirm_hits": _num(3, 1, 10, "Hits required inside the confirmation window "
                                 "before a track is CONFIRMED.", integer=True),
            "confirm_window": _num(4, 1, 20, "Window (in updates) for the M-of-N "
                                   "confirmation rule.", integer=True),
            "max_misses": _num(3, 1, 20, "Consecutive missed windows before a track is "
                               "dropped (coasting allowance).", integer=True),
            "doppler_tolerance_mps": _num(1.5, 0.1, 10.0, "Allowed mismatch between track "
                                          "velocity and cluster radial velocity (ghost "
                                          "evidence beyond it).", attr="doppler_tolerance"),
            "min_cluster_points": _num(5, 1, 100, "Clusters smaller than this never become "
                                       "track measurements.", integer=True),
            "max_extent_m": _num(15.0, 1.0, 100.0, "Clusters larger than this are terrain, "
                                 "not objects.", attr="max_extent"),
            "min_density_per_m2": _num(0.5, 0.0, 50.0, "Clusters sparser than this are "
                                       "terrain, not objects.", attr="min_density"),
        },
    },
    "classifier": {
        "step": "STEP 5b",
        "title": "Object classifier fusion",
        "algorithm": "HistGradientBoosting per-window class probabilities "
                     "(trained offline by train_classifier.py) + exponential "
                     "per-track label fusion",
        "helps": "Labels clusters (human/machine/rock/structure) and fuses the noisy "
                 "per-window predictions into stable per-track labels. The model "
                 "itself is tuned offline; these knobs control the fusion.",
        "params": {
            "match_radius_m": _num(4.0, 0.5, 20.0, "Max distance between a track and a "
                                   "classified cluster for its probabilities to count.",
                                   attr="match_radius"),
            "decay": _num(0.9, 0.5, 1.0, "Per-window decay of old evidence. Lower lets a "
                          "label change faster; higher is more stable."),
            "gait_weight": _num(0.75, 0.0, 2.0, "How strongly a micro-Doppler gait "
                                "confirmation reinforces the human label per window "
                                "(1.0 = like a 100%-confident human prediction). "
                                "0 disables gait fusion."),
            "pointnet_weight": _num(0.5, 0.0, 1.0, "Hybrid backend blend: share of the "
                                    "PointNet++ point-cloud model in the per-window "
                                    "soft vote (the rest is the boosted-trees model). "
                                    "Only used with --classifier hybrid."),
            "min_significant_confidence": _num(0.5, 0.0, 1.0, "Alarm policy: fused-label "
                                               "confidence a static track needs before it "
                                               "is marked significant (shown full-size). "
                                               "Moving and gait-confirmed tracks always "
                                               "pass."),
            "significant_windows": _num(3, 1, 20, "Consecutive confident windows required "
                                        "before a static track becomes significant.",
                                        integer=True),
            "moving_speed_mps": _num(0.7, 0.0, 5.0, "Tracks moving faster than this are "
                                     "always significant, whatever their label. Keep "
                                     "above the Kalman velocity jitter of static "
                                     "fragments (~0.4) and below walking speed (~1.3).",
                                     attr="moving_speed"),
        },
    },
}


def defaults():
    """Fresh {stage: {param: default}} dict."""
    return {stage: {name: spec["default"] for name, spec in entry["params"].items()}
            for stage, entry in SCHEMA.items()}


def _check(stage, name, value):
    spec = SCHEMA[stage]["params"][name]
    if spec.get("boolean"):
        if not isinstance(value, bool):
            raise ValueError(f"{stage}.{name} must be true/false")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{stage}.{name} must be a number")
    if not spec["min"] <= value <= spec["max"]:
        raise ValueError(f"{stage}.{name}={value} outside [{spec['min']}, {spec['max']}]")
    return int(value) if spec.get("integer") else float(value)


def load(path=None):
    """Defaults merged with JSON overrides from `path` (validated)."""
    values = defaults()
    if path is None:
        return values
    with open(path, encoding="utf-8") as handle:
        overrides = json.load(handle)
    if not isinstance(overrides, dict):
        raise ValueError("Tuning file must be a JSON object {stage: {param: value}}")
    for stage, params in overrides.items():
        if stage not in SCHEMA:
            raise ValueError(f"Unknown tuning stage {stage!r} "
                             f"(known: {', '.join(SCHEMA)})")
        if not isinstance(params, dict):
            raise ValueError(f"{stage} must map parameter names to values")
        for name, value in params.items():
            if name not in SCHEMA[stage]["params"]:
                raise ValueError(f"Unknown parameter {stage}.{name}")
            values[stage][name] = _check(stage, name, value)
    LOG.info("Loaded tuning overrides from %s", path)
    return values


def write_defaults(path=DEFAULT_PATH):
    """Write a template override file with every default value."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(defaults(), handle, indent=2)
    return path


class Registry:
    """Holds active values + running stage instances for live tuning."""

    def __init__(self, values=None):
        self.values = values or defaults()
        self._stages = {}
        self._lock = threading.Lock()

    def register(self, stage, instance):
        if instance is not None:
            self._stages[stage] = instance
        return instance

    def constructor_kwargs(self, stage):
        kwargs = {}
        for name, value in self.values[stage].items():
            spec = SCHEMA[stage]["params"][name]
            if spec.get("zero_means_none") and not value:
                value = None
            kwargs[name] = value
        return kwargs

    def describe(self):
        """JSON payload for GET /tuning: schema + current values + liveness."""
        stages = {}
        for stage, entry in SCHEMA.items():
            params = {}
            for name, spec in entry["params"].items():
                params[name] = {
                    "value": self.values[stage][name],
                    "default": spec["default"],
                    "help": spec["help"],
                    "live": spec["live"] and stage in self._stages,
                    "boolean": spec.get("boolean", False),
                    "integer": spec.get("integer", False),
                    "min": spec.get("min"),
                    "max": spec.get("max"),
                }
            stages[stage] = {"step": entry["step"], "title": entry["title"],
                             "algorithm": entry["algorithm"], "helps": entry["helps"],
                             "attached": stage in self._stages, "params": params}
        return {"stages": stages}

    def save(self, path=DEFAULT_PATH):
        """Persist the active values so the next start picks them up."""
        with self._lock:
            snapshot = {stage: dict(params) for stage, params in self.values.items()}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle, indent=2)
        LOG.info("Saved active tuning to %s", path)
        return path

    def update(self, changes):
        """Apply {stage: {param: value}} to the running pipeline.

        Returns {applied: [...], restart_required: [...]}. Values are validated
        first; nothing is applied if any value is invalid."""
        checked = []
        for stage, params in changes.items():
            if stage not in SCHEMA:
                raise ValueError(f"Unknown tuning stage {stage!r}")
            if not isinstance(params, dict):
                raise ValueError(f"{stage} must map parameter names to values")
            for name, value in params.items():
                if name not in SCHEMA[stage]["params"]:
                    raise ValueError(f"Unknown parameter {stage}.{name}")
                checked.append((stage, name, _check(stage, name, value)))
        applied, restart = [], []
        with self._lock:
            for stage, name, value in checked:
                self.values[stage][name] = value
                spec = SCHEMA[stage]["params"][name]
                instance = self._stages.get(stage)
                if not spec["live"] or instance is None:
                    restart.append(f"{stage}.{name}")
                    continue
                attribute = spec.get("attr", name)
                transform = spec.get("transform")
                if transform:
                    value_out = transform(instance, value)
                elif spec.get("zero_means_none") and not value:
                    value_out = None
                else:
                    value_out = value
                setattr(instance, attribute, value_out)
                applied.append(f"{stage}.{name}")
        if applied:
            LOG.info("Live tuning applied: %s", ", ".join(applied))
        if restart:
            LOG.warning("Tuning stored but needs restart: %s", ", ".join(restart))
        return {"applied": applied, "restart_required": restart}


if __name__ == "__main__":
    print(f"Wrote {write_defaults()} with all defaults - edit it and start the "
          f"scheduler with --tuning to use it.")
