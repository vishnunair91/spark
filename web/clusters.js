import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildGrid, contourSegments, drapeCells, hazardRegions,
         toScene } from "/radar_overlay.js";

// Radar/world frame: x = forward (m), y = left (m), z = up (m).
// three.js frame: y up, right-handed. toScene (shared with the cabin HUD in
// radar_overlay.js) maps (x, y, z) -> (-y, z, -x) to keep handedness, so the
// scene matches the cabin view instead of mirroring it.

const PALETTE = [0x4cc9f0, 0x80ed99, 0xf72585, 0xffa94d, 0xb388ff,
                 0x00f5d4, 0xff6b6b, 0xa3e635, 0x38bdf8, 0xf9c74f];
const NOISE_COLOR = 0xef4444;
const TRAIL_CAPACITY = 600;
// Static clusters on terrain the map has known for less than this are the
// approach-frontier warm-up burst: rendered faint until the map matures.
const CLUSTER_WARMUP_S = 3.0;

// Soft round sprite so points render as dots instead of hard squares.
function makePointSprite() {
  const size = 64;
  const sprite = document.createElement("canvas");
  sprite.width = sprite.height = size;
  const ctx = sprite.getContext("2d");
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, "rgba(255,255,255,1)");
  gradient.addColorStop(0.6, "rgba(255,255,255,0.8)");
  gradient.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(sprite);
}
const SPRITE = makePointSprite();

// Point sizes are in meters (sizeAttenuation), so keep them object-scale.
function pointsMaterial(color, size, opacity, vertexColors = false) {
  return new THREE.PointsMaterial({
    color: vertexColors ? 0xffffff : color, size, sizeAttenuation: true,
    map: SPRITE, transparent: true, opacity, depthWrite: false,
    alphaTest: 0.05, vertexColors,
  });
}

// ---------- scene ----------
const canvas = document.getElementById("scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);
scene.fog = new THREE.Fog(0x0b0e14, 400, 1200);

const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 3000);
camera.position.set(30, 22, 28);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1, -20);
controls.enableDamping = true;

const gridHelper = new THREE.GridHelper(1000, 100, 0x2a3245, 0x1a2030);
scene.add(gridHelper);
const ambient = new THREE.AmbientLight(0xffffff, 0.8);
scene.add(ambient);
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(100, 200, 100);
scene.add(sun);

// ---------- vehicle marker (follows platform_pose from the stream) ----------
const vehicle = new THREE.Group();
const body = new THREE.Mesh(
  new THREE.BoxGeometry(3, 2.2, 6),
  new THREE.MeshStandardMaterial({ color: 0x7fd4ff, emissive: 0x0d3350,
                                   transparent: true, opacity: 0.6 }));
body.position.y = 1.1;
const nose = new THREE.Mesh(
  new THREE.ConeGeometry(0.9, 2.2, 12),
  new THREE.MeshStandardMaterial({ color: 0x7fd4ff, emissive: 0x114455 }));
nose.rotation.x = -Math.PI / 2;  // Point along -z = world forward.
nose.position.set(0, 1.1, -4);
vehicle.add(body, nose);
scene.add(vehicle);

// ---------- stage 1: raw detections, one colored layer per source radar ----------
const RADAR_COLORS = {
  radar_front_top: 0x7fd4ff,
  radar_front_bottom: 0xffb703,
  radar_left: 0x80ed99,
  radar_right: 0xe76f51,
  radar_rear: 0xb388ff,
  ghosts: 0xff3df5,
};
const FALLBACK_RADAR_COLORS = [0x9aa4b5, 0xf9c74f, 0x38bdf8, 0xf72585];
const PER_RADAR_CAPACITY = 6000;

const rawGroup = new THREE.Group();
scene.add(rawGroup);
const rawLayers = new Map();  // radar_id -> {geometry, points, head, count}
let rawSeen = 0;

function getRawLayer(radarId) {
  let layer = rawLayers.get(radarId);
  if (layer) return layer;
  const color = RADAR_COLORS[radarId] ??
    FALLBACK_RADAR_COLORS[rawLayers.size % FALLBACK_RADAR_COLORS.length];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position",
    new THREE.BufferAttribute(new Float32Array(PER_RADAR_CAPACITY * 3), 3));
  geometry.setAttribute("color",
    new THREE.BufferAttribute(new Float32Array(PER_RADAR_CAPACITY * 3), 3));
  geometry.setDrawRange(0, 0);
  // Ghost returns render larger and brighter so multipath artifacts stand out.
  const points = radarId === "ghosts"
    ? new THREE.Points(geometry, pointsMaterial(color, 1.0, 0.95, true))
    : new THREE.Points(geometry, pointsMaterial(color, 0.45, 0.55, true));
  points.frustumCulled = false;
  rawGroup.add(points);
  layer = { geometry, points, head: 0, count: 0, base: new THREE.Color(color) };
  rawLayers.set(radarId, layer);
  addRadarLegendEntry(radarId, color, points);
  return layer;
}

function addRadarLegendEntry(radarId, color, points) {
  const label = document.createElement("label");
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = true;
  box.addEventListener("change", () => { points.visible = box.checked; });
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = "#" + color.toString(16).padStart(6, "0");
  label.append(box, swatch, " " + radarId.replace(/^radar_/, ""));
  document.getElementById("radar-legend").appendChild(label);
}

// SNR shading: brightness follows signal_strength_rel so strong reflectors
// (metal machines) visually pop out of weak clutter (rock, mud, ghosts).
const snrBox = document.getElementById("toggle-snr");
const SNR_REF = 1.0;  // snr mapping to full base brightness

function snrShade(snr) {
  if (!snrBox || !snrBox.checked) return 1.0;
  // 0 -> dim 0.25, SNR_REF -> 1.0, strong metal (~1.5+) saturates towards white.
  return 0.25 + 0.75 * Math.min((snr ?? 0) / SNR_REF, 2.0);
}

function addRawPoints(radarId, rows) {
  const layer = getRawLayer(radarId);
  const positions = layer.geometry.attributes.position.array;
  const colors = layer.geometry.attributes.color.array;
  for (const [, x, y, z, , snr] of rows) {
    const v = toScene(x, y, z);
    positions.set([v.x, v.y, v.z], layer.head * 3);
    const shade = snrShade(snr);
    colors.set([Math.min(layer.base.r * shade, 1), Math.min(layer.base.g * shade, 1),
                Math.min(layer.base.b * shade, 1)], layer.head * 3);
    layer.head = (layer.head + 1) % PER_RADAR_CAPACITY;
    layer.count = Math.min(layer.count + 1, PER_RADAR_CAPACITY);
  }
  rawSeen += rows.length;
  layer.lastUpdate = performance.now();
  layer.geometry.setDrawRange(0, layer.count);
  layer.geometry.attributes.position.needsUpdate = true;
  layer.geometry.attributes.color.needsUpdate = true;
}

// A radar that stops reporting (disabled/failed) should visibly disappear:
// clear any layer that has received nothing for a few seconds.
setInterval(() => {
  const now = performance.now();
  for (const layer of rawLayers.values()) {
    if (layer.count > 0 && now - (layer.lastUpdate ?? 0) > 4000) {
      layer.count = 0;
      layer.head = 0;
      layer.geometry.setDrawRange(0, 0);
    }
  }
}, 1000);

// ---------- stage 2: clusters (rebuilt per window) ----------
const clusterGroup = new THREE.Group();
const noiseGroup = new THREE.Group();
scene.add(clusterGroup, noiseGroup);
const centroidGeometry = new THREE.SphereGeometry(0.6, 16, 16);

function disposeGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    child.traverse((node) => {
      if (node.geometry && node.geometry !== centroidGeometry) node.geometry.dispose();
      node.material?.dispose?.();
    });
  }
}

function buildPointCloud(points, color, size, opacity) {
  const positions = new Float32Array(points.length * 3);
  points.forEach(([, x, y, z], i) => {
    const v = toScene(x, y, z);
    positions.set([v.x, v.y, v.z], i * 3);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const cloud = new THREE.Points(geometry, pointsMaterial(color, size, opacity));
  cloud.frustumCulled = false;
  return cloud;
}

// Stable cluster color: hash the quantized centroid so the same object keeps
// its color across windows (per-window HDBSCAN labels are not stable).
function clusterColor(centroid) {
  const qx = Math.round(centroid[0] / 4);
  const qy = Math.round(centroid[1] / 4);
  const qz = Math.round(centroid[2] / 4);
  const hash = Math.abs((qx * 73856093) ^ (qy * 19349663) ^ (qz * 83492791));
  return PALETTE[hash % PALETTE.length];
}

function showClusters(clusters) {
  disposeGroup(clusterGroup);
  disposeGroup(noiseGroup);
  const movingOnly = movingBox.checked;
  let clusterCount = 0, movingCount = 0, noiseCount = 0, tStart = Infinity, tEnd = -Infinity;

  for (const cluster of clusters) {
    tStart = Math.min(tStart, cluster.time_start_s);
    tEnd = Math.max(tEnd, cluster.time_end_s);

    if (cluster.is_noise) {
      noiseCount += cluster.count;
      noiseGroup.add(buildPointCloud(cluster.points, NOISE_COLOR, 0.5, 0.75));
      continue;
    }
    clusterCount += 1;
    const speed = cluster.mean_radial_velocity_mps;
    const moving = Math.abs(speed) > 0.5;
    if (moving) movingCount += 1;
    if (movingOnly && !moving) continue;

    // Approach-frontier burst: static clusters sitting on terrain the map has
    // known for under a few seconds are warm-up artifacts - the residual
    // passes them until the map learns the new ground. Render them faint,
    // without centroid/arrow/trail; they either firm up (map stays unable to
    // explain them = real) or vanish within seconds.
    const young = !moving && (cluster.map_age_s === null
      || (cluster.map_age_s !== undefined && cluster.map_age_s < CLUSTER_WARMUP_S));

    const color = clusterColor(cluster.centroid_m);
    clusterGroup.add(buildPointCloud(cluster.points, color, young ? 0.45 : 0.7,
                                     young ? 0.25 : 0.9));
    if (young) continue;

    const centroid = toScene(...cluster.centroid_m);
    const sphere = new THREE.Mesh(centroidGeometry,
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.6 }));
    sphere.position.copy(centroid);
    clusterGroup.add(sphere);

    // Radial velocity arrow: along the radar line of sight, outward when receding.
    if (Math.abs(speed) > 0.2) {
      const direction = centroid.clone().sub(vehicle.position).normalize()
        .multiplyScalar(Math.sign(speed));
      const length = Math.min(1.5 + Math.abs(speed), 12);
      clusterGroup.add(new THREE.ArrowHelper(direction, centroid, length, color, 1.2, 0.6));
    }

    addTrailPoint(centroid, color);
  }

  lastWindow = { tStart, tEnd, clusterCount, movingCount, noiseCount };
  refreshStats();
}

// ---------- stage 3: centroid trails across windows ----------
const trailPositions = new Float32Array(TRAIL_CAPACITY * 3);
const trailColors = new Float32Array(TRAIL_CAPACITY * 3);
const trailGeometry = new THREE.BufferGeometry();
trailGeometry.setAttribute("position", new THREE.BufferAttribute(trailPositions, 3));
trailGeometry.setAttribute("color", new THREE.BufferAttribute(trailColors, 3));
trailGeometry.setDrawRange(0, 0);
const trailPoints = new THREE.Points(trailGeometry, pointsMaterial(0xffffff, 1.0, 0.9, true));
trailPoints.frustumCulled = false;
scene.add(trailPoints);
let trailHead = 0, trailCount = 0;
const trailColor = new THREE.Color();

function addTrailPoint(position, color) {
  trailPositions.set([position.x, position.y, position.z], trailHead * 3);
  trailColor.set(color);
  trailColors.set([trailColor.r, trailColor.g, trailColor.b], trailHead * 3);
  trailHead = (trailHead + 1) % TRAIL_CAPACITY;
  trailCount = Math.min(trailCount + 1, TRAIL_CAPACITY);
  trailGeometry.setDrawRange(0, trailCount);
  trailGeometry.attributes.position.needsUpdate = true;
  trailGeometry.attributes.color.needsUpdate = true;
}

// ---------- tracker output: persistent object markers that glide ----------
const trackGroup = new THREE.Group();
scene.add(trackGroup);
const trackMarkers = new Map();  // track_id -> {group, sphere, arrow, target, lastSeen}
const trackGeometry = new THREE.SphereGeometry(0.9, 18, 18);
const ringGeometry = new THREE.RingGeometry(1.4, 1.8, 32);

function trackColor(id) {
  return PALETTE[id % PALETTE.length];
}

function updateTracks(tracks) {
  const now = performance.now();
  for (const track of tracks) {
    let marker = trackMarkers.get(track.track_id);
    const color = track.ghost_suspect ? 0xff2d2d : trackColor(track.track_id);
    if (!marker) {
      const group = new THREE.Group();
      const sphere = new THREE.Mesh(trackGeometry,
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.7 }));
      const ring = new THREE.Mesh(ringGeometry,
        new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.6 }));
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = -0.6;
      group.add(sphere, ring);
      trackGroup.add(group);
      marker = { group, sphere, arrow: null, target: null, lastSeen: now };
      trackMarkers.set(track.track_id, marker);
      marker.group.position.copy(toScene(...track.position_m));
    }
    marker.lastSeen = now;
    marker.target = toScene(...track.position_m);
    // Alarm policy: tracks the aggregator marked insignificant (persistent
    // clutter/ghost verdicts) stay visible but small, dim and unlabeled.
    // Detection is untouched - this is display decluttering only.
    const suppressed = track.significant === false;
    marker.group.scale.setScalar(suppressed ? 0.4 : 1.0);
    marker.sphere.material.color.set(color);
    marker.sphere.material.emissive.set(color);
    marker.sphere.material.emissiveIntensity = suppressed ? 0.15 : 0.7;
    marker.sphere.material.opacity = suppressed ? 0.25 : (track.coasting ? 0.4 : 1.0);
    marker.sphere.material.transparent = suppressed || track.coasting;
    // Full 2D velocity arrow from the Kalman state (not just radial projection).
    if (marker.arrow) { marker.group.remove(marker.arrow); marker.arrow = null; }
    if (track.speed_mps > 0.3 && !suppressed) {
      const direction = toScene(track.velocity_mps[0] + track.position_m[0],
                                track.velocity_mps[1] + track.position_m[1],
                                track.position_m[2])
        .sub(toScene(...track.position_m)).normalize();
      marker.arrow = new THREE.ArrowHelper(
        direction, new THREE.Vector3(0, 0, 0),
        Math.min(2 + track.speed_mps * 2, 14), color, 1.4, 0.7);
      marker.group.add(marker.arrow);
    }
    // Classifier verdict floats above the marker (makeTextSprite is hoisted).
    // A micro-Doppler gait confirmation is independent physical evidence that
    // this is a person - flag it explicitly.
    let labelText = track.class
      ? `${track.class.toUpperCase()} ${Math.round((track.class_confidence ?? 0) * 100)}%`
      : null;
    if (suppressed) labelText = null;  // dim markers carry no text
    if (track.gait_confirmed) {
      const hz = track.micro_doppler?.cadence_hz;
      labelText = `${labelText ?? "TRACK"} · GAIT${hz ? ` ${hz.toFixed(1)}Hz` : ""}`;
    }
    if (labelText !== marker.labelText) {
      if (marker.label) {
        marker.group.remove(marker.label);  // material is cached/shared: no dispose
        marker.label = null;
      }
      if (labelText) {
        marker.label = makeTextSprite(labelText, track.gait_confirmed ? "#ffd166" : "#ffffff", 1.6);
        marker.label.position.set(0, 2.6, 0);
        marker.group.add(marker.label);
      }
      marker.labelText = labelText;
    }
  }
  // Remove markers the tracker stopped reporting.
  for (const [id, marker] of trackMarkers) {
    if (now - marker.lastSeen > 5000) {
      trackGroup.remove(marker.group);
      trackMarkers.delete(id);
    }
  }
}

// ---------- terrain map: static structure as colored ground cells ----------
const terrainGroup = new THREE.Group();
scene.add(terrainGroup);
// Proper contour plot: the surface is a smooth elevation gradient (dark low,
// light high) so relief reads like a topographic map and the contour lines
// carry the structure. Hazards blend an accent over the gradient instead of
// fully recoloring cells. 1 drivable, 2 slope, 3 wall, 4 edge, 5 obstacle
// (compact wall island, e.g. a parked machine).
const ELEVATION_LOW = [0.13, 0.17, 0.25];
const ELEVATION_HIGH = [0.84, 0.86, 0.88];
const CATEGORY_ACCENTS = {  // category -> [rgb accent, blend strength]
  2: [[0.72, 0.60, 0.42], 0.15],
  3: [[1.0, 0.36, 0.18], 0.55],
  4: [[1.0, 0.80, 0.15], 0.50],
  5: [[1.0, 0.20, 0.50], 0.60],
  6: [[1.0, 0.55, 0.10], 0.65],  // pit: negative obstacle (pothole)
};

function elevationColor(fraction) {
  return ELEVATION_LOW.map((v, k) => v + (ELEVATION_HIGH[k] - v) * fraction);
}

// Billboard text label with a dark halo so it reads on any fill color.
// Materials (canvas + GPU texture) are cached by text/color: label strings
// repeat heavily (WALL, -16 m, HUMAN 97%), and rebuilding textures every
// terrain publish was a main-thread stall. Cached materials are shared, so
// sprites must never dispose them.
const spriteMaterialCache = new Map();

function textSpriteMaterial(text, colorCss) {
  const key = `${colorCss}|${text}`;
  let entry = spriteMaterialCache.get(key);
  if (entry) return entry;
  const font = "bold 48px 'Segoe UI', system-ui, sans-serif";
  const probe = document.createElement("canvas").getContext("2d");
  probe.font = font;
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(probe.measureText(text).width) + 24;
  canvas.height = 72;
  const ctx = canvas.getContext("2d");
  ctx.font = font;
  ctx.textBaseline = "middle";
  ctx.lineWidth = 8;
  ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
  ctx.strokeText(text, 12, 36);
  ctx.fillStyle = colorCss;
  ctx.fillText(text, 12, 36);
  entry = { material: new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(canvas), transparent: true, depthTest: false,
  }), aspect: canvas.width / canvas.height };
  // Bound the cache: confidence percentages create many one-off strings.
  if (spriteMaterialCache.size > 300) {
    const oldest = spriteMaterialCache.keys().next().value;
    const evicted = spriteMaterialCache.get(oldest);
    evicted.material.map.dispose();
    evicted.material.dispose();
    spriteMaterialCache.delete(oldest);
  }
  spriteMaterialCache.set(key, entry);
  return entry;
}

function makeTextSprite(text, colorCss, heightM) {
  const { material, aspect } = textSpriteMaterial(text, colorCss);
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(aspect * heightM, heightM, 1);
  sprite.renderOrder = 10;
  return sprite;
}

let lastTerrainMessage = null;
let lastTerrainSignature = null;
const terrainBox = document.getElementById("toggle-terrain");
// Rebuild when the layer is re-enabled (it skips rebuilds while hidden).
// The debug grid stays hidden while the contour map is shown - the dark grid
// lines read as false contours over the light elevation gradient.
terrainBox.addEventListener("change", () => {
  gridHelper.visible = !terrainBox.checked;
  if (terrainBox.checked && lastTerrainMessage) {
    lastTerrainSignature = null;
    updateTerrain(lastTerrainMessage);
  }
});
gridHelper.visible = !terrainBox.checked;  // terrain layer is on by default

function terrainSignature(message) {
  // Cheap change detector: cell count plus rolling sums. When the vehicle is
  // parked the map stabilizes and rebuilds (the expensive part) stop entirely.
  let sum = 0;
  for (const [x, y, z, category] of message.cells) {
    sum += x * 31 + y * 17 + z * 7 + category * 101;
  }
  return `${message.cells.length}:${sum.toFixed(1)}`;
}

function updateTerrain(message) {
  lastTerrainMessage = message;
  if (!terrainBox.checked) return;          // hidden: defer the rebuild
  const signature = terrainSignature(message);
  if (signature === lastTerrainSignature) return;  // unchanged: skip rebuild
  lastTerrainSignature = signature;
  for (const child of [...terrainGroup.children]) {
    terrainGroup.remove(child);
    // Sprites share cached materials - dispose only mesh/line resources.
    if (!child.isSprite) {
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }
  }
  const cell = message.cell_m;
  // Shared geometric core (radar_overlay.js): grid + occlusion-gap draping,
  // corner-blended surface, contours and hazard regions are identical to the
  // cabin HUD; only the coloring below is this page's style.
  const { grid, zMin, zMax, zSpan } = buildGrid(message.cells, cell, message.age_s);
  const { positions, colors, worldTriangles } = drapeCells(grid, cell,
    (entry, cornerZ) => {
      let rgb = elevationColor((cornerZ - zMin) / zSpan);
      const accent = CATEGORY_ACCENTS[entry.category];
      if (accent) {
        const [tint, strength] = accent;
        rgb = rgb.map((v, k) => v + (tint[k] - v) * strength);
      }
      // Interpolated occlusion-gap fill reads as "no data".
      return entry.synthetic ? rgb.map((v) => v * 0.8) : rgb;
    });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.78,
    side: THREE.DoubleSide, depthWrite: true,
  }));
  mesh.frustumCulled = false;
  terrainGroup.add(mesh);
  addContours(worldTriangles, zMin, zMax);
  addRegionLabels(grid, cell);
}

// Float "WALL" / "EDGE" / "OBSTACLE" / "PIT" text over connected hazard regions.
const CATEGORY_LABELS = { 3: ["WALL", "#ff8a66"], 4: ["EDGE", "#ffe066"],
                          5: ["OBSTACLE", "#ff6fa5"], 6: ["PIT", "#ffa94d"] };

function addRegionLabels(grid, cell) {
  for (const region of hazardRegions(grid, cell)) {
    let [text, color] = CATEGORY_LABELS[region.category];
    if (region.category === 6 && region.depth !== null) {
      text = `PIT ${region.depth.toFixed(1)} m`;
    }
    const sprite = makeTextSprite(text, color, 3.0);
    sprite.position.copy(toScene(region.centerX, region.centerY, region.topZ + 3.5));
    terrainGroup.add(sprite);
  }
}

// Topographic contour lines over the draped terrain (extraction shared with
// the cabin HUD; this page's line styling below).
function addContours(worldTriangles, zMin, zMax) {
  const { minor, major, majorMidpoints } = contourSegments(worldTriangles, zMin);
  for (const [segments, color, opacity] of [[minor, 0xcfd8e3, 0.32], [major, 0xffffff, 0.75]]) {
    if (!segments.length) continue;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(segments), 3));
    const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({
      color, transparent: true, opacity, depthWrite: false,
    }));
    lines.frustumCulled = false;
    terrainGroup.add(lines);
  }
  // Elevation labels on major contours, spaced out so they never pile up.
  const placed = [];
  for (const { level, point } of majorMidpoints) {
    if (placed.length >= 20) break;
    if (placed.some((q) => q.distanceTo(point) < 25)) continue;
    const sprite = makeTextSprite(`${level} m`, "#e8eef7", 2.2);
    sprite.position.set(point.x, point.y + 1.2, point.z);
    terrainGroup.add(sprite);
    placed.push(point);
  }
}

// ---------- vehicle pose updates ----------
const followBox = document.getElementById("toggle-follow");
const movingBox = document.getElementById("toggle-moving");
let lastPose = null;
let poseInitialized = false;

function vehicleForward() {
  const yaw = THREE.MathUtils.degToRad(lastPose ? lastPose.yaw_deg : 0);
  return new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
}

// Snap the camera behind the vehicle looking along its heading, matching the
// cabin view's orientation (world-left appears on the left of the screen).
document.getElementById("chase-view").addEventListener("click", () => {
  const forward = vehicleForward();
  camera.position.copy(vehicle.position).addScaledVector(forward, -25).add(new THREE.Vector3(0, 12, 0));
  controls.target.copy(vehicle.position).addScaledVector(forward, 15);
});

function updatePose(message) {
  lastPose = message;
  const position = toScene(...message.position_m);
  const delta = position.clone().sub(poseInitialized ? vehicle.position : controls.target);
  vehicle.position.copy(position);
  // World yaw (about z, x->y) maps to the same angle about the scene y axis.
  vehicle.rotation.y = THREE.MathUtils.degToRad(message.yaw_deg);
  if (followBox.checked && delta.lengthSq() > 0) {
    // First pose centers the view on the vehicle; later poses track its motion.
    camera.position.add(delta);
    controls.target.add(delta);
  }
  poseInitialized = true;
  refreshStats();
}

// ---------- HUD, toggles, stream ----------
const stats = document.getElementById("stats");
let lastWindow = null;

function refreshStats() {
  const lines = [];
  if (lastWindow) {
    lines.push(`window     ${lastWindow.tStart.toFixed(2)}s – ${lastWindow.tEnd.toFixed(2)}s`,
               `clusters   ${lastWindow.clusterCount} (${lastWindow.movingCount} moving)`,
               `noise pts  ${lastWindow.noiseCount}`);
  }
  if (lastPose) {
    const [x, y] = lastPose.position_m;
    lines.push(`vehicle    (${x.toFixed(1)}, ${y.toFixed(1)}) m  hdg ${lastPose.yaw_deg.toFixed(0)}°`);
  }
  lines.push(`raw seen   ${rawSeen}`);
  stats.textContent = lines.join("\n");
}

const bindToggle = (id, ...objects) => {
  const box = document.getElementById(id);
  box.addEventListener("change", () => objects.forEach((o) => { o.visible = box.checked; }));
};
bindToggle("toggle-raw", rawGroup);
bindToggle("toggle-clusters", clusterGroup);
bindToggle("toggle-noise", noiseGroup);
bindToggle("toggle-trails", trailPoints);
bindToggle("toggle-tracks", trackGroup);
bindToggle("toggle-terrain", terrainGroup);

// ---------- collapsible control panel: keep the 3D view unobstructed ----------
const panel = document.getElementById("panel");
const panelToggle = document.getElementById("panel-toggle");
const setPanel = (open) => {
  panel.classList.toggle("open", open);
  panelToggle.style.display = open ? "none" : "block";
};
panelToggle.addEventListener("click", () => setPanel(true));
document.getElementById("panel-close").addEventListener("click", () => setPanel(false));
setPanel(false);  // collapsed by default: clean simulation view

const status = document.getElementById("status");
const source = new EventSource("/events");
source.onopen = () => { status.textContent = "● live"; status.classList.add("connected"); };
source.onerror = () => { status.textContent = "reconnecting…"; status.classList.remove("connected"); };
source.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.type === "points") addRawPoints(message.radar ?? "all", message.points);
  else if (message.type === "clusters") showClusters(message.clusters);
  else if (message.type === "tracks") updateTracks(message.tracks);
  else if (message.type === "terrain") updateTerrain(message);
  else if (message.type === "pose") updatePose(message);
};

// ---------- render loop ----------
function resize() {
  const { clientWidth, clientHeight } = renderer.domElement;
  renderer.setSize(clientWidth, clientHeight, false);
  camera.aspect = clientWidth / clientHeight;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

renderer.setAnimationLoop(() => {
  controls.update();
  // Glide track markers toward their latest Kalman positions.
  for (const marker of trackMarkers.values()) {
    if (marker.target) marker.group.position.lerp(marker.target, 0.08);
  }
  renderer.render(scene, camera);
});

// Debug/console access.
window.__viz = { scene, camera, controls, vehicle, toScene };
