import * as THREE from "three";
import { Sky } from "three/addons/objects/Sky.js";
import { buildGrid, contourSegments, cornerHeight, drapeCells, hazardRegions } from "/radar_overlay.js";

const $ = (id) => document.getElementById(id);
const canvas = $("world");
const radarCanvas = $("radar");
const radarContext = radarCanvas.getContext("2d");
const keys = new Set();
let scene;
let snapshot;
let shownPose;
let previousPose;
let poseReceivedAt = 0;
let lookYaw = 0;
let lookPitch = -0.055;
let dragging = false;
let changingScene = false;
let connected = false;
let rendererFailed = false;
let previousFrameId = -1;
let previousFrameAt = performance.now();
let tuningState;
let tuningBaseline = {};
let inspectionEpoch;
let inspectionStartingAngles = new Map();
let inspectionBusy = false;
let inspectionError = "";
let inspectionSelected = null;
let inspectionPending = null;  // latest requested aim {radar_id, axis, angle} until the simulator confirms
let knobDrag = null;           // {pointerId, last, theta} while the knob is held
// Dashboard joystick: tilts both front radars together. It works like a real
// stick - push to move, let go and it springs back while the radars stay.
const FRONT_RADARS = ["radar_front_top", "radar_front_bottom"];
const frontTilt = { drag: null, key: 0, offsets: null, lastAt: 0, busy: false, error: "" };
// Settings of this page: the values below, overridden by web/cabin_config.json
// (read once when the page loads; see the notes in that file).
const cabinConfig = {
  path_max_turn_deg: 45,   // while steering, the path lines follow the turn only this far round
  path_smoothing_s: 0.2,   // how slowly the path lines follow a steering change
  path_opacity: 1,         // where the "Distance line opacity" slider starts
  tilt_rate_deg_s: 20,     // front-radar tilt speed with the joystick fully pushed
  aim_footprint_s: 4,      // how long the radar coverage footprint stays after an aim change (0 = never shown)
  barge_in_ratio: 1.5,     // open microphone: the operator is heard over the assistant from this many times its own loudness (0 = off)
  barge_in_level: 1200,    // ... and never below this microphone level (0-32767)
  alerts_wait_for_operator: 0,  // 1 = a new STOP alert waits until the operator has finished speaking
  alert_max_age_s: 2,      // a hazard announcement that cannot start within this time of being raised is shown, not spoken
  fog_from_m: 7,           // dense fog is measured from where the driver first sees the road over the dashboard
  fog_visibility_m: 10,    // dense fog: how far beyond that the eye still makes things out (where the Fog density slider starts)
};

async function loadCabinConfig() {
  try {
    const response = await fetch("/cabin_config.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    for (const [key, value] of Object.entries(await response.json())) {
      if (key.startsWith("_")) continue;  // notes
      if (key in cabinConfig && Number.isFinite(value)) cabinConfig[key] = value;
      else console.warn(`cabin_config.json: ${key} ignored (unknown setting or not a number)`);
    }
  } catch (error) {
    console.warn(`cabin_config.json not used (${error.message}); built-in settings apply`);
  }
  cabinConfig.path_max_turn_deg = Math.max(5, Math.min(170, cabinConfig.path_max_turn_deg));
  cabinConfig.path_opacity = Math.max(0, Math.min(1, cabinConfig.path_opacity));
  if (cabinConfig.barge_in_ratio > 0) cabinConfig.barge_in_ratio = Math.max(1.1, cabinConfig.barge_in_ratio);
  cabinConfig.alert_max_age_s = Math.max(0.5, cabinConfig.alert_max_age_s);
  cabinConfig.fog_from_m = Math.max(0, cabinConfig.fog_from_m);
  cabinConfig.fog_visibility_m = Math.max(1, cabinConfig.fog_visibility_m);
}
const AIM_TRAVEL_DEG = 135;    // knob travel either side of its detent
const AIM_RANGE_DEG = { pitch_deg: 45, yaw_deg: 90 };  // radar swing at full knob travel
const AIM_SHORT_NAMES = { radar_front_top: "F-TOP", radar_front_bottom: "F-LOW",
                          radar_left: "LEFT", radar_right: "RIGHT", radar_rear: "REAR" };
const SENSOR_COLORS = {
  radar_front_top: [0.50, 0.83, 1.00],
  radar_front_bottom: [1.00, 0.72, 0.01],
  radar_left: [0.50, 0.93, 0.60],
  radar_right: [0.91, 0.44, 0.32],
  radar_rear: [0.70, 0.53, 1.00],
};
const FALLBACK_SENSOR_COLORS = [[0.60, 0.64, 0.71], [0.98, 0.78, 0.31], [0.22, 0.74, 0.97], [0.97, 0.15, 0.52]];
const assignedSensorColors = new Map();
const sensorRows = new Map();
const failedSensors = new Map(); // radar_id -> detection_probability to restore
let lastSensorEpoch;

function sensorColor(radarId) {
  let color = SENSOR_COLORS[radarId] ?? assignedSensorColors.get(radarId);
  if (!color) {
    color = FALLBACK_SENSOR_COLORS[assignedSensorColors.size % FALLBACK_SENSOR_COLORS.length];
    assignedSensorColors.set(radarId, color);
  }
  return color;
}

function sensorColorCss(radarId) {
  const [r, g, b] = sensorColor(radarId);
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
  $("connection").textContent = "DISCONNECTED";
  $("connection").classList.remove("live");
  connected = false;
  keys.clear();
  renderInspection();
}

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(2500),
    cache: "no-store",
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

function populateTuning() {
  if (!tuningState) return;
  const selected = $("tuning-radar").value;
  const sensor = tuningState.sensors.find(item => item.radar_id === selected) || tuningState.sensors[0];
  tuningBaseline = {};
  for (const key of ["max_range_m", "horizontal_fov_deg", "vertical_fov_deg", "detection_probability", "noise_scale", "threshold_rel", "yaw_deg", "pitch_deg"]) {
    tuningBaseline[key] = sensor[key] ?? 0;
  }
  for (const key of ["horizontal_fov_deg", "vertical_fov_deg"]) tuningBaseline[key] = Number(tuningBaseline[key].toFixed(6));
  tuningBaseline.frame_rate_hz = tuningState.frame_rate_hz;
  for (const key of ["hard", "mud", "human", "rock", "metal"]) tuningBaseline[key] = sensor.material_strengths?.[key] ?? 0;
  const offset = sensor.offset_m ?? [0, 0, 0];
  for (const [index, axis] of ["x", "y", "z"].entries()) tuningBaseline["offset_" + axis] = offset[index];
  for (const [key, value] of Object.entries(tuningBaseline)) $("tune-" + key).value = value;
  tuningBaseline.ghost_probability = tuningState.ghost_probability ?? 0;
  $("tune-ghost_probability").value = tuningBaseline.ghost_probability;
  $("tune-ghost_probability").disabled = !tuningState.multipath_enabled;
  for (const control of document.querySelectorAll("[data-material-tuning]")) control.disabled = !tuningState.return_model_enabled;
  // Mounting is physical per-sensor geometry; it cannot be applied to "all".
  for (const control of document.querySelectorAll("#mounting-section input")) control.disabled = selected === "all";
  $("tuning-status").textContent = selected === "all"
    ? "Only edited values apply to all sensors. Displayed defaults are from the front sensor."
    : "Changes apply to this sensor; frame rate is shared.";
  $("tuning-status").classList.remove("invalid");
}

function inspectionAxis(id) {
  if (id === "radar_front_top" || id === "radar_front_bottom" || id === "radar_rear") return "pitch_deg";
  if (id === "radar_left" || id === "radar_right") return "yaw_deg";
  return null;
}

function inspectionName(id) {
  return id.replace(/^radar_/, "").replaceAll("_", " ").toUpperCase();
}

function drawCoverage(sensors, selected, selectedYaw) {
  const diagram = $("coverage-diagram");
  const ctx = diagram.getContext("2d");
  const x = diagram.width / 2, y = diagram.height / 2, radius = diagram.width / 2 - 6;
  ctx.clearRect(0, 0, diagram.width, diagram.height);
  ctx.strokeStyle = "#639b8d66";
  ctx.lineWidth = 1.5;
  for (const r of [radius / 2, radius]) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
  }
  for (const sensor of sensors) {
    if (sensor.detection_probability === 0) continue;
    const isSelected = sensor.radar_id === selected;
    const yaw = isSelected && selectedYaw !== null ? selectedYaw : sensor.yaw_deg;
    const direction = -Math.PI / 2 - yaw * Math.PI / 180;
    const half = sensor.horizontal_fov_deg * Math.PI / 360;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, radius, direction - half, direction + half);
    ctx.closePath();
    ctx.fillStyle = isSelected ? "#63e6c055" : "#62b9a316";
    ctx.strokeStyle = isSelected ? "#a4f6df" : "#7bcdb366";
    ctx.lineWidth = isSelected ? 2.5 : 1;
    ctx.fill(); ctx.stroke();
  }
  ctx.fillStyle = "#d5eee7";
  ctx.fillRect(x - 7, y - 13, 14, 28);
  ctx.beginPath(); ctx.moveTo(x - 7, y - 13); ctx.lineTo(x, y - 22); ctx.lineTo(x + 7, y - 13); ctx.fill();
}

function inspectionSensor() {
  return tuningState?.sensors.find(sensor =>
    sensor.radar_id === inspectionSelected && inspectionAxis(sensor.radar_id));
}

// Knob convention: clockwise aims toward the right-hand label - UP for the
// tilting front/rear radars, RIGHT for the side radars (yaw is positive left).
// Offsets are degrees away from the angle this page first saw for the scenario.
function aimOffset(sensor, axis, angle) {
  const start = inspectionStartingAngles.get(sensor.radar_id)?.[axis] ?? angle;
  if (axis === "pitch_deg") return angle - start;
  return -(((angle - start + 540) % 360 + 360) % 360 - 180);
}

function aimAngle(sensor, axis, offset) {
  const start = inspectionStartingAngles.get(sensor.radar_id)?.[axis] ?? sensor[axis];
  if (offset === 0) return start;
  if (axis === "pitch_deg") return Math.max(-90, Math.min(90, start + offset));
  return ((start - offset + 180) % 360 + 360) % 360 - 180;
}

function shownAim(sensor, axis) {
  return inspectionPending?.radar_id === sensor.radar_id ? inspectionPending.angle : sensor[axis];
}

function clampAim(value, limit) {
  return Math.max(-limit, Math.min(limit, value));
}

function renderInspection() {
  const sensors = tuningState?.sensors ?? [];
  const adjustable = sensors.filter(sensor => inspectionAxis(sensor.radar_id));
  const chips = $("inspection-sensors");
  const layout = adjustable.map(sensor => sensor.radar_id).join("|");
  if (chips.dataset.layout !== layout) {
    chips.dataset.layout = layout;
    chips.replaceChildren(...adjustable.map(sensor => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.radar = sensor.radar_id;
      button.textContent = AIM_SHORT_NAMES[sensor.radar_id];
      button.title = inspectionName(sensor.radar_id);
      return button;
    }));
  }
  if (!adjustable.some(sensor => sensor.radar_id === inspectionSelected)) {
    inspectionSelected = adjustable[0]?.radar_id ?? null;
  }
  const sensor = inspectionSensor();
  const axis = sensor && inspectionAxis(sensor.radar_id);
  const available = connected && !changingScene && Boolean(sensor);
  for (const button of chips.children) {
    button.setAttribute("aria-pressed", String(button.dataset.radar === inspectionSelected));
    button.disabled = !available;
  }
  const knob = $("inspection-knob");
  knob.setAttribute("aria-disabled", String(!available));
  knob.tabIndex = available ? 0 : -1;
  let theta = 0;
  let selectedYaw = null;
  if (sensor) {
    const tilt = axis === "pitch_deg";
    const angle = shownAim(sensor, axis);
    const offset = aimOffset(sensor, axis, angle);
    const range = AIM_RANGE_DEG[axis];
    theta = knobDrag ? knobDrag.theta : clampAim(offset / range * AIM_TRAVEL_DEG, AIM_TRAVEL_DEG);
    if (!tilt) selectedYaw = angle;
    const moved = Math.abs(offset) >= 0.05;
    const side = tilt ? (offset > 0 ? "UP" : "DOWN") : (offset > 0 ? "RIGHT" : "LEFT");
    const text = `${tilt ? "TILT" : "YAW"} ${Number(angle.toFixed(1))}° · `
      + (moved ? `${Number(Math.abs(offset).toFixed(1))}° ${side}` : "DEFAULT");
    $("inspection-angle").textContent = text;
    $("inspection-low").textContent = tilt ? "DOWN" : "LEFT";
    $("inspection-high").textContent = tilt ? "UP" : "RIGHT";
    knob.setAttribute("aria-valuemin", -range);
    knob.setAttribute("aria-valuemax", range);
    knob.setAttribute("aria-valuenow", clampAim(offset, range));
    knob.setAttribute("aria-valuetext", text);
    $("inspection-return").disabled = !available || !moved;
    $("inspection-status").textContent = !connected ? "Simulator disconnected; angles may be stale."
      : inspectionError ? `Aim failed: ${inspectionError}`
      : sensor.detection_probability === 0 ? "Sensor disabled; no returns expected."
      : moved ? "Off default: part of its usual sector is unwatched."
      : "Turn the knob to aim this radar.";
  } else {
    $("inspection-angle").textContent = "No aimable radar";
    $("inspection-return").disabled = true;
    $("inspection-status").textContent = connected
      ? "This scenario has no aimable radars." : "Connect to the simulator to aim a radar.";
  }
  $("inspection-knob-face").style.transform = `rotate(${theta}deg)`;
  // Live evidence that aiming changes what the radar receives.
  const frame = sensor && snapshot?.radars?.find(item => item.radar_id === sensor.radar_id);
  $("inspection-returns").textContent = frame ? `${frame.detections.length} RETURNS` : "";
  drawCoverage(sensors, inspectionSelected, selectedYaw);
  renderFrontTilt();
}

// ---------- Front-radar tilt joystick (dashboard) ----------------------------
function frontSensors() {
  return (tuningState?.sensors ?? []).filter(sensor => FRONT_RADARS.includes(sensor.radar_id));
}

function frontTiltPush() {  // -1 (down) .. 1 (up): the stick, or the R / F keys
  return frontTilt.drag ? frontTilt.drag.push : frontTilt.key;
}

function renderFrontTilt() {
  const sensors = frontSensors();
  const available = connected && !changingScene && sensors.length > 0;
  if (!available && !frontTilt.busy) frontTilt.offsets = null;  // a new scene starts from its own angles
  const stick = $("tilt-stick");
  const push = available ? frontTiltPush() : 0;
  stick.setAttribute("aria-disabled", String(!available));
  stick.classList.toggle("held", push !== 0);
  $("tilt-stick-knob").style.transform = `translateY(${-push * Math.max(0, (stick.clientHeight - 44) / 2)}px)`;
  // What is shown is where the radars are being sent while they move, and
  // where the simulator says they are once they rest.
  const offsets = sensors.map(sensor => Math.round(frontTilt.offsets?.get(sensor.radar_id)
    ?? aimOffset(sensor, "pitch_deg", sensor.pitch_deg)));
  const moved = offsets.some(offset => offset !== 0);
  const same = offsets.every(offset => offset === offsets[0]);
  $("tilt-angle").textContent = !sensors.length ? "--" : !moved ? "DEFAULT"
    : same ? `${Math.abs(offsets[0])}° ${offsets[0] > 0 ? "UP" : "DOWN"}` : "MIXED";
  $("tilt-detail").textContent = !connected ? "Simulator disconnected"
    : !sensors.length ? "No front radars in this scene"
    : frontTilt.error ? `Tilt failed: ${frontTilt.error}`
    : sensors.map((sensor, index) => `${AIM_SHORT_NAMES[sensor.radar_id].replace("F-", "")} `
        + `${Math.round(aimAngle(sensor, "pitch_deg", offsets[index]))}°`).join(" · ");
  stick.setAttribute("aria-valuetext", `${$("tilt-angle").textContent}, ${$("tilt-detail").textContent}`);
  $("tilt-level").disabled = !available || !moved;
}

// One request per radar (mounting cannot be set for several at once), only
// the newest target matters, and paced so a held stick does not flood the
// simulator with tuning revisions.
async function frontTiltSend() {
  if (frontTilt.busy) return;
  frontTilt.busy = true;
  frontTilt.error = "";
  try {
    while (frontTilt.offsets && connected && !changingScene && tuningState) {
      const due = frontSensors().map(sensor => [sensor, aimAngle(sensor, "pitch_deg",
        Math.round(frontTilt.offsets.get(sensor.radar_id) ?? 0))]).filter(([sensor, angle]) => angle !== sensor.pitch_deg);
      if (!due.length) {
        if (frontTiltPush() === 0) frontTilt.offsets = null;  // at rest: the simulator's angles are the truth again
        break;
      }
      for (const [sensor, angle] of due) {
        const result = await api("/radar-tuning", {
          scenario_epoch: tuningState.scenario_epoch, radar_id: sensor.radar_id, pitch_deg: angle });
        if (scene && scene.scenario_epoch === result.scenario_epoch) tuningState = result;
      }
      aimShownAt = performance.now();  // show where the selected radar now points
      populateTuning();
      renderInspection();
      await pause(80);
    }
  } catch (error) {
    frontTilt.error = error.message;
    frontTilt.offsets = null;
  } finally {
    frontTilt.busy = false;
    renderFrontTilt();
  }
}

function frontTiltTick() {
  const now = performance.now();
  const dt = Math.min(0.2, (now - frontTilt.lastAt) / 1000);
  frontTilt.lastAt = now;
  const push = frontTiltPush();
  const sensors = frontSensors();
  if (!push || !sensors.length || !connected || changingScene) return;
  // Both radars get the same change, so a radar trimmed by itself with the
  // aim knob keeps its difference from the other.
  frontTilt.offsets ??= new Map(sensors.map(sensor =>
    [sensor.radar_id, aimOffset(sensor, "pitch_deg", sensor.pitch_deg)]));
  for (const sensor of sensors) {
    frontTilt.offsets.set(sensor.radar_id, clampAim(
      (frontTilt.offsets.get(sensor.radar_id) ?? 0) + push * cabinConfig.tilt_rate_deg_s * dt, AIM_RANGE_DEG.pitch_deg));
  }
  renderFrontTilt();
  frontTiltSend();
}
setInterval(frontTiltTick, 50);

function frontTiltLevel() {
  const sensors = frontSensors();
  if (!sensors.length || !connected || changingScene) return;
  frontTilt.offsets = new Map(sensors.map(sensor => [sensor.radar_id, 0]));
  renderFrontTilt();
  frontTiltSend();
}

function frontTiltStickPush(event) {
  const rect = $("tilt-stick").getBoundingClientRect();
  const travel = Math.max(1, (rect.height - 44) / 2);
  const push = clampAim((rect.top + rect.height / 2 - event.clientY) / travel, 1);
  return Math.abs(push) < 0.15 ? 0 : push;  // a little slack around the middle
}

function endFrontTiltDrag(event) {
  if (!frontTilt.drag || event.pointerId !== frontTilt.drag.pointerId) return;
  frontTilt.drag = null;  // springs back; the radars stay where they are
  renderFrontTilt();
  frontTiltSend();
}

$("tilt-stick").addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || $("tilt-stick").getAttribute("aria-disabled") === "true") return;
  event.preventDefault();  // keep the keyboard focus on driving
  $("tilt-stick").setPointerCapture(event.pointerId);
  frontTilt.drag = { pointerId: event.pointerId, push: frontTiltStickPush(event) };
  frontTilt.lastAt = performance.now();
  renderFrontTilt();
});
$("tilt-stick").addEventListener("pointermove", (event) => {
  if (!frontTilt.drag || event.pointerId !== frontTilt.drag.pointerId) return;
  frontTilt.drag.push = frontTiltStickPush(event);
  renderFrontTilt();
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  $("tilt-stick").addEventListener(type, endFrontTiltDrag);
}
$("tilt-level").addEventListener("click", (event) => {
  if (event.detail > 0) event.currentTarget.blur();
  frontTiltLevel();
});
// R / F hold the stick up / down from the keyboard; C is the LEVEL button.
const TILT_KEYS = { KeyR: 1, KeyF: -1 };
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.target.matches("input, select, textarea")) return;
  if (event.code in TILT_KEYS) {
    event.preventDefault();
    if (!event.repeat) { frontTilt.key = TILT_KEYS[event.code]; frontTilt.lastAt = performance.now(); renderFrontTilt(); }
  } else if (event.code === "KeyC" && !event.repeat) {
    event.preventDefault();
    frontTiltLevel();
  }
});
document.addEventListener("keyup", (event) => {
  if (TILT_KEYS[event.code] === frontTilt.key) { frontTilt.key = 0; renderFrontTilt(); frontTiltSend(); }
});
window.addEventListener("blur", () => { frontTilt.key = 0; frontTilt.drag = null; renderFrontTilt(); frontTiltSend(); });

// Only the newest knob position matters: one request in flight at a time,
// paced so a drag does not flood the simulator with tuning revisions.
async function requestAim(sensor, axis, angle) {
  inspectionPending = { radar_id: sensor.radar_id, axis, angle };
  aimShownAt = performance.now();
  renderInspection();
  if (inspectionBusy) return;
  inspectionBusy = true;
  inspectionError = "";
  try {
    let sent = null;
    while (inspectionPending !== sent && connected && !changingScene && tuningState) {
      sent = inspectionPending;
      const result = await api("/radar-tuning", {
        scenario_epoch: tuningState.scenario_epoch, radar_id: sent.radar_id, [sent.axis]: sent.angle,
      });
      if (scene && scene.scenario_epoch === result.scenario_epoch) {
        tuningState = result;
        populateTuning();
      }
      if (inspectionPending !== sent) await new Promise(resolve => setTimeout(resolve, 100));
    }
  } catch (error) {
    inspectionError = error.message;
  } finally {
    inspectionBusy = false;
    inspectionPending = null;
    renderInspection();
  }
}

function aimToOffset(offset) {
  const sensor = inspectionSensor();
  if (!sensor || !connected || changingScene) return;
  const axis = inspectionAxis(sensor.radar_id);
  const angle = aimAngle(sensor, axis, clampAim(offset, AIM_RANGE_DEG[axis]));
  if (angle !== shownAim(sensor, axis)) requestAim(sensor, axis, angle);
  else renderInspection();
}

function stepAim(steps) {
  const sensor = inspectionSensor();
  if (!sensor) return;
  const axis = inspectionAxis(sensor.radar_id);
  aimToOffset(Math.round(aimOffset(sensor, axis, shownAim(sensor, axis))) + steps);
}

function knobPointerAngle(event) {
  const rect = $("inspection-knob").getBoundingClientRect();
  return Math.atan2(event.clientX - rect.left - rect.width / 2,
                    rect.top + rect.height / 2 - event.clientY) * 180 / Math.PI;
}

function endKnobDrag(event) {
  if (!knobDrag || event.pointerId !== knobDrag.pointerId) return;
  knobDrag = null;
  $("inspection-knob").classList.remove("held");
  $("inspection-knob").blur();  // arrow keys go back to driving the truck
  renderInspection();
}

$("inspection-knob").addEventListener("pointerdown", (event) => {
  const sensor = inspectionSensor();
  if (event.button !== 0 || !sensor || !connected || changingScene) return;
  event.preventDefault();
  const knob = event.currentTarget;
  const axis = inspectionAxis(sensor.radar_id);
  const offset = aimOffset(sensor, axis, shownAim(sensor, axis));
  knob.setPointerCapture(event.pointerId);
  knob.classList.add("held");
  knobDrag = { pointerId: event.pointerId, last: knobPointerAngle(event),
               theta: clampAim(offset / AIM_RANGE_DEG[axis] * AIM_TRAVEL_DEG, AIM_TRAVEL_DEG) };
});
$("inspection-knob").addEventListener("pointermove", (event) => {
  const sensor = inspectionSensor();
  if (!knobDrag || event.pointerId !== knobDrag.pointerId || !sensor) return;
  // Relative turning: the knob follows the pointer's sweep around its centre.
  const angle = knobPointerAngle(event);
  const delta = ((angle - knobDrag.last + 540) % 360) - 180;
  knobDrag.last = angle;
  knobDrag.theta = clampAim(knobDrag.theta + delta, AIM_TRAVEL_DEG);
  const range = AIM_RANGE_DEG[inspectionAxis(sensor.radar_id)];
  aimToOffset(Math.round(knobDrag.theta / AIM_TRAVEL_DEG * range));
});
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  $("inspection-knob").addEventListener(type, endKnobDrag);
}
$("inspection-knob").addEventListener("wheel", (event) => {
  event.preventDefault();
  stepAim(event.deltaY < 0 ? 1 : -1);
}, { passive: false });
$("inspection-knob").addEventListener("keydown", (event) => {
  const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.code];
  if (step === undefined && event.code !== "Home") return;
  event.preventDefault();
  event.stopPropagation();  // these keys aim the radar here, not steer the truck
  if (step === undefined) aimToOffset(0);
  else stepAim(step);
});
$("inspection-sensors").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-radar]");
  if (!button) return;
  inspectionSelected = button.dataset.radar;
  aimShownAt = performance.now();
  if (event.detail > 0) button.blur();
  renderInspection();
});
$("inspection-return").addEventListener("click", (event) => {
  if (event.detail > 0) event.currentTarget.blur();
  aimToOffset(0);
});
// The aim panel is folded to its heading by default, so it does not cover the
// view; a click on the heading opens or closes the controls.
$("radar-inspection").querySelector(".aim-heading").addEventListener("click", (event) => {
  const folded = $("radar-inspection").classList.toggle("folded");
  $("aim-fold").textContent = folded ? "▸" : "▾";
  $("aim-fold").setAttribute("aria-expanded", String(!folded));
  $("aim-fold").setAttribute("aria-label", `${folded ? "Show" : "Hide"} the radar aiming controls`);
  if (!folded) aimShownAt = performance.now();  // show where the selected radar is pointing
  if (event.detail > 0) $("aim-fold").blur();   // keep the keyboard on driving
});

async function refreshTuning() {
  tuningState = await api("/radar-tuning");
  if (inspectionEpoch !== tuningState.scenario_epoch) {
    inspectionEpoch = tuningState.scenario_epoch;
    inspectionError = "";
    inspectionStartingAngles = new Map(tuningState.sensors.map(sensor =>
      [sensor.radar_id, { yaw_deg: sensor.yaw_deg, pitch_deg: sensor.pitch_deg }]));
  }
  const select = $("tuning-radar"), previous = select.value;
  select.replaceChildren();
  const all = document.createElement("option");
  all.value = "all"; all.textContent = "All radars"; select.append(all);
  for (const sensor of tuningState.sensors) {
    const option = document.createElement("option");
    option.value = sensor.radar_id; option.textContent = sensor.radar_id; select.append(option);
  }
  select.value = tuningState.sensors.some(sensor => sensor.radar_id === previous) ? previous : "all";
  populateTuning();
  renderInspection();
}

$("tuning-radar").addEventListener("change", populateTuning);
$("tuning-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (!tuningState) return;
  $("apply-tuning").disabled = true;
  try {
    const request = { scenario_epoch: tuningState.scenario_epoch, radar_id: $("tuning-radar").value };
    for (const key of ["max_range_m", "horizontal_fov_deg", "vertical_fov_deg", "detection_probability", "noise_scale", "frame_rate_hz", "threshold_rel"]) {
      if (key === "threshold_rel" && !tuningState.return_model_enabled) continue;
      const value = Number($("tune-" + key).value);
      if (value !== tuningBaseline[key]) request[key] = value;
    }
    if (request.radar_id !== "all") {
      for (const key of ["yaw_deg", "pitch_deg"]) {
        const value = Number($("tune-" + key).value);
        if (value !== tuningBaseline[key]) request[key] = value;
      }
      const offset = ["x", "y", "z"].map((axis) => Number($("tune-offset_" + axis).value));
      if (["x", "y", "z"].some((axis, index) => offset[index] !== tuningBaseline["offset_" + axis])) {
        request.offset_m = offset;
      }
    }
    if (tuningState.multipath_enabled) {
      const ghost = Number($("tune-ghost_probability").value);
      if (ghost !== tuningBaseline.ghost_probability) request.ghost_probability = ghost;
    }
    if (tuningState.return_model_enabled) {
      const strengths = {};
      for (const key of ["hard", "mud", "human", "rock", "metal"]) {
        const value = Number($("tune-" + key).value);
        if (value !== tuningBaseline[key]) strengths[key] = value;
      }
      if (Object.keys(strengths).length) request.material_strengths = strengths;
    }
    if (Object.keys(request).length === 2) {
      $("tuning-status").textContent = "No tuning values changed.";
      $("tuning-status").classList.remove("invalid");
      return;
    }
    tuningState = await api("/radar-tuning", request);
    populateTuning();
    $("tuning-status").textContent = `Applied revision ${tuningState.revision}. ${tuningState.frame_rate_hz} Hz per radar.`;
  } catch (error) {
    $("tuning-status").textContent = error.message;
    $("tuning-status").classList.add("invalid");
  } finally {
    $("apply-tuning").disabled = false;
  }
});

$("open-config").addEventListener("click", () => {
  populateTuning();
  $("config-modal").hidden = false;
});
$("close-config").addEventListener("click", () => { $("config-modal").hidden = true; });
$("config-modal").addEventListener("pointerdown", (event) => {
  if (event.target === $("config-modal")) $("config-modal").hidden = true;
});
document.addEventListener("keydown", (event) => {
  if (event.code === "Escape" && !$("config-modal").hidden) $("config-modal").hidden = true;
});

const ROAD_MAX_GRADE = 0.10;  // mirror of radar_simulator.road_profile
const ROAD_BLEND_M = 6.0;
const roadProfileCache = new WeakMap();

function terrainHeight(ground, x, y) {
  let height = ground.height_m || 0;
  if (ground.pit) {
    const pit = ground.pit;
    const inward = Math.max(0, 1 - Math.hypot(x - pit.center_xy_m[0], y - pit.center_xy_m[1]) / pit.radius_m);
    const progress = inward * pit.terraces;
    const bench = Math.floor(progress);
    const ramp = Math.min(1, Math.max(0, (progress - bench - 0.35) / 0.65));
    height -= pit.depth_m * (bench + ramp) / pit.terraces;
  }
  return height;
}

function roadProfile(ground) {
  let profile = roadProfileCache.get(ground);
  if (profile) return profile;
  const vertices = ground.road.centerline_m;
  profile = vertices.map(([x, y]) => terrainHeight(ground, x, y));
  for (const [start, end, step] of [[0, vertices.length - 1, 1], [vertices.length - 1, 0, -1]]) {
    for (let i = start; i !== end; i += step) {
      const limit = ROAD_MAX_GRADE * Math.hypot(
        vertices[i + step][0] - vertices[i][0], vertices[i + step][1] - vertices[i][1]);
      profile[i + step] = Math.min(Math.max(profile[i + step], profile[i] - limit), profile[i] + limit);
    }
  }
  roadProfileCache.set(ground, profile);
  return profile;
}

function groundHeight(ground, x, y) {
  let height = terrainHeight(ground, x, y);
  if (ground.road) {
    // Graded road corridor blending into terrain (same model as the simulator).
    const line = ground.road.centerline_m;
    const profile = roadProfile(ground);
    let best = null;
    for (let i = 0; i < line.length - 1; i++) {
      const [ax, ay] = line[i], [bx, by] = line[i + 1];
      const dx = bx - ax, dy = by - ay;
      const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
      const distance = Math.hypot(x - ax - t * dx, y - ay - t * dy);
      if (!best || distance < best[0]) best = [distance, profile[i] * (1 - t) + profile[i + 1] * t];
    }
    const halfWidth = ground.road.width_m / 2;
    if (best[0] <= halfWidth) {
      height = best[1];
    } else if (best[0] <= halfWidth + ROAD_BLEND_M) {
      const mix = (best[0] - halfWidth) / ROAD_BLEND_M;
      height = best[1] * (1 - mix) + height * mix;
    }
  }
  for (const pit of ground.depressions || []) {
    const fraction = Math.max(0, 1 - ((x - pit.center_xy_m[0]) ** 2 + (y - pit.center_xy_m[1]) ** 2) / pit.radius_m ** 2);
    height -= pit.depth_m * fraction ** 2;
  }
  return height;
}

function roadEdges(road, distance) {
  const points = road.centerline_m;
  const normals = points.slice(1).map((b, i) => {
    const a = points[i], length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [-(b[1] - a[1]) / length, (b[0] - a[0]) / length];
  });
  return [-1, 1].map(side => points.map((point, i) => {
    const before = normals[Math.max(0, i - 1)], after = normals[Math.min(i, normals.length - 1)];
    const length = Math.hypot(before[0] + after[0], before[1] + after[1]);
    const n = [(before[0] + after[0]) / length, (before[1] + after[1]) / length];
    const scale = distance / Math.max(0.5, n[0] * after[0] + n[1] * after[1]);
    return [point[0] + side * n[0] * scale, point[1] + side * n[1] * scale];
  }));
}

// ---------- three.js world renderer ----------
// World frame: x forward, y left, z up. three.js frame: y up, right-handed.
// Map (x, y, z) -> (-y, z, -x) to keep handedness (matches the pipeline viewer).
function toScene(x, y, z) {
  return new THREE.Vector3(-y, z, -x);
}

function offsetToScene(forward, left, up) {
  return new THREE.Vector3(-left, up, -forward);
}

let renderer;
let world;
let worldCamera;
let skyDome;
let sunLight;
let hemiLight;
let ambientLight;
let headlights;
let reverseLight;   // lights the ground behind the truck for the rear camera at night
let fogGlow;        // headlight backscatter: what makes fog visible at night
let rearCamera;
let rearVisibleUntil = 0;
const rearCanvas = $("rear-canvas");
const rearContext = rearCanvas.getContext("2d");
let terrainGroup;
let objectRoot;
let pointCloud;
let pointCapacity = 0;
const objectModels = new Map();  // object id -> model group
const towerLights = [];          // light-tower lamps, lit at night
const renderSize = new THREE.Vector2();
const UP = new THREE.Vector3(0, 1, 0);
const APPROACHING_TINT = [1, 0.73, 0.3];
const RECEDING_TINT = [0.39, 0.94, 0.76];
const SUN_DIRECTION = new THREE.Vector3().setFromSphericalCoords(
  1, THREE.MathUtils.degToRad(38), THREE.MathUtils.degToRad(25));

const textureLoader = new THREE.TextureLoader();

function groundTexture(url) {
  const texture = textureLoader.load(url);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = url.includes("diff") ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function paint(color, options = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.75, ...options });
}

const rockMaterial = new THREE.MeshStandardMaterial({
  map: groundTexture("/textures/rock_diff.jpg"),
  normalMap: groundTexture("/textures/rock_nor.jpg"),
  normalScale: new THREE.Vector2(0.8, 0.8),
  vertexColors: true, roughness: 0.97, metalness: 0,
});
const gravelMaterial = new THREE.MeshStandardMaterial({
  map: groundTexture("/textures/gravel_diff.jpg"),
  normalMap: groundTexture("/textures/gravel_nor.jpg"),
  normalScale: new THREE.Vector2(0.7, 0.7),
  vertexColors: true, roughness: 1, metalness: 0, side: THREE.DoubleSide,
});
const wallMaterial = new THREE.MeshStandardMaterial({
  map: groundTexture("/textures/rock_diff.jpg"),
  color: 0xb8b0a6, vertexColors: true, roughness: 1, metalness: 0, side: THREE.DoubleSide,
});
const hillMaterial = new THREE.MeshStandardMaterial({ color: 0x6f675c, roughness: 1, flatShading: true });
const GOLD = paint(0xe8a013);
const DARK_GOLD = paint(0xc98a0e);
const CHARCOAL = paint(0x26282b);
const STEEL = paint(0x9aa4b5, { metalness: 0.4, roughness: 0.5 });
const GLASS = paint(0x2f5560, { roughness: 0.25, metalness: 0.5 });
const HIVIS = paint(0xf2660d, { emissive: 0x401a02, emissiveIntensity: 0.35 });
const ROCK_GREY = paint(0x5d564e, { roughness: 1, flatShading: true });
const LIMB_GEOMETRY = new THREE.CylinderGeometry(0.5, 0.5, 1, 8);

// Open-pit palette: flat benches read as light compacted dust, steep faces as
// dark blasted rock (matches real mine aerials). Tints multiply the texture.
const FLAT_TINT = [1.95, 1.95, 1.97];
const STEEP_TINT = [0.55, 0.58, 0.66];

function slopeTint(slope, heightFraction) {
  const t = Math.min(1, Math.max(0, (slope - 0.16) / 0.45));
  const blend = t * t * (3 - 2 * t);  // smoothstep
  const depthShade = 0.82 + 0.3 * heightFraction;  // pit bottom slightly darker
  return FLAT_TINT.map((v, k) => (v + (STEEP_TINT[k] - v) * blend) * depthShade);
}

// Smooth-shaded textured height grid sampled from the analytic ground spec.
function buildTerrain(ground) {
  const xmin = ground.x_min_m ?? -100, xmax = ground.x_max_m ?? 150;
  const ymin = ground.y_min_m ?? -100, ymax = ground.y_max_m ?? 100;
  const spacing = Math.max(1.0, (xmax - xmin) / 220, (ymax - ymin) / 220);
  const rows = Math.floor((xmax - xmin) / spacing) + 1;
  const cols = Math.floor((ymax - ymin) / spacing) + 1;
  const heights = [];
  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < rows; i++) {
    const row = [];
    for (let j = 0; j < cols; j++) {
      const h = groundHeight(ground, xmin + i * spacing, ymin + j * spacing);
      row.push(h);
      zMin = Math.min(zMin, h);
      zMax = Math.max(zMax, h);
    }
    heights.push(row);
  }
  const span = Math.max(zMax - zMin, 1e-6);
  const slopeAt = (i, j) => {
    const i0 = Math.max(0, i - 1), i1 = Math.min(rows - 1, i + 1);
    const j0 = Math.max(0, j - 1), j1 = Math.min(cols - 1, j + 1);
    const dzdx = (heights[i1][j] - heights[i0][j]) / ((i1 - i0) * spacing);
    const dzdy = (heights[i][j1] - heights[i][j0]) / ((j1 - j0) * spacing);
    return Math.hypot(dzdx, dzdy);
  };
  const positions = new Float32Array(rows * cols * 3);
  const colors = new Float32Array(rows * cols * 3);
  const uvs = new Float32Array(rows * cols * 2);
  const tile = 22;  // metres per texture tile
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const x = xmin + i * spacing, y = ymin + j * spacing;
      const point = toScene(x, y, heights[i][j]);
      const index = i * cols + j;
      positions.set([point.x, point.y, point.z], index * 3);
      colors.set(slopeTint(slopeAt(i, j), (heights[i][j] - zMin) / span), index * 3);
      uvs.set([x / tile, y / tile], index * 2);
    }
  }
  const indices = [];
  for (let i = 0; i < rows - 1; i++) {
    for (let j = 0; j < cols - 1; j++) {
      const a = i * cols + j, b = a + 1, c = a + cols, d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, rockMaterial);
  mesh.receiveShadow = true;
  return mesh;
}

// Unindexed quad soup with planar per-quad UVs (road surface, berm walls).
function pushQuad(buffers, a, b, c, d, tint, uvScale) {
  const corners = [a, b, c, d].map((point) => toScene(...point));
  const uSpan = corners[0].distanceTo(corners[1]) / uvScale;
  const vSpan = corners[0].distanceTo(corners[3]) / uvScale;
  const cornerUvs = [[0, 0], [uSpan, 0], [uSpan, vSpan], [0, vSpan]];
  for (const index of [0, 1, 2, 0, 2, 3]) {
    buffers.positions.push(corners[index].x, corners[index].y, corners[index].z);
    buffers.uvs.push(...cornerUvs[index]);
    buffers.colors.push(...tint);
  }
}

function soupMesh(buffers, meshMaterial) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffers.positions), 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(buffers.uvs), 2));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(buffers.colors), 3));
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, meshMaterial);
  mesh.receiveShadow = true;
  return mesh;
}

function buildRoad(ground) {
  const road = ground.road;
  if (!road) return null;
  const group = new THREE.Group();
  const inner = roadEdges(road, road.width_m / 2);
  const outer = roadEdges(road, road.width_m / 2 + road.wall_thickness_m);
  const surface = { positions: [], uvs: [], colors: [] };
  const walls = { positions: [], uvs: [], colors: [] };
  for (let i = 0; i < road.centerline_m.length - 1; i++) {
    const a = road.centerline_m[i], b = road.centerline_m[i + 1];
    const count = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]));
    const across = Math.ceil(road.width_m);
    const interpolate = (edge, t) => edge[i].map((v, k) => v * (1 - t) + edge[i + 1][k] * t);
    const tint = road.surface_segments[i] === "mud" ? [0.42, 0.31, 0.22] : [1, 1, 1];
    for (let j = 0; j < count; j++) {
      const edges = [j / count, (j + 1) / count].map(t => inner.map(edge => interpolate(edge, t)));
      for (let k = 0; k < across; k++) {
        const points = [[0, k], [1, k], [1, k + 1], [0, k + 1]].map(([row, column]) => {
          const point = edges[row][0].map((v, axis) =>
            v * (1 - column / across) + edges[row][1][axis] * column / across);
          return [...point, groundHeight(ground, ...point) + 0.05];
        });
        pushQuad(surface, ...points, tint, 7);
      }
      for (let side = 0; side < 2; side++) {
        // Edge 0 is the right of travel, 1 the left (same as the simulator);
        // a side without a berm is an open drop.
        const sides = road.wall_sides || ["left", "right"];
        if (!sides.includes(side === 0 ? "right" : "left")) continue;
        const p = interpolate(inner[side], j / count), q = interpolate(inner[side], (j + 1) / count);
        const farP = interpolate(outer[side], j / count), farQ = interpolate(outer[side], (j + 1) / count);
        const zp = groundHeight(ground, ...p), zq = groundHeight(ground, ...q);
        const ph = [...p, zp + road.wall_height_m], qh = [...q, zq + road.wall_height_m];
        pushQuad(walls, [...p, zp], [...q, zq], qh, ph, [1, 1, 1], 5);
        pushQuad(walls, ph, qh, [...farQ, zq + road.wall_height_m],
          [...farP, zp + road.wall_height_m], [0.92, 0.9, 0.88], 5);
        pushQuad(walls, [...farP, zp], [...farQ, zq], [...farQ, zq + road.wall_height_m],
          [...farP, zp + road.wall_height_m], [0.8, 0.78, 0.75], 5);
      }
    }
  }
  if (surface.positions.length) group.add(soupMesh(surface, gravelMaterial));
  if (walls.positions.length) {
    const mesh = soupMesh(walls, wallMaterial);
    mesh.castShadow = true;
    group.add(mesh);
  }
  return group;
}

// Distant rocky hills around the mining scene so the horizon is not empty.
function addBackdrop(group, ground) {
  const xmin = ground.x_min_m ?? -100, xmax = ground.x_max_m ?? 150;
  const ymin = ground.y_min_m ?? -100, ymax = ground.y_max_m ?? 100;
  const place = (x, y, z, size) => {
    const hill = new THREE.Mesh(new THREE.IcosahedronGeometry(0.5, 1), hillMaterial);
    hill.scale.set(size[1], size[2], size[0]);
    hill.position.copy(toScene(x, y, z));
    group.add(hill);
  };
  for (let i = 0; i < 24; i++) {
    const x = xmin - 120 + i * 28;
    place(x, ymax + 85, 28 + 13 * Math.sin(i * 2), [90, 110, 70 + 30 * Math.sin(i * 3)]);
    place(x, ymin - 85, 20 + 8 * Math.cos(i), [90, 100, 65 + 20 * Math.cos(i * 2)]);
  }
  for (let i = 0; i < 12; i++) place(xmax + 85, ymin + i * 32, 25, [120, 100, 80 + 15 * Math.sin(i)]);
}

function disposeGroup(group) {
  group?.traverse((node) => {
    if (node.isMesh && node.geometry !== LIMB_GEOMETRY) node.geometry.dispose();
  });
}

function rebuildStaticWorld(definition) {
  if (terrainGroup) {
    world.remove(terrainGroup);
    disposeGroup(terrainGroup);
  }
  terrainGroup = new THREE.Group();
  terrainGroup.add(buildTerrain(definition.ground));
  const road = buildRoad(definition.ground);
  if (road) terrainGroup.add(road);
  if (definition.name === "mining") addBackdrop(terrainGroup, definition.ground);
  world.add(terrainGroup);
  for (const model of objectModels.values()) disposeGroup(model);
  objectModels.clear();
  towerLights.length = 0;
  objectRoot.clear();
}

// Box part helper: dims/offset in world convention [fwd, left, up], centre-relative.
function part(group, dims, offset, meshMaterial) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(dims[1], dims[2], dims[0]), meshMaterial);
  mesh.position.copy(offsetToScene(...offset));
  group.add(mesh);
  return mesh;
}

function miningModel(spec) {
  const [sx, sy, sz] = spec.size_m;
  const group = new THREE.Group();
  const kind = spec.kind;
  if (kind === "haul_truck") {
    part(group, [sx, sy * 0.8, sz * 0.35], [0, 0, -sz * 0.2], DARK_GOLD);
    part(group, [sx * 0.73, sy, sz * 0.3], [-sx * 0.08, 0, sz * 0.19], GOLD);
    part(group, [sx * 0.22, sy * 0.47, sz * 0.5], [sx * 0.36, sy * 0.12, sz * 0.25], GOLD);
    part(group, [0.06, sy * 0.4, sz * 0.2], [sx * 0.48, sy * 0.12, sz * 0.31], GLASS);
    const wheel = new THREE.CylinderGeometry(sz * 0.17, sz * 0.17, sy * 0.17, 14);
    for (const alongX of [-0.3, 0.3]) {
      for (const alongY of [-0.43, 0.43]) {
        const tire = new THREE.Mesh(wheel, CHARCOAL);
        tire.rotation.z = Math.PI / 2;
        tire.position.copy(offsetToScene(sx * alongX, sy * alongY, -sz * 0.33));
        group.add(tire);
      }
    }
  } else if (kind === "excavator") {
    part(group, [sx * 0.6, sy, sz * 0.22], [-sx * 0.18, 0, -sz * 0.37], CHARCOAL);
    part(group, [sx * 0.5, sy * 0.7, sz * 0.38], [-sx * 0.2, 0, -sz * 0.1], GOLD);
    part(group, [sx * 0.25, sy * 0.4, sz * 0.4], [-sx * 0.1, sy * 0.12, sz * 0.19], GLASS);
    part(group, [sx * 0.6, sy * 0.13, sz * 0.12], [sx * 0.15, 0, sz * 0.22], GOLD);
    part(group, [sx * 0.12, sy * 0.13, sz * 0.5], [sx * 0.43, 0, -sz * 0.02], GOLD);
    part(group, [sx * 0.2, sy * 0.35, sz * 0.23], [sx * 0.4, 0, -sz * 0.33], CHARCOAL);
  } else if (kind === "rock") {
    const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.5, 1), ROCK_GREY);
    mesh.scale.set(sy, sz, sx);
    group.add(mesh);
  } else if (kind === "worker") {
    const legs = part(group, [sx * 0.5, sy * 0.5, sz * 0.45], [0, 0, -sz * 0.27], CHARCOAL);
    part(group, [sx * 0.7, sy * 0.55, sz * 0.34], [0, 0, sz * 0.14], HIVIS);
    const head = new THREE.Mesh(new THREE.SphereGeometry(Math.min(sx, sy) * 0.32, 12, 10), GOLD);
    head.position.copy(offsetToScene(0, 0, sz * 0.42));
    group.add(head);
    group.userData.legs = legs;
    group.userData.limbGroup = new THREE.Group();  // animated limbs, absolute coords
  } else if (kind === "building") {
    const id = spec.id || "";
    const bodyColor = id.includes("red") ? 0xb33327 : id.includes("blue") ? 0x2563b0 : 0x8a8378;
    part(group, [sx, sy, sz], [0, 0, 0], paint(bodyColor));
    part(group, [sx * 1.05, sy * 1.07, 0.25], [0, 0, sz * 0.52], CHARCOAL);
  } else if (kind === "barrier" && sz > 4) {  // light tower
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.18, sz, 8), STEEL);
    group.add(pole);
    const head = part(group, [0.5, 1.4, 0.4], [0, 0, sz * 0.5],
      paint(0xfff6c8, { emissive: 0xfff2a8, emissiveIntensity: 1.6 }));
    const lamp = new THREE.PointLight(0xffe9b0, 0, 70, 1.4);
    lamp.position.copy(head.position);
    group.add(lamp);
    towerLights.push(lamp);
  } else if (kind === "barrier") {
    for (let i = 0; i < 12; i++) {
      part(group, [sx / 12, sy, sz], [-sx / 2 + (i + 0.5) * sx / 12, 0, 0], i % 2 ? CHARCOAL : GOLD);
    }
  } else {
    part(group, [sx, sy, sz], [0, 0, 0], GOLD);
  }
  group.traverse((node) => {
    if (node.isMesh) {
      node.castShadow = true;
      node.receiveShadow = true;
    }
  });
  return group;
}

function updateModelPose(model, spec, object) {
  model.position.copy(toScene(...object.position_m));
  if (object.body_yaw_deg !== undefined) {
    model.rotation.y = object.body_yaw_deg * Math.PI / 180;
  }
  const limbGroup = model.userData.limbGroup;
  if (!limbGroup) return;
  const limbs = object.limbs || [];
  if (model.userData.legs) model.userData.legs.visible = limbs.length === 0;
  while (limbGroup.children.length < limbs.length) {
    const mesh = new THREE.Mesh(LIMB_GEOMETRY, CHARCOAL);
    mesh.castShadow = true;
    limbGroup.add(mesh);
  }
  limbGroup.children.forEach((mesh, index) => {
    const limb = limbs[index];
    if (!limb) {
      mesh.visible = false;
      return;
    }
    mesh.visible = true;
    mesh.material = limb.kind === "leg" ? CHARCOAL : HIVIS;
    const start = toScene(...limb.start_m);
    const end = toScene(...limb.end_m);
    mesh.position.copy(start).add(end).multiplyScalar(0.5);
    const direction = end.sub(start);
    const length = Math.max(direction.length(), 0.01);
    mesh.quaternion.setFromUnitVectors(UP, direction.divideScalar(length));
    mesh.scale.set(limb.radius_m * 2, length, limb.radius_m * 2);
  });
}

function ensurePointCapacity(count) {
  if (count <= pointCapacity && pointCloud.geometry.attributes.position) return;
  pointCapacity = Math.max(16384, 2 ** Math.ceil(Math.log2(Math.max(count, 1))));
  const geometry = new THREE.BufferGeometry();
  for (const name of ["position", "color"]) {
    const attribute = new THREE.BufferAttribute(new Float32Array(pointCapacity * 3), 3);
    attribute.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute(name, attribute);
  }
  geometry.setDrawRange(0, 0);
  pointCloud.geometry.dispose();
  pointCloud.geometry = geometry;
}

// The Fog density slider: 0 (thin, the eye sees FOG_THIN_M) to 100 (dense,
// FOG_DENSE_M), in equal ratios per step.
const FOG_THIN_M = 100, FOG_DENSE_M = 3;
let fogVisibilityM = cabinConfig.fog_visibility_m;

function setFogVisibility(metres, moveSlider = false) {
  fogVisibilityM = Math.max(FOG_DENSE_M, Math.min(FOG_THIN_M, metres));
  if (moveSlider) {
    $("fog-density").value = Math.round(100 * Math.log(fogVisibilityM / FOG_THIN_M) / Math.log(FOG_DENSE_M / FOG_THIN_M));
  }
  $("fog-density-value").textContent =
    `VISIBILITY ${fogVisibilityM < 10 ? fogVisibilityM.toFixed(1).replace(".0", "") : Math.round(fogVisibilityM)} m`;
  applyAtmosphere();
}
$("fog-density").addEventListener("input", (event) => {
  setFogVisibility(FOG_THIN_M * (FOG_DENSE_M / FOG_THIN_M) ** (Number(event.currentTarget.value) / 100));
});
// Released: give the keyboard back to driving.
$("fog-density").addEventListener("change", (event) => event.currentTarget.blur());

function applyAtmosphere() {
  if (!renderer) return;
  const fog = $("fog").checked;
  const night = $("night").checked;
  skyDome.visible = !night && !fog;
  fogGlow.visible = night && fog;
  // Dense fog thickens with distance the way real fog does: everything gets
  // hazier the further away it is, with no clear zone and no curtain. Its
  // density is such that only 5 % of the contrast is left at the visibility
  // distance (the Fog density slider; it starts at fog_visibility_m of
  // web/cabin_config.json). That distance is counted from fog_from_m ahead of
  // the eye: the cab is 4 m up and the dashboard hides the road nearer than
  // that, so counted from the eye itself nothing would show.
  const denseFog = (colour) => new THREE.FogExp2(colour, Math.sqrt(3) / (cabinConfig.fog_from_m + fogVisibilityM));
  if (night) {
    // Fog at night is not black: it scatters what light there is, so distance
    // dissolves into a dim grey murk and the headlights raise a pale haze in
    // front of the truck (fogGlow) instead of reaching down the road.
    world.background = new THREE.Color(fog ? 0x1f262c : 0x04060a);
    world.fog = fog ? denseFog(0x1f262c) : new THREE.Fog(0x04060a, 60, 480);
    sunLight.intensity = 0;
    sunLight.castShadow = false;
    hemiLight.intensity = 0.05;
    ambientLight.intensity = 0.04;
    headlights.visible = true;
    headlights.intensity = fog ? 160 : 280;
  } else if (fog) {
    world.background = new THREE.Color(0xb3bac0);
    world.fog = denseFog(0xb3bac0);
    sunLight.intensity = 0.5;
    sunLight.castShadow = false;
    hemiLight.intensity = 0.55;
    ambientLight.intensity = 0.3;
    headlights.visible = false;
  } else {
    world.background = null;  // the sky dome shows through
    world.fog = new THREE.Fog(0xcfd9e4, 320, 1900);
    sunLight.intensity = 2.6;
    sunLight.castShadow = true;
    hemiLight.intensity = 1.4;
    ambientLight.intensity = 0.35;
    headlights.visible = false;
  }
  for (const lamp of towerLights) lamp.intensity = night ? 180 : 0;
}

function initialiseRenderer() {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.2;
  world = new THREE.Scene();
  worldCamera = new THREE.PerspectiveCamera(70, 1, 0.12, 2600);
  worldCamera.rotation.order = "YXZ";  // yaw then pitch, like the truck cabin
  skyDome = new Sky();
  skyDome.scale.setScalar(4500);
  const uniforms = skyDome.material.uniforms;
  uniforms.turbidity.value = 6;
  uniforms.rayleigh.value = 1.8;
  uniforms.mieCoefficient.value = 0.004;
  uniforms.sunPosition.value.copy(SUN_DIRECTION);
  world.add(skyDome);
  ambientLight = new THREE.AmbientLight(0xffffff, 0.25);
  hemiLight = new THREE.HemisphereLight(0xcfe0f4, 0x8a857c, 1.15);
  sunLight = new THREE.DirectionalLight(0xfff1dc, 2.2);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  Object.assign(sunLight.shadow.camera,
    { left: -150, right: 150, top: 150, bottom: -150, near: 50, far: 1400 });
  sunLight.shadow.bias = -0.0004;
  sunLight.shadow.camera.updateProjectionMatrix();
  world.add(ambientLight, hemiLight, sunLight, sunLight.target);
  headlights = new THREE.SpotLight(0xfff2d0, 0, 110, 0.46, 0.5, 1.2);
  headlights.visible = false;
  world.add(headlights, headlights.target);
  reverseLight = new THREE.SpotLight(0xffffff, 0, 60, 0.7, 0.6, 1.2);
  world.add(reverseLight, reverseLight.target);
  const glow = document.createElement("canvas");
  glow.width = glow.height = 256;
  const glowContext = glow.getContext("2d");
  const gradient = glowContext.createRadialGradient(128, 128, 0, 128, 128, 128);
  gradient.addColorStop(0, "rgba(255, 244, 214, 0.55)");
  gradient.addColorStop(0.45, "rgba(255, 244, 214, 0.18)");
  gradient.addColorStop(1, "rgba(255, 244, 214, 0)");
  glowContext.fillStyle = gradient;
  glowContext.fillRect(0, 0, 256, 256);
  fogGlow = new THREE.Sprite(new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(glow), transparent: true, opacity: 0.55,
    blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, fog: false,
  }));
  fogGlow.scale.set(52, 22, 1);
  fogGlow.renderOrder = 5;  // under the HUD layers
  fogGlow.visible = false;
  world.add(fogGlow);
  rearCamera = new THREE.PerspectiveCamera(85, 1, 0.12, 2600);
  rearCamera.rotation.order = "YXZ";
  objectRoot = new THREE.Group();
  world.add(objectRoot);
  const pointsMaterial = new THREE.PointsMaterial({
    size: 3, sizeAttenuation: false, vertexColors: true,
    transparent: true, opacity: 0.95, depthWrite: false,
  });
  pointsMaterial.toneMapped = false;  // keep overlay colors exact
  pointCloud = new THREE.Points(new THREE.BufferGeometry(), pointsMaterial);
  pointCloud.frustumCulled = false;
  pointCloud.visible = false;
  world.add(pointCloud);
  ensurePointCapacity(1);
  applyAtmosphere();
  // DEBUG handle
  window.__cabin = {
    renderer, world, camera: worldCamera,
    get terrain() { return terrainGroup; },
    get models() { return objectModels; },
    setLook(yaw, pitch) { lookYaw = yaw; lookPitch = pitch; },
    sun: sunLight, hemi: hemiLight, ambient: ambientLight, rock: rockMaterial,
  };
}

function radarFrames() {
  return snapshot.radars || [snapshot.frame];
}

function platformPose(frame) {
  return frame.platform_pose || frame.radar_pose;
}

function worldPoint(detection, pose) {
  const yaw = pose.yaw_deg * Math.PI / 180;
  const pitch = (pose.pitch_deg || 0) * Math.PI / 180;
  const horizontal = detection.range_m * Math.cos(detection.elevation_rad);
  const x = horizontal * Math.cos(detection.azimuth_rad);
  const y = horizontal * Math.sin(detection.azimuth_rad);
  const z = detection.range_m * Math.sin(detection.elevation_rad);
  const forward = Math.cos(pitch) * x - Math.sin(pitch) * z;
  return [
    pose.position_m[0] + Math.cos(yaw) * forward - Math.sin(yaw) * y,
    pose.position_m[1] + Math.sin(yaw) * forward + Math.cos(yaw) * y,
    pose.position_m[2] + Math.sin(pitch) * x + Math.cos(pitch) * z,
  ];
}

function updateMeshes() {
  const byId = new Map(scene.objects.map((spec) => [spec.id, spec]));
  for (const object of snapshot.objects) {
    const spec = byId.get(object.id);
    if (!spec) throw new Error(`Scene definition missing object ${object.id}`);
    let model = objectModels.get(object.id);
    if (!model) {
      model = miningModel(spec);
      objectModels.set(object.id, model);
      objectRoot.add(model);
      if (model.userData.limbGroup) objectRoot.add(model.userData.limbGroup);
    }
    updateModelPose(model, spec, object);
  }
  const frames = radarFrames();
  let total = 0;
  for (const frame of frames) total += frame.detections.length;
  ensurePointCapacity(total);
  const positionAttr = pointCloud.geometry.attributes.position;
  const colorAttr = pointCloud.geometry.attributes.color;
  const bySensor = $("sensor-colors").checked;
  let count = 0;
  for (const frame of frames) {
    const sensorTint = sensorColor(frame.radar_id);
    for (const detection of frame.detections) {
      const point = worldPoint(detection, frame.radar_pose);
      positionAttr.array[count * 3] = -point[1];
      positionAttr.array[count * 3 + 1] = point[2];
      positionAttr.array[count * 3 + 2] = -point[0];
      const tint = bySensor ? sensorTint
        : (detection.radial_velocity_mps < -0.15 ? APPROACHING_TINT : RECEDING_TINT);
      colorAttr.array[count * 3] = tint[0];
      colorAttr.array[count * 3 + 1] = tint[1];
      colorAttr.array[count * 3 + 2] = tint[2];
      count += 1;
    }
  }
  positionAttr.needsUpdate = true;
  colorAttr.needsUpdate = true;
  pointCloud.geometry.setDrawRange(0, count);
  drawRadar();
}

function drawRadar() {
  if (!$("points").checked) return;
  const ctx = radarContext;
  const width = radarCanvas.width;
  const height = radarCanvas.height;
  const originX = width / 2;
  const surround = radarFrames().length > 1;
  const originY = surround ? height / 2 : height - 8;
  const radius = surround ? height / 2 - 8 : height - 19;
  const halfFov = surround ? Math.PI : scene.radar.horizontal_fov_deg * Math.PI / 360;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#3c665b";
  ctx.lineWidth = 0.7;
  for (let i = 1; i <= 3; i++) {
    ctx.beginPath();
    ctx.arc(originX, originY, radius * i / 3, -Math.PI / 2 - halfFov, -Math.PI / 2 + halfFov);
    ctx.stroke();
  }
  for (const angle of (surround ? [0, Math.PI / 2, Math.PI, -Math.PI / 2] : [-halfFov, 0, halfFov])) {
    ctx.beginPath(); ctx.moveTo(originX, originY);
    ctx.lineTo(originX - Math.sin(angle) * radius, originY - Math.cos(angle) * radius); ctx.stroke();
  }
  const platform = platformPose(snapshot.frame);
  const yaw = platform.yaw_deg * Math.PI / 180;
  const bySensor = $("sensor-colors").checked;
  for (const frame of radarFrames()) {
    if (bySensor) ctx.fillStyle = sensorColorCss(frame.radar_id);
    for (const detection of frame.detections) {
      const point = worldPoint(detection, frame.radar_pose);
      const dx = point[0] - platform.position_m[0];
      const dy = point[1] - platform.position_m[1];
      const forward = Math.cos(yaw) * dx + Math.sin(yaw) * dy;
      const left = -Math.sin(yaw) * dx + Math.cos(yaw) * dy;
      const scale = radius / scene.radar.max_range_m;
      if (!bySensor) ctx.fillStyle = detection.radial_velocity_mps < -0.15 ? "#ffbd62" : "#6ae5be";
      ctx.fillRect(originX - left * scale, originY - forward * scale, 1.7, 1.7);
    }
  }
  ctx.fillStyle = "#edf7f1";
  ctx.beginPath(); ctx.moveTo(originX, originY - 5); ctx.lineTo(originX - 4, originY + 2);
  ctx.lineTo(originX + 4, originY + 2); ctx.closePath(); ctx.fill();
}

function updateVisibility() {
  const fog = $("fog").checked;
  const night = $("night").checked;
  const points = $("points").checked;
  $("visibility-mode").textContent = fog
    ? (night ? "NIGHT + DENSE FOG / LOW VISIBILITY" : "DENSE FOG / LOW VISIBILITY")
    : (night ? "NIGHT / HEADLIGHTS ON" : "DAYLIGHT / CLEAR VIEW");
  $("simulator").classList.toggle("night-view", night);
  $("fog-density").disabled = !fog;
  applyAtmosphere();
  if (pointCloud) pointCloud.visible = points;
  radarCanvas.hidden = !points;
  $("radar-hidden").hidden = points;
  // The approaching/receding legend is wrong while points are coloured by sensor.
  $("radar-legend").hidden = !points || $("sensor-colors").checked;
  if (snapshot && scene && points) drawRadar();
}

function ensureSensorRow(radarId) {
  let row = sensorRows.get(radarId);
  if (row) return row;
  const item = document.createElement("span");
  item.className = "sensor-row";
  const swatch = document.createElement("i");
  swatch.className = "sensor-swatch";
  swatch.style.background = sensorColorCss(radarId);
  const text = document.createElement("span");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "sensor-fail";
  button.textContent = "FAIL";
  button.title = "Set this sensor's detection probability to 0 (simulate failure)";
  button.addEventListener("click", () => toggleSensorHealth(radarId));
  item.append(swatch, text, button);
  row = { item, text, button };
  sensorRows.set(radarId, row);
  return row;
}

async function toggleSensorHealth(radarId) {
  if (!tuningState) return;
  const row = sensorRows.get(radarId);
  row.button.disabled = true;
  try {
    const isFailed = failedSensors.has(radarId);
    const sensor = tuningState.sensors.find((item) => item.radar_id === radarId);
    const target = isFailed ? failedSensors.get(radarId) : 0;
    const previous = sensor?.detection_probability ?? 0.9;
    tuningState = await api("/radar-tuning", {
      scenario_epoch: tuningState.scenario_epoch, radar_id: radarId,
      detection_probability: target,
    });
    populateTuning();
    if (isFailed) failedSensors.delete(radarId);
    else failedSensors.set(radarId, previous);
    row.item.classList.toggle("sensor-dead", !isFailed);
    row.button.textContent = isFailed ? "FAIL" : "FIX";
  } catch (error) {
    showError(`Sensor health change failed: ${error.message}`);
  } finally {
    row.button.disabled = false;
  }
}

function updateInstruments() {
  const frame = snapshot.frame;
  $("scene-name").textContent = frame.scenario;
  $("frame-id").textContent = frame.frame_id;
  $("scenario").value = frame.scenario;
  const speed = frame.truck.speed_mps * 3.6;
  $("speed").textContent = speed.toFixed(1);
  $("hud-speed").textContent = Math.round(speed);
  $("speed-bar").style.width = `${Math.min(100, speed / (scene.truck.max_speed_mps * 3.6) * 100)}%`;
  $("drive-state").textContent = frame.truck.control_active ? "DRIVING" : "BRAKED";
  $("drive-light").classList.toggle("active", frame.truck.control_active);
  const platform = platformPose(frame);
  $("heading").textContent = String(Math.round((platform.yaw_deg + 360) % 360)).padStart(3, "0");
  for (const [index, axis] of ["x", "y", "z"].entries()) $("position-" + axis).textContent = platform.position_m[index].toFixed(1);
  $("range").textContent = `${scene.radar.max_range_m} M`;
  const frames = radarFrames();
  $("point-count").textContent = `${frames.reduce((sum, sensor) => sum + sensor.detections.length, 0)} POINTS`;
  $("sensor-layout").textContent = `LIVE SIMULATION / ${frames.length} RADAR${frames.length === 1 ? "" : "S"}`;
  if (lastSensorEpoch !== frame.scenario_epoch) {
    // Scenario change resets server-side tuning, so clear local failure state.
    lastSensorEpoch = frame.scenario_epoch;
    failedSensors.clear();
    for (const row of sensorRows.values()) {
      row.item.classList.remove("sensor-dead");
      row.button.textContent = "FAIL";
    }
  }
  const rows = frames.map((sensor) => {
    const row = ensureSensorRow(sensor.radar_id);
    row.text.textContent =
      `${sensor.radar_id.replace("radar_", "").replaceAll("_", " ").toUpperCase()}: ${sensor.detections.length}`;
    return row.item;
  });
  // Only rebuild the DOM when the sensor set changes, so buttons stay clickable.
  const layout = frames.map((sensor) => sensor.radar_id).join();
  if ($("sensor-counts").dataset.layout !== layout) {
    $("sensor-counts").dataset.layout = layout;
    $("sensor-counts").replaceChildren(...rows);
  }
}

function controls() {
  if (!connected || changingScene || keys.has("Space") || document.hidden) return { forward: 0, left: 0, turn: 0 };
  const held = (key) => keys.has(key);
  // A/D steer like a real truck (no crab/strafe): releasing the key stops the
  // rotation and the vehicle drives straight on its new heading.
  return {
    forward: Number(held("KeyW") || held("ArrowUp")) - Number(held("KeyS") || held("ArrowDown")),
    left: 0,
    turn: Number(held("KeyQ") || held("KeyA") || held("ArrowLeft"))
        - Number(held("KeyE") || held("KeyD") || held("ArrowRight")),
  };
}

async function releaseControls() {
  keys.clear();
  dragging = false;
  if (scene) {
    try {
      await api("/truck-control", { scenario_epoch: scene.scenario_epoch, forward: 0, left: 0, turn: 0 });
    } catch (error) {
      showError(`Could not send brake command: ${error.message}. Server auto-brakes after 0.5 seconds.`);
    }
  }
}

async function switchScene(name) {
  if (changingScene) return;
  changingScene = true;
  keys.clear();
  try {
    await api("/scenario", { name });
    scene = undefined;
    previousPose = undefined;
    shownPose = undefined;
    lookYaw = 0;
    lookPitch = -0.055;
  } catch (error) {
    showError(`Scene switch failed: ${error.message}`);
  } finally {
    changingScene = false;
  }
}

async function poll() {
  if (rendererFailed) return;
  try {
    if (!changingScene) {
      const state = await api("/view-frame");
      if (rendererFailed) return;
      if (!scene || scene.scenario_epoch !== state.frame.scenario_epoch || scene.tuning_revision !== state.frame.tuning_revision) {
        const changedScenario = !scene || scene.scenario_epoch !== state.frame.scenario_epoch;
        const definition = await api("/scene");
        if (rendererFailed) return;
        if (definition.scenario_epoch !== state.frame.scenario_epoch || definition.tuning_revision !== state.frame.tuning_revision) {
          setTimeout(poll, 30);
          return;
        }
        scene = definition;
        if (changedScenario) {
          keys.clear();
          previousPose = undefined;
          shownPose = undefined;
          rebuildStaticWorld(scene);
          voiceSendContext();  // another site: the assistant should know
        }
        if (!tuningState || tuningState.scenario_epoch !== scene.scenario_epoch || tuningState.revision !== scene.tuning_revision) await refreshTuning();
      }
      snapshot = state;
      if (state.frame.frame_id !== previousFrameId) {
        previousFrameId = state.frame.frame_id;
        previousFrameAt = performance.now();
      } else if (performance.now() - previousFrameAt > 1500) {
        throw new Error("Radar frames have stopped advancing");
      }
      previousPose = shownPose || platformPose(state.frame);
      poseReceivedAt = performance.now();
      updateMeshes();
      updateInstruments();
      connected = true;
      renderInspection();
      $("connection").textContent = `LIVE / ${state.frame.frame_rate_hz ?? scene.radar.frame_rate_hz} HZ`;
      $("connection").classList.add("live");
      $("error").hidden = true;
      await api("/truck-control", { ...controls(), scenario_epoch: scene.scenario_epoch });
    }
  } catch (error) {
    showError(`Simulator connection error: ${error.message}. Reconnecting...`);
  }
  setTimeout(poll, 80);
}

// Rear camera inset. The main renderer draws the rear view into a corner of
// its own canvas, that corner is copied to the inset's 2D canvas, and the
// forward view is then drawn over it - one WebGL context, no duplicated
// textures. The image is not mirrored, so labels stay readable.
function renderRearView(eye, truckYaw, fullWidth, fullHeight) {
  const width = Math.min(fullWidth, rearCanvas.clientWidth);
  const height = Math.min(fullHeight, rearCanvas.clientHeight);
  if (!width || !height) return;
  const ratio = renderer.getPixelRatio();
  const pixelWidth = Math.floor(width * ratio), pixelHeight = Math.floor(height * ratio);
  if (rearCanvas.width !== pixelWidth || rearCanvas.height !== pixelHeight) {
    rearCanvas.width = pixelWidth;
    rearCanvas.height = pixelHeight;
  }
  const backward = new THREE.Vector3(Math.sin(truckYaw), 0, Math.cos(truckYaw));
  rearCamera.aspect = width / height;
  rearCamera.updateProjectionMatrix();
  rearCamera.position.copy(eye).addScaledVector(backward, 6.5);  // tail of the truck
  rearCamera.position.y -= 1;
  rearCamera.rotation.set(-0.3, truckYaw + Math.PI, 0);
  reverseLight.position.copy(rearCamera.position);
  reverseLight.target.position.copy(rearCamera.position).addScaledVector(backward, 25);
  reverseLight.target.position.y -= 5;
  renderer.setViewport(0, 0, width, height);
  renderer.setScissor(0, 0, width, height);
  renderer.setScissorTest(true);
  renderer.render(world, rearCamera);
  rearContext.drawImage(canvas, 0, canvas.height - pixelHeight, pixelWidth, pixelHeight,
                        0, 0, pixelWidth, pixelHeight);
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, fullWidth, fullHeight);
  renderer.shadowMap.autoUpdate = false;  // shadows were just rendered for this frame
}

function render(now) {
  if (rendererFailed) return;
  const width = canvas.clientWidth || 1;
  const height = canvas.clientHeight || 1;
  renderer.getSize(renderSize);
  if (renderSize.x !== width || renderSize.y !== height) {
    renderer.setSize(width, height, false);
    worldCamera.aspect = width / height;
    worldCamera.updateProjectionMatrix();
  }
  if (snapshot && scene && snapshot.frame.scenario_epoch === scene.scenario_epoch) {
    const pose = platformPose(snapshot.frame);
    const old = previousPose || pose;
    const fraction = Math.min(1, (now - poseReceivedAt) / 100);
    const yawDelta = ((pose.yaw_deg - old.yaw_deg + 540) % 360) - 180;
    shownPose = {
      position_m: pose.position_m.map((value, i) => old.position_m[i] + (value - old.position_m[i]) * fraction),
      yaw_deg: old.yaw_deg + yawDelta * fraction,
    };
    const truckYaw = shownPose.yaw_deg * Math.PI / 180;
    const eye = toScene(...shownPose.position_m);
    worldCamera.position.copy(eye);
    worldCamera.rotation.set(lookPitch, truckYaw + lookYaw, 0);
    // The sun and its shadow frustum follow the truck so shadows stay crisp.
    sunLight.position.copy(eye).addScaledVector(SUN_DIRECTION, 500);
    sunLight.target.position.copy(eye);
    if (headlights.visible) {
      const forward = new THREE.Vector3(-Math.sin(truckYaw), 0, -Math.cos(truckYaw));
      headlights.position.copy(eye).addScaledVector(forward, 1.5);
      headlights.position.y -= 1.2;
      headlights.target.position.copy(eye).addScaledVector(forward, 45);
      headlights.target.position.y -= 4;
      fogGlow.position.copy(eye).addScaledVector(forward, 16);
      fogGlow.position.y -= 2.2;
    }
    updateHudPath(now);
    updateAimFootprint(now);
    updateHudLabels();
    // Rear camera while the truck is backing up (held briefly after it stops).
    const [vx, vy] = pose.velocity_mps ?? [0, 0];
    if (vx * Math.cos(truckYaw) + vy * Math.sin(truckYaw) < -0.3) rearVisibleUntil = now + 1200;
    const reversing = now < rearVisibleUntil;
    if ($("rear-view").hidden === reversing) {
      $("rear-view").hidden = !reversing;
      pathReadoutAt = 0;  // refresh the distance readouts at once
    }
    // The distance comes from the radar map, so it needs the HUD switched on.
    const hudOn = Boolean(hudRoot && hudRoot.visible);
    if (reversing && $("rear-hazard").hidden === hudOn) $("rear-hazard").hidden = !hudOn;
    reverseLight.intensity = reversing && headlights.visible ? 150 : 0;
    if (reversing) renderRearView(eye, truckYaw, width, height);
  } else if (!$("rear-view").hidden) {
    $("rear-view").hidden = true;
  }
  renderer.render(world, worldCamera);
  renderer.shadowMap.autoUpdate = true;
  requestAnimationFrame(render);
}

const movementKeys = new Set(["KeyW", "KeyS", "KeyA", "KeyD", "KeyQ", "KeyE", "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, select, textarea")) return;
  if (movementKeys.has(event.code)) { event.preventDefault(); keys.add(event.code); }
});
document.addEventListener("keyup", (event) => {
  if (movementKeys.has(event.code)) { event.preventDefault(); keys.delete(event.code); }
});
window.addEventListener("blur", releaseControls);
document.addEventListener("visibilitychange", () => { if (document.hidden) releaseControls(); });
window.addEventListener("pagehide", () => {
  if (scene) fetch("/truck-control", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario_epoch: scene.scenario_epoch, forward: 0, left: 0, turn: 0 }),
    keepalive: true,
  }).catch((error) => console.error("Brake command failed on page close", error));
});
canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  dragging = true;
  canvas.setPointerCapture(event.pointerId);
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
});
canvas.addEventListener("pointerup", () => { dragging = false; });
canvas.addEventListener("pointercancel", () => { dragging = false; });
canvas.addEventListener("pointermove", (event) => {
  if (!dragging) return;
  lookYaw = Math.max(-1.5, Math.min(1.5, lookYaw - event.movementX * 0.003));
  lookPitch = Math.max(-0.5, Math.min(0.35, lookPitch - event.movementY * 0.003));
});
$("scenario").addEventListener("change", (event) => {
  switchScene(event.target.value);
  event.target.blur();
});
// ---------- RADAR HUD overlay ------------------------------------------------
// Perception, not truth: the pipeline's learned terrain contours, hazard
// regions and significant tracks (SSE from the viewer server on port 9002)
// drawn into the cabin world as a hologram-style AR layer. Materials are
// fog-exempt - radar does not attenuate in fog, which is the whole point -
// but depth-test against the real world so berms still occlude (honest AR).
// Geometry semantics are shared with the contour map via radar_overlay.js.
const HUD_CELL_TINTS = {  // category -> [r, g, b] accent for the cell fill
  3: [0.95, 0.30, 0.12], 4: [0.95, 0.78, 0.10],
  5: [1.00, 0.18, 0.45], 6: [1.00, 0.55, 0.10],
};
const HUD_LABELS = { 3: ["WALL", "#ff9a76"], 4: ["EDGE", "#ffe066"],
                     5: ["OBSTACLE", "#ff6fa5"], 6: ["PIT", "#ffb55e"] };
const HUD_CLASS_COLORS = { human: 0xffd166, machine: 0x4cc9f0 };
const HUD_YOUNG_CELL_S = 3.0;  // cells younger than this render neutral "mapping..."
const HUD_UNWATCHED_S = 3.0;   // no return for this long: remembered, not watched now
const HUD_MIN_CONFIDENCE = 0.5;  // tracks below this fused confidence stay off the glass
let hudRoot = null;
let hudTerrainGroup = null;
let hudTrackGroup = null;
let hudSource = null;
let hudSignature = null;
let hudGrid = null;      // last terrain grid: lets the track filter check map age
let hudCellSize = 4;
let hudStreamOpen = false;
let hudTerrainAt = -Infinity;  // performance.now() of the last terrain snapshot
let hudShownTracks = [];       // tracks currently drawn on the glass: [{x, y, label}]

function hudNote(text) {
  $("hud-note").textContent = text;
}

function ensureHudRoot() {
  if (hudRoot || !world) return;
  hudRoot = new THREE.Group();
  hudTerrainGroup = new THREE.Group();
  hudTrackGroup = new THREE.Group();
  hudRoot.add(hudTerrainGroup, hudTrackGroup);
  world.add(hudRoot);
}

function disposeHudGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    if (!child.isSprite) {
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }
  }
}

// Tiny cached text sprites for HUD labels (shared materials; never disposed).
const hudSpriteCache = new Map();
function hudTextSprite(text, colorCss, heightM) {
  const key = `${colorCss}|${text}`;
  let entry = hudSpriteCache.get(key);
  if (!entry) {
    const font = "bold 44px 'Segoe UI', system-ui, sans-serif";
    const probe = document.createElement("canvas").getContext("2d");
    probe.font = font;
    const canvasEl = document.createElement("canvas");
    canvasEl.width = Math.ceil(probe.measureText(text).width) + 22;
    canvasEl.height = 64;
    const ctx = canvasEl.getContext("2d");
    ctx.font = font;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 7;
    ctx.strokeStyle = "rgba(0, 10, 6, 0.9)";
    ctx.strokeText(text, 11, 32);
    ctx.fillStyle = colorCss;
    ctx.fillText(text, 11, 32);
    entry = { material: new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(canvasEl), transparent: true,
      depthTest: false, fog: false,
    }), aspect: canvasEl.width / canvasEl.height };
    if (hudSpriteCache.size > 200) {
      const oldest = hudSpriteCache.keys().next().value;
      const evicted = hudSpriteCache.get(oldest);
      evicted.material.map.dispose();
      evicted.material.dispose();
      hudSpriteCache.delete(oldest);
    }
    hudSpriteCache.set(key, entry);
  }
  const sprite = new THREE.Sprite(entry.material);
  sprite.scale.set(entry.aspect * heightM, heightM, 1);
  sprite.userData = { text, height: heightM, aspect: entry.aspect, minPixels: 0 };
  sprite.renderOrder = 12;
  return sprite;
}

// Labels are sized in metres so distance reads naturally, but capped on
// screen: one beside the truck would otherwise fill the windshield.
const HUD_LABEL_MAX_PX = 30;
function updateHudLabels() {
  if (!hudRoot || !hudRoot.visible) return;
  const pixelsPerRadian = (canvas.clientHeight || 1) / (worldCamera.fov * Math.PI / 180);
  for (const group of [hudTerrainGroup, hudTrackGroup]) {
    for (const child of group.children) {
      if (!child.isSprite) continue;
      const distance = child.position.distanceTo(worldCamera.position);
      const { height, aspect, minPixels } = child.userData;
      const shown = Math.max(minPixels * distance / pixelsPerRadian,
                             Math.min(height, HUD_LABEL_MAX_PX * distance / pixelsPerRadian));
      child.scale.set(aspect * shown, shown, 1);
    }
  }
}

function hudUnwatched(seen) {
  return seen !== null && seen !== undefined && seen > HUD_UNWATCHED_S;
}

function hudTerrainSignature(message) {
  let sum = 0;
  message.cells.forEach(([x, y, z, category], index) => {
    sum += x * 31 + y * 17 + z * 7 + category * 101;
    // A cell maturing past the "still mapping" age must trigger a rebuild too.
    const age = message.age_s?.[index];
    if (age !== null && age !== undefined && age < HUD_YOUNG_CELL_S) sum += 1009;
    if (hudUnwatched(message.seen_s?.[index])) sum += 2003;
  });
  return `${message.cells.length}:${sum.toFixed(1)}`;
}

function rebuildHudTerrain(message) {
  ensureHudRoot();
  if (!hudTerrainGroup) return;
  hudTerrainAt = performance.now();
  const signature = hudTerrainSignature(message);
  if (signature === hudSignature) return;
  hudSignature = signature;
  disposeHudGroup(hudTerrainGroup);
  if (!message.cells.length) return;
  const cell = message.cell_m;
  const { grid, zMin, zSpan } = buildGrid(message.cells, cell, message.age_s, message.seen_s);
  hudGrid = grid;
  hudCellSize = cell;
  let mapped = 0, watched = 0;
  const cellWatched = [];  // per grid entry, in drape order
  for (const entry of grid.values()) {
    const live = !hudUnwatched(entry.seen);
    cellWatched.push(live);
    if (entry.synthetic) continue;
    mapped += 1;
    if (live) watched += 1;
  }
  $("hud-coverage").textContent = message.seen_s && mapped
    ? `WATCHING NOW ${Math.round(100 * watched / mapped)}% OF MAPPED GROUND` : "";
  // Hologram fill: category accents on hazards, faint elevation-graded green
  // elsewhere; cells the map met less than HUD_YOUNG_CELL_S ago stay neutral
  // ("still mapping") so frontier churn never flashes hazard colors. Ground
  // no radar has returned from for HUD_UNWATCHED_S fades back - remembered,
  // not watched now - with hazards fading less than plain ground.
  const { positions, colors, worldTriangles } = drapeCells(grid, cell,
    (entry, cornerZ) => {
      if (entry.synthetic) return [0.10, 0.14, 0.16, 1];
      const faded = hudUnwatched(entry.seen);
      if (entry.age !== null && entry.age !== undefined && entry.age < HUD_YOUNG_CELL_S) {
        return [0.16, 0.20, 0.24, faded ? 0.3 : 1];
      }
      const tint = HUD_CELL_TINTS[entry.category];
      if (tint) return [...tint, faded ? 0.55 : 1];
      const shade = 0.25 + 0.5 * (cornerZ - zMin) / zSpan;
      return [0.03 * shade, 0.55 * shade, 0.28 * shade, faded ? 0.3 : 1];
    });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 4));
  const fillMaterial = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.38,
    side: THREE.DoubleSide, depthWrite: false, fog: false,
  });
  fillMaterial.toneMapped = false;
  const fill = new THREE.Mesh(geometry, fillMaterial);
  fill.renderOrder = 6;
  fill.frustumCulled = false;
  hudTerrainGroup.add(fill);
  // Contour lines punch through the fog - the actual HUD reading surface.
  // Drawn fainter over ground that is remembered but not watched right now.
  const liveTriangles = [], fadedTriangles = [];
  worldTriangles.forEach((triangle, index) => {
    (cellWatched[index >> 1] ? liveTriangles : fadedTriangles).push(triangle);
  });
  for (const [triangles, strength] of [[liveTriangles, 1], [fadedTriangles, 0.3]]) {
    const { minor, major } = contourSegments(triangles, zMin);
    for (const [segments, color, opacity, order] of
         [[minor, 0x18e38b, 0.40, 7], [major, 0x86ffd0, 0.95, 8]]) {
      if (!segments.length) continue;
      const lineGeometry = new THREE.BufferGeometry();
      lineGeometry.setAttribute("position",
        new THREE.BufferAttribute(new Float32Array(segments), 3));
      const material = new THREE.LineBasicMaterial({
        color, transparent: true, opacity: opacity * strength, depthWrite: false, fog: false,
      });
      material.toneMapped = false;
      const lines = new THREE.LineSegments(lineGeometry, material);
      lines.renderOrder = order;
      lines.frustumCulled = false;
      hudTerrainGroup.add(lines);
    }
  }
  for (const region of hazardRegions(grid, cell)) {
    let [text, color] = HUD_LABELS[region.category];
    if (region.category === 6 && region.depth !== null) {
      text = `PIT ${region.depth.toFixed(1)} m`;
    }
    const sprite = hudTextSprite(text, color, 3.2);
    sprite.position.copy(toScene(region.centerX, region.centerY, region.topZ + 4));
    hudTerrainGroup.add(sprite);
  }
}

// A track stands on "frontier" ground when the map met the cell under it
// less than HUD_YOUNG_CELL_S ago (or has never seen it): exactly where the
// warm-up burst lives, because the residual fails open on unlearned ground.
function onFrontierGround(track) {
  if (!hudGrid) return true;
  const i = Math.round(track.position_m[0] / hudCellSize - 0.5);
  const j = Math.round(track.position_m[1] / hudCellSize - 0.5);
  const entry = hudGrid.get(`${i},${j}`);
  if (!entry || entry.synthetic) return true;
  return entry.age !== null && entry.age !== undefined && entry.age < HUD_YOUNG_CELL_S;
}

// One physical object often yields several tracks (a haul truck's returns
// split into a few clusters). Same-class markers this close draw as one.
const HUD_MERGE_M = { machine: 9, human: 1.5 };

function rebuildHudTracks(tracks) {
  ensureHudRoot();
  if (!hudTrackGroup) return;
  disposeHudGroup(hudTrackGroup);
  hudShownTracks = [];
  const drawn = [];
  // Best evidence first, so the marker kept for an object is its strongest.
  const ordered = [...tracks].sort((a, b) =>
    Number(Boolean(b.gait_confirmed)) - Number(Boolean(a.gait_confirmed))
    || (b.class_confidence ?? 0) - (a.class_confidence ?? 0));
  for (const track of ordered) {
    if (track.significant === false) continue;  // alarm policy: no HUD spam
    // Windshield policy, stricter than the map viewer. First: a fused label
    // of clutter/ghost IS the pipeline saying "not an object" - such tracks
    // never draw on the glass, whatever they do (9002 still shows them).
    if (track.class === "clutter" || track.class === "ghost") continue;
    // Below 50% fused confidence the label is barely better than a guess -
    // keep it off the windshield until the temporal fusion firms it up
    // (typically 1-2 windows for a real object). Gait confirmation is direct
    // physical evidence of a person and bypasses the confidence bar.
    if (!track.gait_confirmed
        && (track.class_confidence ?? 0) < HUD_MIN_CONFIDENCE) continue;
    // The terrain layer already shows static rocks/walls/structures as
    // hazard cells, so track markers are reserved for LIVING things -
    // people, machines, and real movers on ground the map actually knows
    // (fresh-ground movers are the approach-frontier burst).
    const vital = track.gait_confirmed
      || track.class === "human" || track.class === "machine";
    if (!vital) {
      if (!(track.speed_mps >= 0.7)) continue;   // static: terrain cells cover it
      if (onFrontierGround(track)) continue;     // warm-up artifact, not an object
    }
    // Every eligible track still counts for the path warning; only the
    // drawing is merged.
    const [x, y] = track.position_m;
    hudShownTracks.push({ x, y, label: (track.class ?? "track").toUpperCase() });
    const reach = HUD_MERGE_M[track.class] ?? 3;
    if (drawn.some(other => other.class === track.class
                            && Math.hypot(other.x - x, other.y - y) <= reach)) continue;
    drawn.push({ class: track.class, x, y });
    const color = HUD_CLASS_COLORS[track.class] ?? 0xd8e2ec;
    const material = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: 0.9, fog: false, wireframe: true,
    });
    material.toneMapped = false;
    const marker = new THREE.Mesh(new THREE.OctahedronGeometry(1.1), material);
    marker.position.copy(toScene(...track.position_m)).add(new THREE.Vector3(0, 1.4, 0));
    marker.renderOrder = 9;
    hudTrackGroup.add(marker);
    const text = track.class
      ? `${track.class.toUpperCase()} ${Math.round((track.class_confidence ?? 0) * 100)}%`
      : "TRACK";
    const label = hudTextSprite(text, "#d7fbe8", 1.7);
    label.userData.minPixels = 12;  // a person far off must stay readable
    label.renderOrder = 13;         // never hidden behind a terrain label
    label.position.copy(marker.position).add(new THREE.Vector3(0, 2.4, 0));
    hudTrackGroup.add(label);
  }
}

// ---------- HUD path lines ----------------------------------------------------
// Two lines marking where the truck's own width will sweep, predicted from
// ego motion alone (speed and yaw rate): a straight corridor, or an arc while
// steering. Drawn on the glass (no depth test) so fog and berms never hide
// them, draped over the radar-perceived ground where the map knows it. They
// turn amber from the first hazard under the truck's width: a mapped wall,
// obstacle or pit cell, the place where the mapped ground falls away, or a
// drawn track in the corridor.
const PATH_SAMPLES = 40;
const PATH_HALF_WIDTH_M = 2.6;   // side radars sit 2.5 m off the centreline
const PATH_START_M = 5;          // first ground visible past the bonnet
const PATH_REACH_M = 25;         // the danger zone: how far ahead the path is drawn and checked
const PATH_DASH_SPACING_M = 6;
const PATH_DASH_LENGTH_M = 2;
const PATH_MAX_DASHES = 12;
const PATH_MAP_STALE_MS = 5000;
// A drop-off on the path, by the same rules as JARVIS's path scan
// (radar_situation.py, ViewBuilder): a fall in the mapped ground of at least
// PATH_DROP_MIN_M, and - unless it is next to a lip - at least PATH_DROP_GRADE
// steep; or mapped ground that ends on a lip for PATH_UNMAPPED_GAP_M. The
// truck's sides are followed PATH_EDGE_MARGIN_M wider than the truck is.
const PATH_DROP_MIN_M = 1.5;
const PATH_DROP_GRADE = 0.5;
const PATH_UNMAPPED_GAP_M = 6;
const PATH_EDGE_MARGIN_M = 1;
const PATH_QUADS = 2 * (2 * (PATH_SAMPLES - 1) + PATH_MAX_DASHES);  // halo + core layers
let hudPath = null;
let pathOpacity = 1;             // the "Distance line opacity" slider
let pathCurvature = 0;
let pathOdometer = 0;
let pathLastPosition = null;
let pathLastAt = 0;
let pathCab = null;              // {epoch, height}: cab height above the wheels
let pathReadoutAt = 0;

function ensureHudPath() {
  if (hudPath) return;
  const positions = new Float32Array(PATH_QUADS * 18);
  const colors = new Float32Array(PATH_QUADS * 24);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 4));
  const material = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, depthTest: false, depthWrite: false,
    fog: false, side: THREE.DoubleSide,
  });
  material.toneMapped = false;
  material.opacity = pathOpacity;  // scales the per-vertex alpha of the lines
  const mesh = new THREE.Mesh(geometry, material);
  mesh.renderOrder = 10;
  mesh.frustumCulled = false;
  hudRoot.add(mesh);
  hudPath = { mesh, positions, colors, vertices: 0 };
}

$("path-opacity").addEventListener("input", (event) => {
  pathOpacity = Number(event.currentTarget.value) / 100;
  $("path-opacity-value").textContent = `${event.currentTarget.value}%`;
  if (hudPath) hudPath.mesh.material.opacity = pathOpacity;
});
// Released: give the keyboard back to driving.
$("path-opacity").addEventListener("change", (event) => event.currentTarget.blur());

function hudMapLive(now) {
  return hudStreamOpen && Boolean(hudGrid) && now - hudTerrainAt < PATH_MAP_STALE_MS;
}

// Radar-perceived ground height (same corner draping as the contour mesh),
// or null where the map holds no cell.
function perceivedHeight(x, y) {
  const i = Math.floor(x / hudCellSize), j = Math.floor(y / hudCellSize);
  if (!hudGrid.has(`${i},${j}`)) return null;
  const fx = x / hudCellSize - i, fy = y / hudCellSize - j;
  const near = cornerHeight(hudGrid, i, j) * (1 - fy) + cornerHeight(hudGrid, i, j + 1) * fy;
  const far = cornerHeight(hudGrid, i + 1, j) * (1 - fy) + cornerHeight(hudGrid, i + 1, j + 1) * fy;
  return near * (1 - fx) + far * fx;
}

// The mapped cell under (x, y) as the path check needs it. Cells the map is
// only interpolating across a gap count as unmapped; cells still inside the
// "mapping" age have no settled class or height yet, exactly as they stay
// neutral in the terrain tint.
function pathCell(x, y) {
  const key = `${Math.floor(x / hudCellSize)},${Math.floor(y / hudCellSize)}`;
  const entry = hudGrid.get(key);
  const mapped = Boolean(entry) && !entry.synthetic;
  const settled = mapped && !(entry.age !== null && entry.age !== undefined && entry.age < HUD_YOUNG_CELL_S);
  return { key, mapped, settled, z: settled ? entry.z : null, category: settled ? entry.category : 0 };
}

// What the truck meets along the path: {distance from the cab, label} of the
// first terrain hazard within `reach`, or null. samples: [{distance, x, y, nx,
// ny}, ...]; they may run on beyond `reach` - nothing out there is named, it
// only settles what a lip within reach is.
//
// A cell the map calls an EDGE is the lip: flat ground at the truck's level
// with a fall next to it - and that fall may just as well lie beside the path,
// as along a haul road that runs down the side of a pit. A lip is no hazard on
// the path by itself. The drop-off is where the ground under the truck really
// falls, so lines along its path are followed each on its own - a face going
// down, lower ground, or mapped ground that ends on a lip: its left side,
// centre and right side, and one more just outside each side. A side that runs
// along the very rim of a lip is as good as over it: the cells are metres
// wide, and of ground that falls away the radar sees only the top. For the
// same reason a drop after a lip is counted from the near side of that lip
// cell: the fall may begin anywhere within it.
function pathTerrainHazard(samples, reach) {
  let hazard = null, drop = null, level = null, last = 0;
  const outer = PATH_HALF_WIDTH_M + PATH_EDGE_MARGIN_M;
  const lines = [-outer, -PATH_HALF_WIDTH_M, 0, PATH_HALF_WIDTH_M, outer].map(lateral => (
    { lateral, outside: Math.abs(lateral) > PATH_HALF_WIDTH_M, high: null, gap: null, cell: null, from: 0 }));
  const dropAt = (high, distance) => {
    const at = high?.lip ? high.from : distance;
    if (at <= reach + 1e-6 && (drop === null || at < drop)) drop = at;
  };
  for (const { distance, x, y, nx, ny } of samples) {
    const inside = distance <= reach + 1e-6;
    const grounds = [];
    last = distance;
    for (const line of lines) {
      const cell = pathCell(x + line.lateral * nx, y + line.lateral * ny);
      if (cell.key !== line.cell) { line.cell = cell.key; line.from = distance; }
      const within = inside && !line.outside;  // under the truck's own width, within reach
      // What the cell is to a truck coming from ground at `level`: the flat
      // top of a raised block is a wall to it, and a "wall" lying below it is
      // the face going down from a rim - the drop itself.
      let kind = { 3: "WALL", 4: "LIP", 5: "OBSTACLE", 6: "PIT" }[cell.category] ?? null;
      if (kind === "LIP" && level !== null && cell.z - level >= PATH_DROP_MIN_M) kind = "WALL";
      else if (kind === "WALL" && level !== null && level - cell.z >= PATH_DROP_MIN_M) kind = "FACE";
      const high = line.high;  // this line's last ground: where, how high, a lip?
      if (kind === "WALL" || kind === "OBSTACLE") {
        // They stand above the ground around them: stepping down from one is not a drop-off.
        if (within) hazard ??= { distance, label: kind };
        line.gap = null;
        continue;
      }
      if (!cell.settled) {
        if (cell.mapped) line.gap = null;
        else if (high?.lip) {
          // No returns from beyond a lip: the face below it lies in the radar's shadow.
          line.gap ??= distance;
          if (distance - line.gap >= PATH_UNMAPPED_GAP_M) dropAt(high, distance);
        }
        continue;
      }
      line.gap = null;
      if (within) grounds.push(cell.z);
      if (kind === "PIT") {
        if (within) hazard ??= { distance, label: kind };  // a pit says so itself
        continue;                                          // (and is no level to follow)
      }
      if (kind === "FACE") dropAt(high, distance);
      else if (high) {
        // Placed half a cell back: the fall lies somewhere between the two cells.
        const run = Math.max(distance - high.at, hudCellSize);
        const fall = high.lip ? PATH_DROP_MIN_M : Math.max(PATH_DROP_MIN_M, PATH_DROP_GRADE * run);
        if (high.z - cell.z >= fall) dropAt(high, high.at - hudCellSize / 2);
      }
      // The line follows the ground the truck can roll to: down, but not up a
      // step no truck climbs - stepping back down from that is no drop-off.
      if (!high || cell.z - high.z < PATH_DROP_MIN_M) {
        line.high = { at: distance, z: cell.z, lip: kind === "LIP", from: line.from };
      }
    }
    if (grounds.length) {
      const low = Math.min(...grounds);
      if (level === null || low - level < PATH_DROP_MIN_M) level = low;
    }
  }
  // A line whose mapped ground ends on a lip and stays unmapped to the end of
  // what was followed, for a cell's length or more.
  for (const line of lines) {
    if (line.gap !== null && last - line.gap >= hudCellSize) dropAt(line.high, line.gap);
  }
  if (drop !== null && (!hazard || drop < hazard.distance)) hazard = { distance: drop, label: HUD_LABELS[4][0] };
  return hazard;
}

function updateHudPath(now) {
  if (!hudRoot || !hudRoot.visible) return;
  ensureHudPath();
  const pose = platformPose(snapshot.frame);
  const [x0, y0, z0] = shownPose.position_m;
  const yaw = shownPose.yaw_deg * Math.PI / 180;
  const [vx, vy] = pose.velocity_mps ?? [0, 0];
  const speed = vx * Math.cos(yaw) + vy * Math.sin(yaw);  // signed along the heading
  const moving = Math.abs(speed) > 0.5;
  const direction = moving && speed < 0 ? -1 : 1;
  const dt = Math.min(0.1, Math.max(0, (now - pathLastAt) / 1000));
  pathLastAt = now;
  const blend = Math.min(1, dt / Math.max(0.02, cabinConfig.path_smoothing_s));  // ease so steering input bends the path smoothly
  const curvature = moving ? clampAim((pose.yaw_rate_radps ?? 0) / speed, 0.15) : 0;
  pathCurvature += (curvature - pathCurvature) * blend;
  if (pathLastPosition) {
    pathOdometer += (x0 - pathLastPosition[0]) * Math.cos(yaw) + (y0 - pathLastPosition[1]) * Math.sin(yaw);
  }
  pathLastPosition = [x0, y0];
  // The cab rides a fixed height above the wheels (a vehicle constant), so
  // the ground under the truck is known without consulting any map.
  if (!pathCab || pathCab.epoch !== scene.scenario_epoch) {
    const [px, py, pz] = pose.position_m;
    pathCab = { epoch: scene.scenario_epoch,
                height: scene.ground ? pz - groundHeight(scene.ground, px, py) : pz };
  }
  const live = hudMapLive(now);
  const pathAt = (distance) => {
    const s = direction * distance, k = pathCurvature;
    const heading = yaw + k * s;
    const straight = Math.abs(k) < 1e-4;
    return {
      x: x0 + (straight ? s * Math.cos(yaw) : (Math.sin(heading) - Math.sin(yaw)) / k),
      y: y0 + (straight ? s * Math.sin(yaw) : (Math.cos(yaw) - Math.cos(heading)) / k),
      nx: -Math.sin(heading), ny: Math.cos(heading),
    };
  };
  // Follow a turn only so far round (path_max_turn_deg): nobody holds the
  // wheel through a quarter circle, and a longer arc swings the lines far
  // to the side, over ground the truck is not going to.
  const reach = Math.min(PATH_REACH_M, Math.max(PATH_START_M + 2,
    cabinConfig.path_max_turn_deg * Math.PI / 180 / Math.max(Math.abs(pathCurvature), 1e-6)));
  const step = (reach - PATH_START_M) / (PATH_SAMPLES - 1);
  const samples = [];
  let height = z0 - pathCab.height;
  for (let i = 0; i < PATH_SAMPLES; i++) {
    const distance = PATH_START_M + i * step;
    const point = pathAt(distance);
    const mapped = live ? perceivedHeight(point.x, point.y) : null;
    // Follow the mapped ground, but never steeper than 35% so one noisy
    // cell (or a wall top) cannot spike the line.
    if (mapped !== null) height += clampAim(mapped - height, 0.35 * step);
    samples.push({ ...point, distance, z: height });
  }
  let hazard = null;
  if (live) {
    // Whether the ground falls beyond a lip near the end of the drawn path
    // shows only past that end: the check looks that much further (not round
    // a turn, though - that is ground the truck is not going to).
    const further = [];
    if (reach >= PATH_REACH_M) {
      for (let i = 0; i < Math.ceil((PATH_UNMAPPED_GAP_M + hudCellSize) / step); i++) {
        const distance = PATH_START_M + (PATH_SAMPLES + i) * step;
        further.push({ ...pathAt(distance), distance });
      }
    }
    hazard = pathTerrainHazard(samples.concat(further), reach);
  }
  if (live) {
    for (const track of hudShownTracks) {
      const hit = samples.find(sample =>
        Math.hypot(track.x - sample.x, track.y - sample.y) <= PATH_HALF_WIDTH_M + 1);
      if (hit && (!hazard || hit.distance < hazard.distance)) {
        hazard = { distance: hit.distance, label: track.label };
      }
    }
  }
  const heightAt = (distance) => {
    const position = Math.max(0, Math.min(PATH_SAMPLES - 1.001, (distance - PATH_START_M) / step));
    const index = Math.floor(position);
    return samples[index].z + (samples[index + 1].z - samples[index].z) * (position - index);
  };
  const { positions, colors } = hudPath;
  let vertex = 0;
  const put = (point, lateral, distance, rgb, alpha) => {
    positions[vertex * 3] = -(point.y + lateral * point.ny);
    positions[vertex * 3 + 1] = (point.z ?? heightAt(distance)) + 0.25;
    positions[vertex * 3 + 2] = -(point.x + lateral * point.nx);
    colors.set(rgb, vertex * 4);
    // Fade in past the bonnet and out toward the far end.
    colors[vertex * 4 + 3] = alpha * Math.min(1, (distance - PATH_START_M) / 3 + 0.3)
      * (1 - 0.8 * ((distance - PATH_START_M) / (reach - PATH_START_M)) ** 2);
    vertex += 1;
  };
  const quad = (a, aDistance, b, bDistance, centre, halfA, halfB, rgbA, rgbB, alpha) => {
    put(a, centre - halfA, aDistance, rgbA, alpha);
    put(a, centre + halfA, aDistance, rgbA, alpha);
    put(b, centre + halfB, bDistance, rgbB, alpha);
    put(a, centre - halfA, aDistance, rgbA, alpha);
    put(b, centre + halfB, bDistance, rgbB, alpha);
    put(b, centre - halfB, bDistance, rgbB, alpha);
  };
  const tint = (distance) => !hazard || distance < hazard.distance - 2 ? [0.94, 1, 0.97]
    : distance < hazard.distance + 4 ? [1, 0.66, 0.2] : [1, 0.33, 0.16];
  const widen = (distance) => 1 + distance / 30;  // keep the far end readable
  const phase = ((direction * pathOdometer) % PATH_DASH_SPACING_M + PATH_DASH_SPACING_M) % PATH_DASH_SPACING_M;
  // Dark halo first, bright core over it: readable on bright fog and at night.
  for (const [half, alpha, dark] of [[0.2, 0.32, true], [0.11, 0.95, false]]) {
    for (const side of [-1, 1]) {
      for (let i = 0; i < PATH_SAMPLES - 1; i++) {
        const a = samples[i], b = samples[i + 1];
        quad(a, a.distance, b, b.distance, side * PATH_HALF_WIDTH_M,
             half * widen(a.distance), half * widen(b.distance),
             dark ? [0, 0.06, 0.05] : tint(a.distance), dark ? [0, 0.06, 0.05] : tint(b.distance), alpha);
      }
    }
    // Centre dashes are anchored to the ground, so they flow past as the truck moves.
    for (let n = 0; n < PATH_MAX_DASHES; n++) {
      const from = PATH_START_M - phase + n * PATH_DASH_SPACING_M;
      const to = from + PATH_DASH_LENGTH_M;
      if (from < PATH_START_M || to > reach) continue;
      quad(pathAt(from), from, pathAt(to), to, 0, half * 0.8 * widen(from), half * 0.8 * widen(to),
           dark ? [0, 0.06, 0.05] : tint(from), dark ? [0, 0.06, 0.05] : tint(to), alpha * 0.8);
    }
  }
  hudPath.mesh.geometry.setDrawRange(0, vertex);
  hudPath.mesh.geometry.attributes.position.needsUpdate = true;
  hudPath.mesh.geometry.attributes.color.needsUpdate = true;
  if (now - pathReadoutAt > 200) {
    pathReadoutAt = now;
    // Reported as clearance from the truck's body, not from the cab: when
    // backing up the tail is several metres nearer the hazard than the driver.
    const clearance = hazard ? Math.max(0, Math.round(hazard.distance - truckEnd(direction))) : null;
    const none = live ? "NO MAPPED HAZARD" : "NO LIVE MAP";
    $("hud-hazard").textContent = hazard ? clearance : "--";
    $("hud-hazard-label").textContent = hazard
      ? `m · ${hazard.label} ${direction < 0 ? "BEHIND" : "ON PATH"}` : none;
    $("hud-hazard").parentElement.classList.toggle("warn", Boolean(hazard));
    // The rear camera carries the same reading while the path runs backward;
    // it keeps its last value for the moment the view lingers after stopping.
    if (direction < 0) {
      $("rear-hazard-distance").textContent = hazard ? `${clearance} m` : "--";
      $("rear-hazard-label").textContent = hazard ? `${hazard.label} BEHIND` : none;
      $("rear-hazard").classList.toggle("warn", Boolean(hazard));
    }
  }
}

// Distance from the cab reference to the truck's front or rear end, taken
// from its foremost and rearmost radar mounts.
function truckEnd(direction) {
  const offsets = (tuningState?.sensors ?? []).map(sensor => sensor.offset_m?.[0] ?? 0);
  if (!offsets.length) return 0;
  return Math.max(0, direction < 0 ? -Math.min(...offsets) : Math.max(...offsets));
}

// ---------- HUD radar-aim footprint -------------------------------------------
// Where the selected radar's field of view meets the ground, from its mount
// and aim alone (geometry: where the beam points, not what it detected; the
// ground is taken as level at the truck's wheels). It follows the knob live,
// so turning it shows at once which ground gains and loses coverage.
const AIM_FOOTPRINT_STEPS = 24;
let aimFootprint = null;
let aimShownAt = -Infinity;  // performance.now() of the last aim change or radar selection

function ensureAimFootprint() {
  if (aimFootprint) return;
  const make = (Material, Shape, vertices, opacity) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(vertices * 3), 3));
    const material = new Material({
      transparent: true, opacity, depthTest: false, depthWrite: false, fog: false,
      side: THREE.DoubleSide,
    });
    material.toneMapped = false;
    const object = new Shape(geometry, material);
    object.renderOrder = 9;
    object.frustumCulled = false;
    hudRoot.add(object);
    return object;
  };
  aimFootprint = {
    fill: make(THREE.MeshBasicMaterial, THREE.Mesh, AIM_FOOTPRINT_STEPS * 6, 0.3),
    edge: make(THREE.LineBasicMaterial, THREE.LineLoop, (AIM_FOOTPRINT_STEPS + 1) * 2, 0.95),
  };
}

function updateAimFootprint(now) {
  if (!hudRoot || !hudRoot.visible) return;
  ensureAimFootprint();
  const sensor = inspectionSensor();
  const axis = sensor && inspectionAxis(sensor.radar_id);
  // Shown while a radar is being aimed (knob or joystick) and for a few
  // seconds after, then it fades away - also when the radar stays off its
  // starting angle: the aim panel and the tilt readout keep saying that.
  const aiming = Boolean(knobDrag) || frontTiltPush() !== 0;
  const left = aiming ? Infinity : cabinConfig.aim_footprint_s * 1000 - (now - aimShownAt);
  const visible = Boolean(sensor) && Boolean(pathCab) && connected && left > 0;
  aimFootprint.fill.visible = aimFootprint.edge.visible = visible;
  if (!visible) return;
  const [x0, y0, z0] = shownPose.position_m;
  const truckYaw = shownPose.yaw_deg * Math.PI / 180;
  const [forwardOffset, leftOffset, upOffset] = sensor.offset_m ?? [0, 0, 0];
  const sx = x0 + Math.cos(truckYaw) * forwardOffset - Math.sin(truckYaw) * leftOffset;
  const sy = y0 + Math.sin(truckYaw) * forwardOffset + Math.cos(truckYaw) * leftOffset;
  const groundZ = z0 - pathCab.height;
  const height = z0 + upOffset - groundZ;
  const yaw = truckYaw + (axis === "yaw_deg" ? shownAim(sensor, axis) : sensor.yaw_deg) * Math.PI / 180;
  const pitch = (axis === "pitch_deg" ? shownAim(sensor, axis) : sensor.pitch_deg) * Math.PI / 180;
  const halfH = Math.min(Math.PI, sensor.horizontal_fov_deg * Math.PI / 360);
  const halfV = sensor.vertical_fov_deg * Math.PI / 360;
  const live = hudMapLive(now);
  // Ground point reached by the sensor-frame ray (azimuth, elevation), or the
  // point under it at maximum range when the ray never comes down.
  const reach = (azimuth, elevation) => {
    const x = Math.cos(elevation) * Math.cos(azimuth);
    const y = Math.cos(elevation) * Math.sin(azimuth);
    const forward = Math.cos(pitch) * x - Math.sin(pitch) * Math.sin(elevation);
    const up = Math.sin(pitch) * x + Math.cos(pitch) * Math.sin(elevation);
    const range = up < -1e-6 ? Math.min(sensor.max_range_m, height / -up) : sensor.max_range_m;
    const px = sx + range * (Math.cos(yaw) * forward - Math.sin(yaw) * y);
    const py = sy + range * (Math.sin(yaw) * forward + Math.cos(yaw) * y);
    return [-py, ((live ? perceivedHeight(px, py) : null) ?? groundZ) + 0.3, -px];
  };
  const near = [], far = [];
  for (let k = 0; k <= AIM_FOOTPRINT_STEPS; k++) {
    const azimuth = -halfH + 2 * halfH * k / AIM_FOOTPRINT_STEPS;
    // Far edge: the ray that meets the ground exactly at maximum range, unless
    // the top of the field of view already comes down nearer than that.
    const a = Math.sin(pitch) * Math.cos(azimuth), b = Math.cos(pitch);
    const grazing = Math.asin(clampAim(-height / sensor.max_range_m / Math.hypot(a, b), 1)) - Math.atan2(a, b);
    near.push(reach(azimuth, -halfV));
    far.push(reach(azimuth, clampAim(grazing, halfV)));
  }
  const fill = aimFootprint.fill.geometry.attributes.position;
  const edge = aimFootprint.edge.geometry.attributes.position;
  for (let k = 0; k < AIM_FOOTPRINT_STEPS; k++) {
    [near[k], near[k + 1], far[k + 1], near[k], far[k + 1], far[k]]
      .forEach((point, index) => fill.array.set(point, (k * 6 + index) * 3));
  }
  near.forEach((point, k) => edge.array.set(point, k * 3));
  far.forEach((point, k) => edge.array.set(point, (2 * AIM_FOOTPRINT_STEPS + 1 - k) * 3));
  fill.needsUpdate = true;
  edge.needsUpdate = true;
  // One saturated HUD colour for every radar: the pale per-sensor colours
  // read as haze against bright fog.
  const strength = Math.min(1, left / 1000);  // fades out over its last second
  aimFootprint.fill.material.color.setRGB(0.1, 0.92, 1);
  aimFootprint.fill.material.opacity = 0.24 * strength;
  aimFootprint.edge.material.color.setRGB(0.55, 1, 1);
  aimFootprint.edge.material.opacity = strength;
}

function setHudStream(open, status) {
  hudStreamOpen = open;
  $("hud-status").textContent = status;
  $("hud-status").classList.toggle("live", open);
  if (!open) $("hud-coverage").textContent = "";
}

// The pipeline viewer normally serves on 9002; "?pipeline=<port>" points the
// cabin at another instance (e.g. a second simulator/pipeline pair).
function pipelinePort() {
  const requested = Number(new URLSearchParams(location.search).get("pipeline"));
  return Number.isInteger(requested) && requested > 0 && requested < 65536 ? requested : 9002;
}

function pipelineOrigin() {
  return `${location.protocol}//${location.hostname}:${pipelinePort()}`;
}

function setRadarHud(enabled) {
  $("hud-glass").hidden = !enabled;
  $("radar-inspection").hidden = !enabled;
  if (!enabled) {
    if (hudSource) { hudSource.close(); hudSource = null; }
    hudStreamOpen = false;
    if (hudRoot) hudRoot.visible = false;
    hudNote("Perceived contours & tracks from the pipeline (9002) — radar sees "
            + "through fog; the overlay shows what it believes, not ground truth.");
    return;
  }
  ensureHudRoot();
  if (hudRoot) hudRoot.visible = true;
  aimShownAt = performance.now();  // show where the selected radar is pointing
  hudSignature = null;  // force a rebuild from the next terrain message
  if (hudSource) return;
  const port = pipelinePort();
  hudNote(`Radar HUD: connecting to the pipeline on port ${port}…`);
  setHudStream(false, "PIPELINE CONNECTING");
  hudSource = new EventSource(`${pipelineOrigin()}/events`);
  hudSource.onopen = () => {
    hudNote("Radar HUD: live — contours and tracks are the pipeline's PERCEPTION, not ground truth.");
    setHudStream(true, "PIPELINE LIVE");
  };
  hudSource.onerror = () => {
    hudNote(`Radar HUD: pipeline not reachable on ${port} (start scheduler.py) — retrying…`);
    setHudStream(false, "PIPELINE OFFLINE · MAP STALE");
  };
  hudSource.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "terrain") rebuildHudTerrain(message);
    else if (message.type === "tracks") rebuildHudTracks(message.tracks);
  };
}

$("radar-hud").addEventListener("change", (event) => setRadarHud(event.currentTarget.checked));

// ---------- Voice assistant ---------------------------------------------------
// The pipeline (scheduler.py --assistant) decides what to say; this page shows
// it, speaks it with the browser's own voice, and sends the operator's speech.
//   in : GET  /voice/messages?after=<id>  every message newer than the last
//        one seen here, so a slow or reconnecting page misses nothing.
//   out: POST /voice/audio  16 kHz mono PCM in numbered chunks. A chunk leaves
//        the outbox only once the pipeline acknowledged it; until then it is
//        resent, so operator speech survives a hiccup or a busy recogniser.
const VOICE_RANK = { critical: 3, warning: 2, caution: 1, info: 0 };
// How long after it was raised a message may still start being spoken; then it
// is old news. (A hazard announcement: alert_max_age_s of cabin_config.json.)
const VOICE_SPEAK_FOR_MS = { guide: 4000, status: 15000, answer: 45000 };
const VOICE_TAP_MS = 350;          // a press shorter than this latches the microphone open
const VOICE_OUTBOX_LIMIT = 1200;   // 5 minutes of unsent speech
const VOICE_WORKLET = `
class VoiceTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.position = 0; this.sum = 0; this.count = 0;
    this.out = new Int16Array(4000);  // 250 ms per chunk
    this.filled = 0;
    this.talk = null;
    this.port.onmessage = (event) => {
      if (this.talk !== null && event.data.talk !== this.talk) this.flush(true);
      this.talk = event.data.talk;
    };
  }
  flush(last) {
    this.port.postMessage({ talk: this.talk, last, pcm: this.out.slice(0, this.filled) });
    this.filled = 0; this.position = 0; this.sum = 0; this.count = 0;
  }
  process(inputs) {
    const input = inputs[0][0];
    if (!input || this.talk === null) return true;
    for (let i = 0; i < input.length; i++) {
      // Average down to 16 kHz (the averaging doubles as the anti-alias filter).
      this.sum += input[i]; this.count += 1; this.position += 1;
      if (this.position >= this.ratio) {
        this.position -= this.ratio;
        this.out[this.filled++] = Math.max(-1, Math.min(1, this.sum / this.count)) * 32767;
        this.sum = 0; this.count = 0;
        if (this.filled === this.out.length) this.flush(false);
      }
    }
    return true;
  }
}
registerProcessor("voice-tap", VoiceTap);`;
const voice = {
  enabled: false, generation: 0, boot: null, after: 0, revision: null, state: null, offline: null,
  joining: true, queue: [], speaking: null, saidTimer: 0, partial: "",
  mic: null, micError: null, talks: 0, talking: false, want: false, held: false, latched: false,
  ignoreUp: false, downAt: 0, operatorSpokeAt: 0,
  handsFree: false, quietUntil: 0,
  lastHeard: 0,                    // id of the latest thing the pipeline recognised from the operator
  echoLevel: 0, bargeHold: null,   // the assistant's own loudness in the microphone; a chunk awaiting the next
  outbox: [], sending: false, sendTalk: null, sendSession: null, sendSeq: 0,
};
const VOICE_BARGE_WARMUP_MS = 750;  // the start of each sentence only teaches how loud the assistant is

const pause = (ms) => new Promise(resolve => setTimeout(resolve, ms));

// Tell the assistant something (settings, cabin conditions, "hello"). Failures
// are not fatal: everything is sent again when the pipeline (re)appears.
function voicePost(path, body) {
  return fetch(`${pipelineOrigin()}/voice/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body), signal: AbortSignal.timeout(5000),
  }).catch(() => null);
}

// What only the cab knows: fog and darkness (the view toggles), the site and
// what each radar can see. The assistant takes it into account when it speaks.
function voiceSendContext() {
  if (!voice.enabled) return;
  voicePost("context", {
    fog: $("fog").checked, night: $("night").checked, site: scene?.name,
    radars: (scene?.radars ?? []).map(radar => ({
      radar_id: radar.radar_id, horizontal_fov_deg: radar.horizontal_fov_deg,
      max_range_m: radar.max_range_m })),
  });
}

function voiceShowStatus() {
  const state = voice.state;
  const name = (state?.name ?? "JARVIS").toUpperCase();
  const talkLeft = state?.talk_until ? Math.ceil(state.talk_until - Date.now() / 1000) : 0;
  let text;
  if (voice.offline) text = `${name} OFFLINE · ${voice.offline}`;
  else if (!state) text = "CONNECTING";
  else if (voice.micError) text = `MICROPHONE UNAVAILABLE · ${voice.micError}`;
  else if (state.transcribing || state.backlog_s > 0) text = `TRANSCRIBING${state.backlog_s > 20 ? ` · ${Math.round(state.backlog_s)} s WAITING` : ""}`;
  else if (state.thinking || state.questions_waiting > 0) text = "THINKING";
  else if (state.speech === "loading") text = "SPEECH MODEL LOADING";
  else if (state.speech !== "ready") text = "NO SPEECH RECOGNITION";
  else if (voice.handsFree && !voice.talking) text = "HANDS-FREE · OPENING MICROPHONE";
  else if (voice.handsFree) text = talkLeft > 0 ? `IN CONVERSATION · ${talkLeft} s · “BYE ${name}” TO END` : `HANDS-FREE · SAY “HEY ${name}”`;
  else if (voice.talking) text = voice.latched ? "LISTENING · MIC OPEN, TAP TO CLOSE" : "LISTENING";
  // A STOP that still stands: driving at that hazard again is announced at once.
  else if (state.alert?.length) text = `STOP ALERT STANDS · ${state.alert.join(" + ").toUpperCase()}`;
  else text = "READY · HOLD V TO TALK";
  // Guiding past something: the distances are being called out ("stop guiding" ends it).
  if (state?.guiding && !voice.offline) text = `GUIDING ${state.guiding === "behind" ? "REAR" : "FRONT"} · ${text}`;
  if (!voice.offline && state && !state.llm) text += " · OLLAMA NOT REACHABLE";
  if (voice.outbox.length > 8 && !voice.offline) text += ` · SENDING ${Math.round(voice.outbox.length / 4)} s`;
  $("voice-status").textContent = text;
  $("voice-status").classList.toggle("offline", Boolean(voice.offline || voice.micError));
  $("voice-talk").setAttribute("aria-pressed", String(voice.talking));
  $("voice-talk").querySelector("span").textContent = voice.handsFree ? "MIC OPEN"
    : voice.talking ? (voice.latched ? "MIC OPEN" : "LISTENING") : "HOLD V";
  voiceShowAlertLevel();
}

// The two alert-level buttons on the windshield switch the pipeline's own
// `announce` setting (the one on the pipeline page): CAUTION = hazards are
// announced from where they enter the danger zone, CRITICAL = only when the
// truck has to stop. They show while JARVIS announces by itself.
function voiceShowAlertLevel() {
  const state = voice.state;
  const announcing = voice.enabled
    && (!voice.handsFree || (state?.hands_free_announce ?? "none") === "all");
  $("alert-levels").hidden = !announcing;
  for (const button of $("alert-levels").querySelectorAll("button")) {
    // ("warning", settable on the pipeline page, lies between the two: it shows as CAUTION.)
    const pressed = Boolean(state?.announce)
      && (button.dataset.level === "critical") === (state.announce === "critical");
    button.setAttribute("aria-pressed", String(pressed));
    button.disabled = !state || Boolean(voice.offline);
  }
}

for (const button of $("alert-levels").querySelectorAll("button")) {
  button.addEventListener("click", async (event) => {
    if (event.detail > 0) button.blur();  // keep the keyboard on driving
    const response = await voicePost("config", { announce: button.dataset.level });
    if (response?.ok && voice.state) {
      voice.state.announce = button.dataset.level;
      voiceShowAlertLevel();
    }
  });
}

// The caption line opens for what was just said or heard and closes again a
// few seconds later (never while it is still being spoken), leaving a small chip.
function voiceWake() {
  $("voice-bar").classList.add("active");
  clearTimeout(voice.saidTimer);
  const rest = () => {
    if (voice.speaking || voice.queue.length) voice.saidTimer = setTimeout(rest, 3000);
    else $("voice-bar").classList.remove("active");
  };
  voice.saidTimer = setTimeout(rest, 10000);
}

function voiceShowSaid(text, priority) {
  const line = $("voice-said");
  line.textContent = text;
  line.className = `voice-said ${priority}`;
  voiceWake();
}

function voiceReceive(message, ageMs, backlog) {
  // What was already in the log when this page joined is history: only a
  // still-recent warning is worth showing (and saying); old questions and
  // their answers are not replayed.
  if (backlog && (message.kind === "heard" || message.kind === "answer" || ageMs > 15000)) return;
  // Hands-free only answers: nothing unprompted is shown or said, a STOP
  // included - unless the pipeline is set to let alerts through in that mode.
  if (voice.handsFree && message.kind === "hazard"
      && (voice.state?.hands_free_announce ?? "none") === "none") return;
  if (message.kind === "heard") {
    voice.lastHeard = Math.max(voice.lastHeard, message.id);
    // Long speech arrives in pieces; show them joined until the sentence ends.
    voice.partial = message.partial ? `${voice.partial} ${message.text}`.trim() : "";
    $("voice-heard").textContent = `YOU: ${message.partial ? `${voice.partial} …` : message.text}`;
    voiceWake();
    return;
  }
  voiceShowSaid(message.text, message.priority);
  if (!message.speak) return;
  const speakFor = message.kind === "hazard" ? cabinConfig.alert_max_age_s * 1000
    : VOICE_SPEAK_FOR_MS[message.kind] ?? 15000;
  const remaining = speakFor - ageMs;
  if (remaining <= 0) return;  // shown, but too old to be worth saying
  // A newer hazard (or distance call-out while guiding) describes the present;
  // older ones of its kind still waiting are dropped.
  if (message.kind === "hazard" || message.kind === "guide")
    voice.queue = voice.queue.filter(item => item.kind !== message.kind);
  voice.queue.push({ id: message.id, kind: message.kind, text: message.text,
                     rank: VOICE_RANK[message.priority] ?? 0, expires: performance.now() + remaining,
                     // the latest thing of the operator's this replies to
                     asked: message.reply_to?.length ? Math.max(...message.reply_to) : null });
  voiceSpeakNext();
}

// The operator speaks: whatever is being said stops - a STOP included - and
// what was waiting to be said is forgotten. The reply to what they say now is
// the next thing spoken. (An alert that still holds is announced again by the
// pipeline; its caption stays on screen meanwhile.)
function voiceInterrupt() {
  voice.queue = [];
  if (voice.speaking) voice.speaking.cut = true;
  voice.speaking = null;
  voice.quietUntil = 0;
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

function voiceSpeakNext() {
  if (!voice.enabled || !("speechSynthesis" in window)) return;
  const now = performance.now();
  // Old news goes, and so does an answer to something the operator has since
  // moved on from (they said more after it): only the fresh answer is spoken.
  voice.queue = voice.queue.filter(item => item.expires > now
                                           && !(item.asked !== null && item.asked < voice.lastHeard));
  // The browser can drop an utterance without telling us; do not wait forever.
  if (voice.speaking && !speechSynthesis.speaking && !speechSynthesis.pending
      && now - voice.speaking.startedAt > 1500) voice.speaking = null;
  if (!voice.queue.length) return;
  voice.queue.sort((a, b) => b.rank - a.rank || a.id - b.id);
  const next = voice.queue[0];
  if (voice.speaking) {
    // A critical warning cuts in on anything less serious. And the truck keeps
    // moving: a newer hazard announcement replaces the one still being spoken,
    // unless that one is more serious. Its turn comes when the cancel lands.
    const replaces = next.kind === "hazard" && voice.speaking.kind === "hazard"
      && next.id > voice.speaking.id && next.rank >= voice.speaking.rank;
    if ((next.rank === 3 && voice.speaking.rank < 3) || replaces) speechSynthesis.cancel();
    return;
  }
  // Answers and cautions wait while the operator is speaking; warnings do not
  // (unless alerts_wait_for_operator is set).
  // (Hands-free keeps the microphone open: there, only actual speech counts.)
  const operatorSpeaking = voice.talking
    && ((voice.held && !voice.handsFree) || now - voice.operatorSpokeAt < 900);
  if (operatorSpeaking && (next.rank < 2 || cabinConfig.alerts_wait_for_operator)) return;
  voice.queue.shift();
  const utterance = new SpeechSynthesisUtterance(next.text);
  utterance.lang = "en-US";
  utterance.rate = next.rank >= 2 ? 1.15 : 1.05;
  utterance.onstart = () => { next.audibleAt = performance.now(); };
  utterance.onend = utterance.onerror = () => {
    if (voice.speaking === next) voice.speaking = null;
    // Let the room go quiet before listening again - unless the operator cut
    // this short: then they are speaking right now.
    if (!next.cut) voice.quietUntil = performance.now() + 500;
    voiceSpeakNext();
  };
  next.startedAt = now;
  voice.speaking = next;
  speechSynthesis.speak(utterance);
}

async function voicePoll(generation) {
  while (voice.enabled && generation === voice.generation) {
    try {
      const query = new URLSearchParams({ after: voice.after, wait: 20 });
      if (voice.boot) query.set("boot", voice.boot);
      if (voice.revision !== null) query.set("rev", voice.revision);
      const response = await fetch(`${pipelineOrigin()}/voice/messages?${query}`,
                                   { cache: "no-store", signal: AbortSignal.timeout(30000) });
      const reply = await response.json();
      if (!response.ok) throw new Error(reply.error ?? `HTTP ${response.status}`);
      if (!voice.enabled || generation !== voice.generation) return;
      voice.offline = null;
      const backlog = voice.joining;  // first reply since the voice was switched on
      voice.joining = false;
      if (reply.boot !== voice.boot) {
        // A pipeline we have not talked to yet (first contact, or it restarted):
        // it needs the cabin's conditions and the hands-free setting again.
        voiceSendContext();
        voicePost("settings", { hands_free: voice.handsFree });
      }
      voice.boot = reply.boot;
      voice.revision = reply.revision;
      voice.state = reply.state;
      for (const message of reply.messages) voiceReceive(message, (reply.now - message.at) * 1000, backlog);
      voice.after = reply.latest;
      voiceShowStatus();
    } catch (error) {
      if (!voice.enabled || generation !== voice.generation) return;
      voice.offline = error instanceof TypeError ? `START scheduler.py --assistant (PORT ${pipelinePort()})` : error.message.toUpperCase();
      voiceShowStatus();
      await pause(2000);
    }
  }
}

async function voiceSendOutbox() {
  if (voice.sending) return;
  voice.sending = true;
  try {
    while (voice.enabled && voice.outbox.length) {
      const chunk = voice.outbox[0];
      if (chunk.talk !== voice.sendTalk) {
        voice.sendTalk = chunk.talk;
        voice.sendSession = crypto.randomUUID();
        voice.sendSeq = 0;
      }
      let status, reply;
      try {
        const response = await fetch(
          `${pipelineOrigin()}/voice/audio?session=${voice.sendSession}&seq=${voice.sendSeq}&final=${chunk.last ? 1 : 0}`,
          { method: "POST", headers: { "Content-Type": "application/octet-stream" },
            body: chunk.pcm, signal: AbortSignal.timeout(8000) });
        status = response.status;
        reply = await response.json();
      } catch (error) {
        await pause(700);   // pipeline unreachable: keep the chunk, try again
        continue;
      }
      if (status === 200) {
        voice.outbox.shift();
        voice.sendSeq += 1;
      } else if (status === 409) {
        // The pipeline does not know this talk (it restarted): send what is
        // still held here as a fresh session.
        voice.sendSession = crypto.randomUUID();
        voice.sendSeq = 0;
      } else if (status === 400) {
        voice.outbox.shift();  // malformed; resending cannot help
      } else {
        await pause(1000);     // busy (recogniser far behind) or assistant not running yet
      }
      voiceShowStatus();
    }
  } finally {
    voice.sending = false;
  }
}

function voiceLevel(pcm) {
  let energy = 0;
  for (const sample of pcm) energy += sample * sample;
  return pcm.length ? Math.sqrt(energy / pcm.length) : 0;
}

// With the microphone open (hands-free, or latched open) while the assistant
// talks: is this the operator speaking over it? The browser's echo canceller
// does not know the assistant's voice, so loudness has to tell: a chunk well
// above what the assistant itself has been putting into the microphone, twice
// in a row. -> "cut" (it is the operator), "wait" (maybe: see the next chunk)
// or "no".
function voiceBargeIn(level, last, now) {
  const speaking = voice.speaking, pending = voice.bargeHold;
  if (!speaking || voice.held || !(cabinConfig.barge_in_ratio > 0)) return "no";
  const loud = now - (speaking.audibleAt ?? speaking.startedAt) > VOICE_BARGE_WARMUP_MS
    && level > Math.max(cabinConfig.barge_in_level, cabinConfig.barge_in_ratio * voice.echoLevel);
  if (loud && pending) return "cut";
  if (loud && !last) return "wait";
  // The assistant's own voice: remember how loud it gets (fading slowly).
  voice.echoLevel = Math.max(level, pending?.level ?? 0, voice.echoLevel * 0.97);
  return "no";
}

function voiceCaptured(chunk) {
  if (!voice.enabled) return;
  const now = performance.now();
  const level = voiceLevel(chunk.pcm);
  const held = voice.bargeHold;
  const bargeIn = voiceBargeIn(level, chunk.last, now);
  voice.bargeHold = null;
  if (bargeIn === "wait") { voice.bargeHold = { ...chunk, level }; return; }
  if (bargeIn === "cut") voiceInterrupt();
  // Hands-free keeps the microphone open while the assistant talks: mute it
  // for that time, or the assistant would hear and answer itself.
  const muted = voice.handsFree && (voice.speaking || now < voice.quietUntil);
  for (const { talk, last, pcm, level: heard = level } of held ? [held, chunk] : [chunk]) {
    if (!muted && !voice.speaking && heard > 600) voice.operatorSpokeAt = now;
    if (voice.outbox.length >= VOICE_OUTBOX_LIMIT) {
      // Nothing has been accepted for five minutes; say so instead of piling up.
      voice.offline = "SPEECH NOT DELIVERED · MICROPHONE CLOSED";
      voiceTalkStop();
      return;
    }
    voice.outbox.push({ talk, last, pcm: muted ? new Int16Array(pcm.length) : pcm });
  }
  voiceSendOutbox();
}

async function voiceOpenMic() {
  if (voice.mic) return voice.mic;
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("OPEN THE CABIN ON localhost");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  let context;
  try { context = new AudioContext({ sampleRate: 16000 }); } catch { context = new AudioContext(); }
  const moduleUrl = URL.createObjectURL(new Blob([VOICE_WORKLET], { type: "text/javascript" }));
  try { await context.audioWorklet.addModule(moduleUrl); } finally { URL.revokeObjectURL(moduleUrl); }
  const tap = new AudioWorkletNode(context, "voice-tap");
  tap.port.onmessage = (event) => voiceCaptured(event.data);
  const silent = context.createGain();
  silent.gain.value = 0;  // keeps the tap running without playing the microphone back
  context.createMediaStreamSource(stream).connect(tap).connect(silent).connect(context.destination);
  voice.mic = { stream, context, tap };
  return voice.mic;
}

async function voiceTalkStart() {
  if (!voice.enabled) return;
  voice.want = true;
  // The operator is about to speak: stop talking - whatever it is - and forget
  // what was waiting; the answer to what they say now comes fresh.
  // (Hands-free opens the microphone by itself: that is nobody speaking yet.)
  if (!voice.handsFree) voiceInterrupt();
  try {
    const mic = await voiceOpenMic();
    await mic.context.resume();
    voice.micError = null;
    if (!voice.want || voice.talking) return;  // released while the permission prompt was up
    voice.talking = true;
    voice.talks += 1;
    mic.tap.port.postMessage({ talk: voice.talks });
  } catch (error) {
    voice.micError = (error.name === "NotAllowedError" ? "PERMISSION DENIED" : error.message).toUpperCase();
    voice.want = voice.held = voice.latched = false;
  }
  voiceShowStatus();
}

function voiceTalkStop() {
  voice.want = voice.held = voice.latched = false;
  if (voice.talking) {
    voice.talking = false;
    voice.mic.tap.port.postMessage({ talk: null });  // the tap flushes its last chunk
  }
  voiceShowStatus();
  voiceSpeakNext();
}

// Hold to talk; a short tap latches the microphone open until the next tap.
// (Hands-free holds the microphone open by itself: there the talk control
// only hushes the assistant, for when speaking over it is not picked up.)
function voiceTalkDown() {
  if (!voice.enabled || voice.held) return;
  if (voice.handsFree) { voiceInterrupt(); return; }
  if (voice.latched) { voice.ignoreUp = true; voiceTalkStop(); return; }
  voice.held = true;
  voice.downAt = performance.now();
  voiceTalkStart();
}

function voiceTalkUp() {
  if (voice.ignoreUp) { voice.ignoreUp = false; return; }
  if (!voice.held) return;
  voice.held = false;
  if (performance.now() - voice.downAt < VOICE_TAP_MS) { voice.latched = true; voiceShowStatus(); }
  else voiceTalkStop();
}

function setVoice(enabled) {
  voice.enabled = enabled;
  voice.generation += 1;
  $("voice-bar").hidden = !enabled;
  if (!enabled) {
    voiceTalkStop();
    voice.queue = []; voice.outbox = []; voice.speaking = null;
    voice.bargeHold = null; voice.echoLevel = 0;
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    if (voice.mic) {
      for (const track of voice.mic.stream.getTracks()) track.stop();
      voice.mic.context.close();
      voice.mic = null;
    }
    return;
  }
  voice.state = null; voice.offline = null; voice.micError = null; voice.joining = true;
  voice.boot = null;  // so the first reply sends the conditions and settings
  $("voice-said").textContent = ""; $("voice-heard").textContent = "";
  $("voice-bar").classList.remove("active");
  voiceShowStatus();
  if ("speechSynthesis" in window) {
    // Browsers only allow speech after a gesture: a silent utterance from the
    // click itself unlocks it. The greeting is the assistant's own.
    speechSynthesis.cancel();
    const unlock = new SpeechSynthesisUtterance(".");
    unlock.volume = 0;
    speechSynthesis.speak(unlock);
  } else {
    voice.micError = "THIS BROWSER CANNOT SPEAK · CAPTIONS ONLY";
  }
  voicePoll(voice.generation);
  if (voice.handsFree) { voice.latched = true; voiceTalkStart(); }
}

// Two separate modes, never both:
//   JARVIS      announces when the truck must stop, and answers while V is held
//   HEY JARVIS  hands-free: the microphone stays open, "Hey Jarvis" starts a
//               conversation (it closes after a silence or on "Bye Jarvis"),
//               and the assistant only answers - nothing is said unprompted
//               (unless the pipeline's hands_free_announce setting allows it).
function setVoiceMode(mode) {  // "off" | "announce" | "hands-free"
  const wasEnabled = voice.enabled, wasHandsFree = voice.handsFree;
  voice.handsFree = mode === "hands-free";
  if ((mode !== "off") !== wasEnabled) {
    setVoice(mode !== "off");
  } else if (voice.enabled && voice.handsFree !== wasHandsFree) {
    voicePost("settings", { hands_free: voice.handsFree });
    // What was being said belongs to the mode that was left.
    voice.queue = [];
    if (voice.speaking) speechSynthesis.cancel();
    if (voice.handsFree) { voice.latched = true; voiceTalkStart(); } else voiceTalkStop();
  }
  // Switched to JARVIS mode: say hello. The pipeline decides whether it
  // greets (once per run by default); the mode goes along so the two never race.
  if (mode === "announce" && (!wasEnabled || wasHandsFree)) voicePost("hello", { hands_free: false });
  if (voice.enabled) voiceShowStatus();
}

let voiceModeSwitching = false;
function voiceModeChanged(event) {
  if (voiceModeSwitching) return;  // the other box being cleared below
  const box = event.currentTarget;
  const other = $(box.id === "voice" ? "hands-free" : "voice");
  if (box.checked && other.checked) {
    voiceModeSwitching = true;
    other.checked = false;
    other.dispatchEvent(new Event("change"));  // its quick button follows
    voiceModeSwitching = false;
  }
  setVoiceMode($("hands-free").checked ? "hands-free" : $("voice").checked ? "announce" : "off");
}

for (const id of ["voice", "hands-free"]) {
  $(id).addEventListener("change", voiceModeChanged);
  $(id).addEventListener("click", (event) => { if (event.detail > 0) event.currentTarget.blur(); });
}
for (const id of ["fog", "night"]) $(id).addEventListener("change", voiceSendContext);

$("voice-talk").addEventListener("pointerdown", (event) => {
  event.preventDefault();  // keep the keyboard focus on driving
  event.currentTarget.setPointerCapture(event.pointerId);
  voiceTalkDown();
});
for (const type of ["pointerup", "pointercancel"]) $("voice-talk").addEventListener(type, voiceTalkUp);
document.addEventListener("keydown", (event) => {
  if (event.code !== "KeyV" || event.repeat || event.target.matches("input, select, textarea")) return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  event.preventDefault();
  voiceTalkDown();
});
document.addEventListener("keyup", (event) => { if (event.code === "KeyV") voiceTalkUp(); });
// Held talk ends when the window loses the key; a latched microphone stays open.
// (Not while the microphone permission prompt itself is what took the focus.)
window.addEventListener("blur", () => { if (voice.held && voice.mic) voiceTalkStop(); });
setInterval(() => { if (voice.enabled) voiceSpeakNext(); }, 300);
setInterval(() => { if (voice.enabled && voice.handsFree) voiceShowStatus(); }, 1000);  // conversation countdown

// Quick toggles on the windshield mirror the scene-panel checkboxes, so
// either control switches the same setting and both always agree.
for (const button of document.querySelectorAll(".quick-toggles button")) {
  const checkbox = $(button.dataset.toggles);
  const show = () => {
    button.setAttribute("aria-pressed", String(checkbox.checked));
    button.querySelector("span").textContent = checkbox.checked ? "ON" : "OFF";
  };
  checkbox.addEventListener("change", show);
  button.addEventListener("click", (event) => {
    checkbox.checked = !checkbox.checked;
    checkbox.dispatchEvent(new Event("change"));
    if (event.detail > 0) button.blur();  // keep the keyboard on driving
  });
  show();
}

$("mining").addEventListener("click", () => switchScene("mining"));
$("restart").addEventListener("click", () => { if (scene) switchScene(scene.name); });
$("look-forward").addEventListener("click", () => { lookYaw = 0; lookPitch = -0.055; });
// The scene panel is a drawer so the windshield stays clean (collapsed by default).
function setSitePanel(open) {
  $("site-card").classList.toggle("open", open);
  $("site-toggle").textContent = open ? "✕" : "☰";
  if (open) $("site-card").scrollTop = 0;
}
$("site-toggle").addEventListener("click", () => setSitePanel(!$("site-card").classList.contains("open")));
$("site-close").addEventListener("click", () => setSitePanel(false));
setSitePanel(false);
for (const id of ["fog", "night", "points", "sensor-colors"]) {
  $(id).addEventListener("change", updateVisibility);
  $(id).addEventListener("click", (event) => {
    if (event.detail > 0) event.currentTarget.blur();
  });
}
canvas.addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  rendererFailed = true;
  releaseControls();
  showError("3D graphics context lost. Reload this page to restore the view.");
});

async function start() {
  try {
    await loadCabinConfig();
    setFogVisibility(cabinConfig.fog_visibility_m, true);
    $("path-opacity").value = Math.round(cabinConfig.path_opacity * 100);
    $("path-opacity").dispatchEvent(new Event("input"));
    initialiseRenderer();
    updateVisibility();
    const available = await api("/scenarios");
    for (const name of available.scenarios) {
      const option = document.createElement("option");
      option.value = name; option.textContent = name;
      $("scenario").append(option);
    }
    $("mining").disabled = !available.scenarios.includes("mining");
    requestAnimationFrame(render);
    poll();
  } catch (error) {
    showError(`Cabin view could not start: ${error.message}`);
  }
}
start();
