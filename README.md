# Mining radar simulator

A detection-level POC: fixed or truck-mounted radars observe moving objects,
articulated workers and sampled terrain. It continuously streams multiple reflection points
per object as range, azimuth, elevation and radial velocity. NumPy vectorizes
measurement generation and orjson encodes the high-rate stream. Everything runs on
the project's own Python environment in `.venv`. To create it on another machine:
`python -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## What is in this folder

| Part | Files |
| --- | --- |
| Radar simulator and cabin view | `radar_simulator.py`, `scenarios\`, `web\index.html`, `web\app.js`, `web\style.css`, `web\cabin_config.json`, `web\textures\` |
| Receiving the stream | `Radar.py` (receiver, world coordinates), `stream_reader.py` (example consumer) |
| Processing pipeline | `scheduler.py` (assembles the stages), `ground_filter.py`, `terrain_map.py`, `clustering.py`, `tracker.py` with `micro_doppler.py`, `object_classifier.py` with `pointnet_classifier.py`, `tuning.py` (stage settings) |
| Pipeline viewer and its documentation page | `viz_server.py`, `web\clusters.html`, `web\clusters.js`, `web\radar_overlay.js`, `web\pipeline.html` |
| JARVIS, the voice assistant | `voice_assistant.py`, `radar_situation.py`, `speech_input.py`, `ollama_client.py`, `jarvis_config.json` |
| Training the classifier | `collect_dataset.py` (simulator runs that produce labelled samples), `dataset_logger.py`, `train_classifier.py`, `train_pointnet.py`, `datasets\`, `models\` |
| Other tools | `record_drive.py` (scripted drive for `--log-dataset`), `evaluate_accuracy.py` (detection rate against the simulator's truth), `real_data_player.py` (replays recorded mine radar data as the simulator's stream), `sim2real_scorecard.py` (grades the terrain map against lidar on those recordings) |
| Tests | `tests\test_radar_simulator.py` |
| Launcher | `start.ps1`, `requirements.txt` |

## Processing pipeline

The pipeline turns the radar stream into a terrain map, tracked objects and their
labels. Start the simulator and the pipeline in two terminals:

```powershell
.\.venv\Scripts\python.exe radar_simulator.py --scenario openpit
.\.venv\Scripts\python.exe scheduler.py --connect --classifier --assistant
```

`--connect` attaches to the simulator already running on 127.0.0.1:9000 (without it the
pipeline starts a simulator of its own in the same process), `--classifier` labels
clusters and tracks, and `--assistant` adds JARVIS. Open **http://localhost:9002/** for
the 3D viewer and **http://localhost:9002/pipeline** for the page that explains every
stage, gives what was measured and lets the stage settings be changed while the
pipeline runs. The cabin's radar HUD and JARVIS, both described below, show and speak
the same results.

## Mining-truck cabin view

```powershell
.\start.ps1 --scenario mining
```

Open **http://127.0.0.1:9001/** for the local 3D cabin view. The view uses native
WebGL; no CDN, npm install or internet connection is needed. Enable browser hardware
acceleration if WebGL is unavailable. If the simulator is already running an older
version, stop it in its own terminal with Ctrl+C and restart to load these changes.
Alternatively, leave it untouched and start this version on other ports:

```powershell
.\start.ps1 --scenario mining --stream-port 9100 --control-port 9101
```

Then open http://127.0.0.1:9101/ and connect your processing consumer to TCP port 9100.

Controls:

| Input | Action |
| --- | --- |
| W / S or up / down arrows | Forward / reverse |
| A / D, Q / E or left / right arrows | Steer left / right (slowly on the spot when standing) |
| Space | Brake while held |
| R / F (or the dashboard joystick) | Tilt both front radars up / down |
| C (or LEVEL) | Return both front radars to their starting tilt |
| Drag the windshield | Look around independently of truck heading |
| Centre view | Restore forward cabin view |

### Five synchronized mining radars

The `mining` scenario now emits **five separate JSON messages per tick** on the same
TCP connection. Other scenarios remain single-radar unless they define sensor mounts.

| `radar_id` | Offset `[x,y,z]` m | Relative yaw | Pitch | Maximum range |
| --- | --- | --- | --- | --- |
| `radar_front_top` | `[0,0,0]` | 0 deg | 0 deg | 150 m |
| `radar_front_bottom` | `[3.5,0,-3.2]` | 0 deg | -20 deg | 50 m |
| `radar_left` | `[-1,2.5,-1]` | +90 deg | 0 deg | 150 m |
| `radar_right` | `[-1,-2.5,-1]` | -90 deg | 0 deg | 150 m |
| `radar_rear` | `[-6,0,-1.5]` | 180 deg | 0 deg | 150 m |

Offsets use truck-local **x forward, y left, z up**, relative to the cabin/truck
reference pose (initially `[-30,0,4]` metres). Thus the bottom sensor starts at 0.8 m
above ground. Negative pitch points downward; the bottom sensor is intended for
ground/depression measurements, but this does not guarantee pothole/pit detection.
Front sensors have 60-degree vertical FOV; sides and rear have 80 degrees. All have
120-degree horizontal FOV with overlapping surround coverage.

The `openpit` scenario has the same five mounts with ranges and fields of view of its
own; they are set per sensor in `scenarios\openpit.json`.

At 20 Hz per radar, expect **100 JSON lines/second**, not 100 simulation ticks.
Messages from one tick share `frame_id`, `simulation_time_s`, `scenario_time_s`,
`scenario_epoch`, and `platform_pose`. Each has its own `radar_id`, `radar_pose`
and `detections`. `radar_ids` lists the sensors expected in that tick.

Group messages by **`(scenario_epoch, frame_id)`**, and require all listed IDs
before fusion. Do not deduplicate by frame ID alone: repeated IDs across different
radars are intentional. Reject duplicate sensor messages and discard/report
incomplete groups after a disconnect or timeout. Switching to a single-radar
scenario changes the expected list to `["radar_01"]`.

`radar_pose` contains the sensor's world position, world yaw, pitch and world
velocity at that timestamp. Mount offsets rotate with truck heading. Sensor
velocity includes `yaw_rate × rotated_mount_offset`, so turning in place can
produce nonzero Doppler at the side/rear/bottom sensors even when truck speed is zero.
`platform_pose` is the cabin/truck reference, not a per-sensor mounting position.

Edit `radar.sensors` in `scenarios\mining.json` to adjust mounts. Each sensor
supports `radar_id`, `offset_m`, `yaw_deg`, `pitch_deg`, range and FOV overrides.
Rate, noise and detection probability are inherited from the radar configuration.
Random measurement sequences are independently seeded by mount order and repeat
deterministically for a fixed scenario.

Receive the five streams:

```powershell
.\start.ps1 -Reader --port 9100
.\start.ps1 -Reader --port 9100 --raw
```

For processing-ready Cartesian world coordinates:

```powershell
.\start.ps1 -Reader --port 9100 --world
```

This preserves each raw radar message and adds `world_detections` with
`x_m`, `y_m`, `z_m`, and the original `radial_velocity_mps`. Raw spherical values
remain sensor-local. The radial speed is still the sensor-relative projection;
it is **not** a full world velocity vector or ego-motion-compensated object speed.
The reader's `world_coordinates(point, radar_pose)` helper is also importable.

The final processing view should reveal measured terrain and tracked objects
despite optical fog/night, using the same truck viewpoint. Expect a radar-derived
map/mesh and object tracks, not an exact recovery of simulator textures, colours,
decorative mountains or every surface. The processing pipeline (above) builds that
map, the tracks and their labels, and the cabin's radar HUD draws them.

### Mine roads, pits and walking workers

The mining road follows a winding polyline, with 8 m high rock walls on both
sides, hard-packed grey sections and brown muddy sections. **Road surfaces and
walls are actual radar reflectors**, not just decorations. Three local depressions
have extra 0.4-0.5 m radar sampling; the surrounding grid remains 4 m. The larger
terraced open pit is also retained. Free driving still has no collision physics.

Two workers have animated torsos, heads, arms and legs; a third worker stands still
as a comparison target. Each moving limb contributes its own analytic velocity
to the usual `radial_velocity_mps` measurement, combined with body motion and radar
ego-motion. Workers walk back and forth along bounded straight paths.

This supports experimenting with **detection-level gait/Doppler time series** after
clustering the human returns. It is not coherent I/Q, raw chirps, a micro-Doppler
spectrogram or a validated human-classification model. Limbs are simplified rigid
pendulums, not biomechanical joints; path reversals instantly change body heading.
Radar detections contain no object identities, classes or limb labels. Renderable
limb geometry is only in the separate scene/ground-truth APIs.

Mining enables a simplified material return model. Each detection additionally has
`rcs_rel`, the material gain itself, and `signal_strength_rel`, calculated from that
gain and the true range:

```text
strength = material_gain / (1 + (range_m / reference_range_m)^4)
```

Default gains: hard 1.0, mud 0.25, rock/walls 1.3, human 0.55, metal 1.5;
reference range 50 m, detection threshold 0.02. A return must have positive strength
at or above the threshold before the existing detection probability and measurement
noise are applied. Increasing the threshold removes weaker returns first. Fog and
night do not affect this model.

These are **relative heuristic strengths, not calibrated RCS or SNR**. Hard surfaces
are deliberately stronger than mud at equal range for the POC; real returns depend
on incidence angle, roughness, moisture and radar configuration. Those effects and
specular reflections are not simulated. Occlusion is: a surface hides what lies behind
it, so nothing is returned from behind a wall, a machine or a terrain crest
(`"occlusion": false` in a scenario's `radar` block switches that off). Multipath
ghosts are generated only where a scenario defines `multipath` mirror surfaces; none of
the included scenarios does. Do not interpret this as a physical ray-tracing simulator.
Legacy scenarios without `radar.return_model` keep their original four measurement
fields and probability/noise behavior. The raw reader preserves the added strength;
`--world` still adds only XYZ and radial velocity, with strength retained in the
original `detections`.

### Live radar tuning

Open **LIVE RADAR TUNING** in the cabin view. Choose all radars or one sensor,
edit values and press **Apply settings**. Only edited fields are applied, so changing
frame rate alone does not overwrite the bottom radar's shorter range. When all
radars are selected, initially displayed values come from the front sensor.

- Range and horizontal/vertical FOV.
- Detection probability, relative threshold and five material gains.
- Measurement-noise multiplier, applied to all four original noise standard deviations.
- Shared frame rate: 1-40 Hz via live tuning. Scene files retain their original rate range.

Noise, sensitivity and coverage are per-sensor; frame rate is always shared so
all five messages remain synchronized. Frame metadata includes configured
`frame_rate_hz` and `tuning_revision`. Motion/gait time, truck pose and RNG state
are preserved across tuning changes. Scene restart/switch restores initial tuning;
animation repeats retain tuning. Invalid or stale-epoch updates are rejected
atomically with a visible error. Settings are not saved back to scenario files.
High requested rates may exceed the scene's compute budget; the server logs
pacing warnings rather than dropping simulation steps.

The same controls are available through `GET /radar-tuning` and
`POST /radar-tuning`:

```powershell
$settings = Invoke-RestMethod 'http://127.0.0.1:9101/radar-tuning'
$body = @{
  scenario_epoch = $settings.scenario_epoch
  radar_id = 'all'
  frame_rate_hz = 20
  noise_scale = 0.5
  threshold_rel = 0.04
  material_strengths = @{ hard = 1.2; mud = 0.2 }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod 'http://127.0.0.1:9101/radar-tuning' `
  -Method Post -ContentType 'application/json' -Body $body
```

Omit fields to preserve their current values. `radar_id` defaults to `all`; use a
sensor ID such as `radar_front_bottom` to target one radar. Material tuning requires
a scenario with `radar.return_model`. Unknown fields, IDs and invalid values return
HTTP 400 without a partial update. Already queued TCP frames may contain the
previous revision; filter by revision if you need a strict tuning boundary.

### Fog, night and radar overlays

- **Radar HUD overlay** in the scene panel adds a head-up display to the normal
  cabin view: the dashboard, controls and viewpoint stay exactly as they are, and
  the pipeline's terrain contours and filtered tracks, a speed and path-hazard
  readout at the top of the glass, and the radar-aim panel are laid over it.
  It requires the separately running pipeline on port 9002; an offline indicator
  warns when the map is not live. To point the HUD at a pipeline on another port,
  open the cabin with `?pipeline=<port>`.
- The terrain map never forgets, so the HUD separates **ground being watched now**
  from ground only remembered: cells no radar has returned from for 3 s fade back
  (hazards fade less than plain ground), and "WATCHING NOW n% OF MAPPED GROUND" is
  shown under the pipeline status. Fading means "not currently observed", not
  "safe" or "gone".
- Terrain labels (WALL, EDGE, OBSTACLE, PIT with its depth) name connected hazard
  areas of the map; HUMAN/MACHINE labels are tracked objects with the classifier's
  confidence. Labels are capped in on-screen size, tracked-object labels draw over
  terrain labels, and same-class markers on one object (within 9 m for machines,
  1.5 m for people) draw as one. A patch of tall cells is only called OBSTACLE once
  its cells hold 150 height samples (`obstacle_min_samples`); before that
  it stays WALL, which is still shown and counted as a hazard.
- **What becomes an OBSTACLE, and what happens to its echoes.** A compact patch of
  cells that stands clear above what the radars see around it is an object, not
  terrain: a parked machine, a boulder, a container, a building. The ground it stands
  on is taken from the cells around it, because the radars usually see no ground
  under a machine. An obstacle no larger than a haul truck (it fits 16 m by 12 m)
  keeps its echoes: they go on to clustering and the classifier, so a parked machine
  is tracked and labelled MACHINE. A larger one (a building, a stockpile) is an
  obstacle on the map only: its echoes are filtered as before, so a person standing
  beside or inside such a patch is not removed with it. Measured on the open-pit scene, truck parked at the
  start: of the echoes of the haul truck parked 32 m away behind the road berm, 97%
  now reach the classifier (25% before), and it is labelled machine (before:
  structure). Limits: machines parked side by side closer than a cell (4 m) count as
  one large obstacle and stay on the map only; a machine in a cut whose roof is level
  with the ground beside it, or one parked against a face of its own height, is not
  told apart from that terrain.
- Two **path lines** show where the truck's own width will sweep, predicted from its
  speed and yaw rate only: 25 m straight ahead, or an arc while steering. The arc is
  followed only 45 degrees round the turn unless `path_max_turn_deg` says otherwise,
  so the lines do not swing far to the side during a long turn. They are drawn on the
  glass, so fog and terrain never hide them, and
  follow the radar-perceived ground where the map has a cell. The lines turn amber
  from the first hazard under the truck's width - a mapped wall, obstacle or pit cell,
  the place where the mapped ground falls away (EDGE), or a displayed track - and the
  distance to it is shown beside the speed. A cell the map labels EDGE does not by
  itself colour the lines: it is the lip, and the fall next to it may lie beside the
  path (see "A drop-off on the path" under JARVIS; the lines and JARVIS use the same
  rule). The distance is
  clearance from the truck's body (its foremost radar mount going forward, its
  rearmost when reversing), not from the cab. A cell first seen
  less than 3 s ago is not counted, matching the terrain tint. "No mapped hazard"
  means only that; it is not a clearance, and the HUD track filters can hide
  genuine hazards. The **Distance line opacity** slider in the scene panel (☰) fades
  these lines, down to hidden, when they cover too much of the view.
- A **joystick on the dashboard** (FRONT RADARS / TILT) tilts both front radars
  together. Push it up or down with the mouse, or hold **R** / **F**: the radars tilt
  at up to 20 degrees per second (`tilt_rate_deg_s`) while it is pushed, and stay where they are when it
  springs back. Both get the same change, up to 45 degrees either side of their
  starting angles, so a radar trimmed by itself with the aim knob keeps its
  difference. **LEVEL** (key **C**) returns both to their starting angles.
- **Radar aim** (shown with the HUD) is folded to a small chip at the bottom left of
  the windshield so it does not cover the view; click the chip to open or close it.
  It has a rotary knob for the selected radar: it
  tilts the front/rear sensors up to 45 degrees and swings the side sensors up to
  90 degrees either side of the angle this page first received for the scenario.
  Drag around the knob, use the mouse wheel over it, or focus it and use the arrow
  keys (Home returns to that starting angle, as does **Return**). The simulator
  applies the angle to generated frames; this is not physical motor control. Three
  things show the effect: the widget reports how many returns the selected radar
  delivered in its latest frame; a cyan footprint on the ground shows where its
  field of view now lands (geometry from mount and aim on level ground, not proof
  of detection) while the radar is being aimed and for `aim_footprint_s` (4 s unless
  `web/cabin_config.json` says otherwise) after, then it fades away - also when the radar stays
  off its starting angle, which the aim panel and the tilt readout keep showing;
  and within a few seconds the ground it stopped covering
  fades as described above. Objects only that radar could see lose their marker
  about 4 s after it turns away. The small diagram is a horizontal FOV schematic;
  it does not depict vertical coverage or occlusion. The terrain map can include
  older or interpolated data. This is a POC, not a safety system.
- **Dense fog** is on by default, with a visibility of 10 metres
  (`fog_visibility_m`). It thickens with distance the way real fog does: everything
  gets hazier the further away it is, with no clear zone and no curtain, and at the
  visibility distance 5 % of the contrast is left. The distance is counted from where
  the driver first sees the road over the dashboard, 7 m ahead of the eye
  (`fog_from_m`): the cab is 4 m above the road, so counted from the eye itself the
  windshield would be blank.
  The **Fog density** slider in the scene panel changes it while driving, from a
  visibility of 100 m (left) to 3 m (right); it starts at the value of
  `web/cabin_config.json`.
- **Night view** independently switches to a dark sky and low ambient lighting,
  with a limited-range headlight beam aligned with truck heading. Looking sideways
  does not turn the headlights. With fog on as well, distance dissolves into a dim
  grey murk and the headlights raise a pale haze ahead of the truck.
- While the truck is **reversing**, a rear camera view fills the bottom-right
  quarter of the screen (and for about a second after it stops). It looks back and
  slightly down from the tail of the truck, is not mirrored, carries the same HUD
  overlay, and has its own reversing light at night. With the HUD on it also shows
  the distance from the tail to the first mapped hazard on the reverse path; with
  the HUD off there is no radar map to measure against, so no distance is shown.
- **Show measured radar points** is off by default. It controls both the 3D point
  overlay and dashboard point display. When enabled, these diagnostic radar points
  remain visible through fog and darkness.
- Fog and night can be enabled together or switched off for a clear daylight view.
  These settings stay unchanged when you switch scenarios; reloading the page
  restores the defaults.

These are **visual-only** conditions. They do not change radar detection generation,
noise, range, truck controls or TCP output. This lets you demonstrate the poor
optical cabin view while independently consuming radar data for a later reconstructed
mine view. The cabin scene is simulator ground truth, **not** a radar reconstruction;
the radar's own picture is the HUD overlay described above. The POC does not model
physical weather-related radar attenuation.

Driving is by keyboard. **FOG**, **HUD**, **JARVIS** and **HEY JARVIS** buttons at the
top right of the windshield switch dense fog, the radar HUD, the voice assistant and
its hands-free mode on and off; they mirror the checkboxes in the scene panel.
While JARVIS announces by itself, two smaller buttons below them pick the alert level:
**CRITICAL** (only when the truck has to stop) and **CAUTION** (also hazards further
away in the danger zone). They set `announce` in `jarvis_config.json`, exactly as the
pipeline page does.
Horizontal speed is limited to 7 m/s (25.2 km/h); diagonal driving does not increase
speed. The truck has mass: holding **W** ramps the speed up at 1.5 m/s² (about 4.7 s to full
speed), and releasing the controls or steering the other way brakes at 2.5 m/s² (about
10 m from full speed) instead of stopping at once. Steering is kept gentle at every
speed: with the wheel at full lock the heading swings at no more than 12 degrees per
second (`TRUCK_MAX_YAW_RATE_DEG_S`), so the arc widens with speed, from 8 m at
creeping pace (`TRUCK_MIN_TURN_RADIUS_M`) to 33 m at full speed. Standing still with
**A** or **D** held, the truck turns slowly on the spot at 6 degrees per second
(`TRUCK_PIVOT_DEG_S`; 0 switches that off). These are constants at the top of
`radar_simulator.py`; restart the simulator after changing one. The steering wheel takes 1 s to
reach full lock and 0.4 s to straighten when released, so a short tap is a small
correction. In reverse the same wheel angle swings the heading the other way, as in
any vehicle.
The backend owns truck motion: controls move the radar in the **same simulation**
that supplies the TCP frames, rather than just moving a browser camera.

The mining scenario includes a winding hard/muddy road, side walls, local potholes,
a terraced open pit, machinery, ore piles, boulders, a barrier, an office and workers.
Ground geometry, pit heights and
object positions are shared with the detection simulation. Detailed machinery
shapes are visual approximations of the radar's box reflectors; distant mountains
are decorative and are not additional radar targets.

Truck height follows the configured ground plus its initial radar mounting height.
This is deliberately free-direction POC movement, not realistic truck steering,
collision, suspension or gravity physics; it can pass through objects and drive
over pit benches. It is not a driving-safety simulator.

The optional radar points and instrument display use all sensors' actual backend detections. The browser
samples `/view-frame` at roughly 10 Hz, renders at the display refresh rate and
interpolates the camera pose. TCP continues at the scenario's frame rate (normally
20 Hz). Ground/object Doppler uses **object velocity minus radar velocity**, including
the vertical component when following terrain.

Scenario changes reset the truck pose and brake it. Object-animation repeats reset
object motion but preserve the driven truck pose. Losing focus or releasing controls
brakes the truck; the server also auto-brakes after 0.5 seconds without a control
heartbeat. Use one browser as the driver: multiple controllers share the same truck
and the latest accepted command wins.

Additional local API endpoints:

- `GET /scene`: object sizes/kinds, terrain and all sensor mount configurations for the active epoch.
- `GET /view-frame`: synchronized `radars` messages and matching world-coordinate object truth;
  `frame` is the first sensor's message for compatibility with the original cabin viewer.
- `POST /truck-control`: `{"forward":1,"left":0,"turn":0,"scenario_epoch":1}`.
  Forward/left/turn are values from -1 to 1 in the truck-local frame. Include the
  current epoch from `/status` or `/scene`; stale-epoch commands are rejected.
- `GET /radar-tuning` and `POST /radar-tuning`: current settings and atomic live updates.

The view uses the existing loaded scenarios and offers a **Load mining site** button.
It never silently changes the scene on page load.

### JARVIS, the voice assistant

Optional. Start the pipeline with `--assistant`, then switch **JARVIS** on in the cabin
(quick toggle beside FOG and HUD, or the checkbox in the scene panel):

```powershell
.\.venv\Scripts\python.exe scheduler.py --connect --classifier --assistant
```

JARVIS is a local language model (Ollama) that is told what a radar co-pilot would
know. It words the alerts, the answers to open questions and the small talk itself;
verdicts and distances ("can I go?", "how much room?") are spoken straight from the
radar data, so they are exact and come at once:

- **The truck**: its size (taken from the outermost radar mounts), where each radar
  sits and how it is aimed (read from the radar frames, so a re-aimed radar is
  noticed), top speed, how fast it speeds up and brakes, and its stopping distance.
- **The conditions**: fog and darkness as set in the cabin, the site, the local time.
- **The situation of the moment**: the truck's speed, whether it is speeding up or
  slowing down, and the distance it needs to stop; the **danger zone** (the strip the
  truck would drive over in the next 40 m, ahead and behind) with every hazard in it,
  the time to reach each and whether the truck can still stop before it; where the
  mapped ground ends; tracked people and machines with distance, direction, motion and
  whether they stand on the path; the nearest wall, drop-off edge, pit and obstacle.

It speaks in two cases:

- **Critical events only, by default.** Rules decide *when*: a hazard on the truck's path
  that it can no longer stop comfortably before, or the end of the mapped ground or a fall
  in the mapped ground inside that range.
  The range is the ground the truck covers while the alert is worded and spoken
  (`alert_lead_s`, 2 s), the operator reacts (1.5 s) and the truck brakes, plus
  `alert_margin_m` (4 m). While the truck is speeding up, the speed it will have reached
  by then is what counts, so pulling away towards a hazard is announced early. At full
  speed (25 km/h) the range is 38 m, nearly the whole 40 m danger zone. Everything in the danger zone
  at that moment goes into **one** announcement ("Stop now, wall 15 metres ahead, and
  two more beyond it") instead of one each. Hazards the truck can still stop for are
  not announced unless `announce` is set to `warning` or `caution` (the **CAUTION**
  button in the cabin sets `caution`, the **CRITICAL** button `critical`). Such an
  announcement is worded by the model and is dropped if the model fails; only a STOP
  is said from the data alone.
- **At the side of the moving truck**, off its path, two things are announced at a
  fixed distance: an object (a person, machine or moving object) nearer than
  `side_alert_m` (3 m), and a drop-off edge nearer than `side_edge_alert_m` (3 m).
  Something the truck has already driven past is not announced. A STOP for something
  the truck is driving at never waits behind a side alert.
- **What the truck is driving at comes first.** An alert leads with the nearest hazard
  on the truck's path that is within warning distance (20 m or 7 s), not with whatever
  is nearest. A hazard beside the truck never takes its place: both go into the same
  STOP, the one ahead first - creeping along a drop-off towards a person gives "Stop.
  Person 7 metres ahead. Drop-off edge 2 metres to the left." The hazard beside the
  truck leads only when nothing on the path is that close. An alert that names two
  hazards is said straight from the radar's figures, not worded by the model.
  The drop-off at the side is looked for along the whole truck, from its tail to its
  bumper, outward from each flank, and its distance is to where the ground really
  falls below the level the truck stands on - also across the strip below a rim that
  the radar gets no returns from. A cell the map calls an "edge" is not that place: it
  is the flat lip, still ground to drive on, and the fall next to it may lie in another
  direction (measuring to the lip itself gave "0 metres" with the drop 6 m away).
  Beside a lip any real fall counts; elsewhere it has to be steep as well, so a ramp is
  not announced. What the map calls a "wall" is anything steep: standing on the truck's
  level it is a berm and ends the search (it stands in between); lying below it, it is
  the face of the drop. An "edge" on top of a bank or a raised block is a wall to the
  truck, at the side and on the path. Measured against the simulator's real ground at
  24 stops on the open-pit haul road: at the 8 stops with the drop within about 5 m it
  was found every time, to within 2 m (half a map cell) either way.
- **A drop-off on the path** is where the ground under the truck really falls, not
  where the map has an "edge" cell. That cell is the lip, and its fall may lie beside
  the path: on a haul road down the side of a pit the lip cells reach under the truck's
  side all the way along, and counting them gave "Stop. Drop-off edge 6 metres ahead"
  on a clear road with the drop 3 to 4 m off to the side. So five lines along the path
  are followed, each on its own: the truck's left side, centre and right side, and one
  more 1 m outside each side (a side that runs along the very rim of a lip is as good
  as over it - the cells are 4 m wide, and of ground that falls away the radar sees
  only the top). A drop-off is named where one of them meets a face going down, lower
  ground (after a lip any real fall, elsewhere it has to be steep as well), or mapped
  ground that ends on a lip with nothing mapped for 6 m beyond. After a lip the
  distance is counted from the near side of that lip cell, as the fall may begin
  anywhere within it. A lip near the end of the checked stretch is settled by looking
  up to 10 m further (not round a turn); nothing out there is named. Coming down from
  a mound no truck climbs is not a drop-off. Measured on a map learned by driving the
  open-pit haul road, against the simulator's real ground, old rule → this one:
  along the road (510 poses) a drop-off named where none is under the truck or within
  1 m of its sides: 34 → 3; angled 10-30 degrees off the road (816 poses): named within
  one map cell of the real drop 52 → 59, more than a cell late 10 → 5, not named 11 → 7;
  turned 60-90 degrees off it (408 poses): within a cell 69 → 99, late 19 → 1.
- **A STOP stands** for as long as a hazard is in the danger zone on that side, also
  while the truck is stopped or backs away a little (the caption chip shows STOP ALERT
  STANDS). Driving at the same hazard again repeats the alert: its earlier
  wording is used with the distance of now, without asking the model. Once the danger
  zone is clear the alert is dropped and the next one is worded afresh.
- **At most one announcement every `announce_every_s`** (5 s). Whatever is due waits
  for that time to pass, and what is then said is the situation of that moment, its
  most serious and nearest hazard first. Only something more serious than the last
  announcement is not kept waiting: a STOP after a warning, or a STOP for something on
  the path after a side alert.
- **When the operator talks to it**: hold **V** (or the TALK button) and speak; a short
  tap keeps the microphone open until the next tap. Small talk gets small talk ("Hey
  Jarvis, what's up!" → "Good morning! How can I assist you today?"); earlier exchanges
  are sent along, so follow-ups such as "how far is he?" work.

**Two modes, never both.** The **JARVIS** button is the mode described above: it
announces when the truck must stop and answers while V is held. The **HEY JARVIS**
button is the hands-free mode; switching one on switches the other off, and pressing
the lit one switches the assistant off.

**Hands-free (the HEY JARVIS button).** The microphone stays open; saying "Hey Jarvis"
starts a conversation, which stays open without the wake word until 15 s
(`session_idle_s`) pass with no exchange or until "Bye Jarvis". In this mode JARVIS only answers: it announces nothing
by itself, a STOP included (`"hands_free_announce": "critical"` lets a STOP through,
`"all"` everything that JARVIS mode would say). The microphone is muted while JARVIS
is speaking, so it does not hear itself.

**The greeting** is given when JARVIS mode is first switched on, once per pipeline
run (`"greeting"`: `once`, `always` or `never`). Hands-free mode has no greeting of its
own: "Hey Jarvis, what's up" gets one as its answer.

**A conversation, short and brisk.** JARVIS replies to exactly what was said, the
answer first, in a few words (`answer_max_words` 18, `alert_max_words` 12,
`sentence_max_words` 12; a longer reply is sent back to the model to be shortened), and
does not say "operator" (`address_operator`). What the operator said is sorted out by
plain rules first:

| The operator says | JARVIS |
| --- | --- |
| "Can I go?", "Am I good?", "Is it safe?", "Can I reverse?", "Should I stop?" | The radar's verdict: **"Yes. Clear for 40 metres ahead."** / **"Yes. 32 metres to the wall ahead."** / **"No. Wall 8 metres ahead, no way past."** / **"Not straight on. Obstacle 10 metres ahead. Gap on the left, 11 metres. Shall I guide you?"** / "No. Person 3 metres to the left." / "Can't tell. The ground map is not updating." One more fact follows when it matters: a tight side, or someone near. |
| "I am moving forward now", "reversing" | The same verdict as an acknowledgement: "Copy. Clear for 40 metres behind." / "Hold on. Wall 8 metres ahead, no way past." |
| "Why not?", "And if I reverse?", "Which way should I go?" | The reason, the other way, or both ways. |
| "How much room do I have?", "What is on my left?", "How wide is the gap?" | The measurements: "8 metres to the wall ahead. Sides open." / "Left: 2 metres to the wall." / "Gap on the left: 11 metres. Gap on the right: at least 14 metres." |
| "Is he moving?", "What do you see?" | The tracked people and machines: "Person 48 metres ahead, moving." |
| "Guide me past it", "I want to drive past it carefully", or "yes" to the offer | Guiding starts (below). |
| "Got it", "Thanks" | "Copy." / "Anytime." |
| Anything else about the surroundings, small talk, something unclear | The model answers from the situation, or asks back ("Say again?"). |

The yes is as far as the radar goes: nothing on the path for `go_room_m` (10 m; while
moving, at least the STOP distance). JARVIS never says "safe". `word_verdicts: true`
has the model reword these sentences (same figures, about half a second slower).

**Guiding past an obstacle.** The room to manoeuvre is measured on the ground map across
the truck's line: the clearance at each flank (to a wall, drop-off edge, pit, obstacle,
person or machine), the narrowest free width along the way, and - where something
stands on the path - the gap at each side of it, whether the truck fits
(`pass_margin_m` 0.5 m spare at each side) and how far it has to move over. Nobody is
driven round at close quarters: for a person on the path there is no way past.
While guiding, JARVIS calls out what changes, like someone walking beside the truck:
"Obstacle ahead, 8 metres." ... "Front 5." ... "Pit left, 1 metre." ... "Stop. Front 2."
(from `guide_front_m` 20 m in front and `guide_side_m` 4 m at a side, at most every
`guide_every_s` 3 s, "Stop" at `guide_stop_m` 2 m). These call-outs take the place of
the STOP alerts, are said in Hey-Jarvis mode too, and need no wake word. Guiding ends
on "stop guiding" / "I'm through", when nothing has been close for 8 s ("Clear now.
Guiding off."), above `guide_max_kmh` (12 km/h, the STOP alerts take over again) or
after standing 90 s. The figures are only as fine as the map: with its 4 m cells
(`cell_m` of the terrain map stage) they are rounded down to the safe side by up to a
cell, so a gap can be a few metres wider than announced - never narrower than the
map shows.

**Nothing the model writes is spoken unchecked.** A small model writing freely makes
mistakes, so every reply is compared with the radar data first, and a rejected reply
goes back to the model with the reason (up to `answer_attempts` tries). Rejected: a
number - with its unit - that the situation does not contain; a distance given to the
wrong object, the wrong direction or the wrong side; a person, machine or terrain
feature that does not exist; "nothing in the way" or "clear" when the radar does not
show that; something said to be moving that is not; a person or machine wrongly said
to be on the path; "safe"; "you can go" against the radar's own verdict; a reply that
is too long. If no reply passes, JARVIS says "Not sure I got that. Say it again?"
rather than nothing. Sentences not written by the model are deliberate: the verdicts,
measurements and call-outs above, and a STOP when the model fails or takes longer than
`event_timeout_s`, or when a standing STOP has to be said again
and its earlier wording no longer fits - then the alert is built from the event's own
data ("Stop. Wall 15 metres ahead."), so a STOP is never lost or late.

Measured with `llama3.2:3b` on scripted conversations over scenes with known content
(62 exchanges): every one was answered, in 8 words on average (before: 15, with one in
sixteen left unanswered), and the verdicts and measurements were right by construction.
The dozen answers the model worded itself were right in those runs; it still gets a
follow-up about the wrong object now and then. A larger model
(`qwen3:14b`) should do better but needs about 10 GB of free memory.

**Settings** are in `jarvis_config.json` and are re-read while the pipeline runs (speech
recognition settings need a restart). The figures given in this section are the
built-in values; a value in `jarvis_config.json` takes their place:

| Key | Meaning |
| --- | --- |
| `model`, `ollama_url` | The Ollama chat model. It must be installed; nothing is downloaded. |
| `temperature`, `max_tokens`, `timeout_s`, `think`, `keep_alive` | Chat parameters. |
| `name`, `operator`, `address_operator` | What the assistant is called (also the wake word), what the operator is called, and whether JARVIS may say that (default: never). |
| `answer_max_words`, `alert_max_words`, `sentence_max_words` | The longest answer, announcement and single sentence, in words (18, 12, 12). |
| `go_room_m`, `word_verdicts` | "Can I go?": the free room on the path needed for a yes (10 m); whether the model rewords verdicts and measurements (default: spoken as the data gives them). |
| `pass_margin_m`, `room_scan_m` | Guiding: spare room wanted at each side of the truck in a gap (0.5 m); how far to each side gaps and clearances are measured (20 m). |
| `guide_every_s`, `guide_front_m`, `guide_side_m`, `guide_stop_m` | Guiding call-outs: shortest time between two (3 s), from how close the front (20 m) and a side (4 m) are called out, and when "Stop" is called (2 m). |
| `guide_max_kmh`, `guide_clear_s`, `guide_idle_s` | When guiding ends by itself: above this speed (12 km/h), with nothing close for this long (8 s), or standing this long (90 s). |
| `answer_attempts`, `history_turns`, `focus` | Tries per question; earlier exchanges sent along; whether only the facts a question is about are shown to the model (helps small models). |
| `session_idle_s`, `wake_words`, `bye_words`, `name_sounds_like` | Hands-free conversation: idle time, the words before the name, the goodbye words, and spellings the recogniser may produce for the name. |
| `announce`, `event_timeout_s`, `danger_zone_m` | What is announced unprompted (`critical`, `warning` or `caution`), how long the model gets to word a STOP, and the length of the danger zone. |
| `announce_every_s` | The shortest time between two announcements (5 s). |
| `greeting`, `hands_free_announce` | When JARVIS greets (`once`, `always`, `never`), and what it says unprompted in Hey-Jarvis mode (`none`, `critical`, `all`). |
| `path_max_turn_deg` | While steering, how far round the turn the path is checked for hazards (45). Keep it equal to the value in `web/cabin_config.json`. |
| `alert_lead_s`, `alert_margin_m` | How early a STOP comes for a hazard ahead or behind: the time allowed for wording and speaking it (the truck keeps moving meanwhile), and the spare distance kept in front of the hazard. |
| `side_alert_m`, `side_edge_alert_m` | How close an object, and a drop-off edge, beside the moving truck has to be to be announced (3 m each; 0 = never). |
| `path_edge_alert_m` | 0 (default): a drop-off edge on the path is announced by stopping distance like any hazard ahead. A distance: only when nearer than that, which at speed is too late to stop. |
| `whisper_model`, `whisper_device` | Speech recognition (restart needed). |

The announcement, conversation and guiding settings can also be changed while the
pipeline runs, on the pipeline page (`http://localhost:9002/pipeline`, section
**JARVIS announcements and guiding**): they take
effect at once and are written to `jarvis_config.json`, leaving its notes in place.

The cabin page has its own small settings file, `web/cabin_config.json`, read when the
page loads: `path_max_turn_deg` (how far round a turn the path lines are drawn),
`path_smoothing_s` (how slowly they follow a steering change), `path_opacity` (where
the Distance line opacity slider starts), `tilt_rate_deg_s` (joystick tilt speed),
`aim_footprint_s` (how long the radar coverage footprint stays after aiming),
`fog_from_m` and `fog_visibility_m` (the visibility in dense fog where the
Fog density slider starts: 10 m, counted from 7 m ahead of the eye) and the
interruption settings described below.

`--assistant MODEL` overrides the model of the file; `--assistant-config PATH` names
another file; `--whisper-model` and `--whisper-device` override the file too.

Output is a caption at the bottom of the windshield plus the browser's built-in voice.
The caption opens for what was just said or heard and shrinks back to a small status
chip about ten seconds later, so the view stays free. A critical
announcement interrupts whatever is being said; answers wait until the operator pauses.

**The operator always has the word.** When the operator speaks, the assistant stops
whatever it is saying - a STOP included - and what was waiting to be said is dropped;
the next thing spoken is the answer to what they said:

- **V / TALK**: the moment the key goes down. In Hey-Jarvis mode the same key just
  hushes the assistant.
- **Open microphone** (Hey Jarvis, or TALK tapped to latch it): by speaking over it.
  The browser's echo canceller does not know the assistant's voice, so the cabin tells
  the two apart by loudness: the microphone has to get `barge_in_ratio` (1.5) times
  louder than the assistant's own voice in it, and at least `barge_in_level` (1200 of
  32767), for half a second. The first three quarters of a second of each sentence
  only teach how loud the assistant is. What the operator said in that half second is
  kept and recognised. With a headset this is reliable; with loudspeakers near the
  microphone the operator has to speak up, or use V. Raise the two values if the
  assistant cuts itself off, lower them if it does not stop; `barge_in_ratio` 0
  switches it off.
- **Fresh answers**: an answer still being worded when the operator says more is not
  spoken - the pipeline answers everything said as one reply instead (once; it does
  not start over a second time). An answer that arrives after the operator has moved
  on is shown in the caption but not spoken.
- A STOP that was cut short is not lost: its caption stays, and the pipeline announces
  it again while it holds. A **new** STOP is still spoken while the operator is
  talking, unless `alerts_wait_for_operator` is 1 (then it waits until they finish).
- **No stale alerts**: a newer hazard announcement cuts off an older one that is still
  being spoken (unless the older one is more serious), and one that cannot start
  within `alert_max_age_s` (2 s, `web/cabin_config.json`) of being raised is shown in
  the caption but not spoken. The truck has moved on by then.

Nothing the operator says is dropped along the way:

- The cabin sends speech in numbered 250 ms chunks and keeps each one until the
  pipeline has acknowledged it; a repeat is not used twice and a gap is refused.
- Speech is split at pauses. Non-stop speech is cut every 20 s at its quietest moment,
  with no samples lost between pieces, and the pieces are rejoined as text.
- A loud sound with nothing voiced in it (a knock, a key click, a rustle) is not sent
  to Whisper: every pass costs seconds, and with an open microphone such sounds would
  keep it busy while real speech waits. Any spoken word has voiced sound and passes;
  whispering does not.
- Pieces queue first-in-first-out for Whisper. When it falls behind, waiting pieces are
  transcribed together (up to 28 s per pass) so it catches up; beyond 2 minutes of
  backlog the cabin is told to hold and retry rather than being dropped.
- Questions asked while an answer is being prepared are joined into one reply.

Whisper runs in its own process so transcription does not slow the perception
pipeline. On a CPU the model size decides how long the operator waits. Measured on this
project's CPU-only PC, per utterance: `tiny.en` 0.15 s, `base.en` 0.3 s, `small.en`
1.1 s, `turbo` 4–6 s. On 16 spoken cabin phrases (two synthetic voices) all of them
were right in clear and in moderately noisy audio; in heavy noise `tiny.en` got 8 of
16 right, `base.en` 11 and `small.en` 10. The default is `base.en`: expect roughly 2 s
from the end of speech to the answer (0.7 s to notice the pause, the recogniser, then
the chat model). Set `"whisper_model": "tiny.en"` in
`jarvis_config.json` to save a little more, or `small.en` / `turbo` where a GPU is
available. A model that is not in `models/whisper` yet is downloaded there on first use.

The assistant is served by the pipeline viewer on port 9002, with no extra port:
`GET /voice/messages?after=<id>` (every message newer than `id`), `POST /voice/audio`
(16 kHz mono 16-bit PCM chunks), `POST /voice/ask` (`{"text": "..."}`, a typed
question), `POST /voice/settings` (`{"hands_free": true}`), `POST /voice/context`
(the cabin's fog, darkness, site and radar details), `POST /voice/hello` (greet) and
`GET` / `POST /voice/config` (read and change the announcement settings).
Open the cabin on `localhost` or `127.0.0.1`: browsers only allow the microphone there
or over HTTPS.

`ollama_client.py`, `speech_input.py`, `radar_situation.py` and `voice_assistant.py`
have no dependency on the rest of the project (numpy, plus `openai-whisper` for
transcription) and can be copied elsewhere as a set.

## Run on Windows

From this directory, in PowerShell:

```powershell
.\start.ps1
```

In a second terminal:

```powershell
.\start.ps1 -Reader
```

The launcher uses the project's environment in `.venv` when present; otherwise it
uses `py` or `python`, which then need the packages of `requirements.txt`.
Python 3.10+ is required.

If PowerShell blocks scripts, use the interpreter directly:

```powershell
.\.venv\Scripts\python.exe .\radar_simulator.py
.\.venv\Scripts\python.exe .\stream_reader.py
```

With your own Python installation, use `python` in place of that interpreter.
Stop either program with Ctrl+C. Start the reader only after the server is running.

To start the simulator and process world coordinates in one Python program:

```powershell
.\.venv\Scripts\python.exe .\Radar.py
```

`Radar.py` starts a receiver thread that places frames in
`radar.coordinates_queue` and prints coordinates from them. Printing
large frames can slow the receiver. Your own code can consume them:

```python
frame = radar.coordinates_queue.get()
try:
    rows = frame["world_rows"]
    # Process the rows here.
finally:
    radar.coordinates_queue.task_done()
```

Each frame is the simulator's message with two additions: `world_rows`, a NumPy array
with one row per detection (world `x`, `y`, `z` in metres, radial velocity, relative
signal strength, relative cross-section), and `ghost_flags`, which marks multipath
returns. The mining scenario sends a
separate frame for each sensor. The queue retains up to 100 frames by default;
when full, it drops the oldest and increments `radar.dropped_frames`. No
processing consumer is started by default. Multiple consumers share the queue:
each frame is delivered to only one consumer. Stop with Ctrl+C. Pass the same
scenario and port options shown below if needed.

`scheduler.py` is the processing pipeline (see "Processing pipeline" above). Its
first step places each radar frame in `frame_queue` as one batch,
`{simulation_time_s: rows}`, with the rows described above. The queue holds up to 600
batches; if it fills, it drops the oldest and increments `dropped_frames`. The stages
that follow (ground filter, terrain map, clustering, tracker, classifier) and the
consumers (viewer, dataset logger, JARVIS) are attached through hooks.

Defaults:

- Stream: TCP `127.0.0.1:9000`, UTF-8 newline-delimited JSON.
- Control API: HTTP `http://127.0.0.1:9001`.
- Scenario: `approaching`, 20 frames/second.

Change startup scenario or ports:

```powershell
.\start.ps1 --scenario crossing --stream-port 9100 --control-port 9101
.\start.ps1 -Reader --port 9100
```

Bind is local-only by default. There is no authentication or TLS; do not expose
this POC API to an untrusted network.

## Introduce and switch scenarios

Included scenarios:

| Name | Scene |
| --- | --- |
| `approaching` | A vehicle moving toward the radar |
| `crossing` | A person and vehicle crossing the field of view |
| `mixed` | Approaching vehicle, crossing person, static obstacle and ground |
| `mining` | Mining area, terraced pit, machinery and freely driven cabin-mounted radar |
| `openpit` | Open-pit mine: a haul road down into the pit, benches, machines and workers; the scene of the demo |

Switch without disconnecting your stream consumer:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:9001/scenario' `
  -Method Post -ContentType 'application/json' -Body '{"name":"crossing"}'
```

Inspect the simulator:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:9001/status'
Invoke-RestMethod -Uri 'http://127.0.0.1:9001/scenarios'
Invoke-RestMethod -Uri 'http://127.0.0.1:9001/ground-truth'
```

To add a scenario, copy one JSON file in `scenarios`, give it a unique `name`, and
edit its radar settings and objects. Restart the simulator to load new or edited
files; live switching selects among the files loaded at startup. Alternatively,
use `--scenarios-dir` to load another directory.

Each object supports:

- `id`: unique ground-truth identifier; never included in detection points.
- `position_m`: initial **world-coordinate centre** `[x, y, z]`, in metres.
- `velocity_mps`: world velocity `[vx, vy, vz]`; default `[0, 0, 0]`.
- `acceleration_mps2`: optional constant acceleration; default `[0, 0, 0]`.
- `size_m`: positive box dimensions `[length, width, height]`; default `[1, 1, 1]`.
- `reflector_count`: number of persistent, sampled points; default 40.
- `kind`: optional visual style: `box` (default), `haul_truck`, `excavator`, `rock`,
  `barrier`, `building`, or `worker`. Worker/rock kinds also select human/rock default
  gains when the optional material model is enabled; other kinds default to metal.
- `material`: optional `hard`, `mud`, `rock`, `human` or `metal` gain selection.
- `walk`: worker-only gait configuration: `stride_hz` (default 1.4),
  `swing_deg` (30), `phase_rad` (0), `travel_distance_m` (8). Requires zero
  acceleration and zero vertical velocity. Moving workers use a bounded back-and-forth
  path; zero planar velocity produces walking-in-place limb motion.

Non-walking objects are fixed-orientation boxes aligned with the world axes.
Their motion follows `position = initial_position + velocity*t + 0.5*acceleration*t*t`.
The simulator supports at most 10,000 total reflection points per scenario.

Radar settings:

| Field | Default | Meaning |
| --- | --- | --- |
| `position_m` | `[0,0,1]` | Initial world position (fixed unless driven) |
| `yaw_deg` | `0` | Heading, counterclockwise about world +z |
| `frame_rate_hz` | `20` | Frame rate, supported range 0.1–200 Hz |
| `min_range_m`, `max_range_m` | `0.2`, `100` | True-distance detection limits |
| `horizontal_fov_deg`, `vertical_fov_deg` | `120`, `60` | Full angular field of view |
| `detection_probability` | `1` | Independent per-point detection probability |
| `occlusion` | `true` | Surfaces hide what lies behind them |
| `max_detections_per_frame` | absent | Most detections one radar reports per frame, shared evenly among its returns |
| `noise.range_std_m` | `0.05` | Gaussian range noise standard deviation |
| `noise.azimuth_std_deg` | `0.2` | Gaussian azimuth noise standard deviation |
| `noise.elevation_std_deg` | `0.2` | Gaussian elevation noise standard deviation |
| `noise.radial_velocity_std_mps` | `0.05` | Gaussian radial velocity noise standard deviation |
| `return_model` | absent | Optional relative material gains, threshold and reference range; see above |

Set every noise standard deviation to zero and detection probability to one for
ideal detections. Range/FOV filtering happens before measurement noise, so noisy
measurements can extend slightly beyond the sensor's nominal bounds. Nonphysical
noisy ranges or elevations are rejected, not clamped.

Optional `ground` defines a world-aligned grid with `x_min_m`, `x_max_m`,
`y_min_m`, `y_max_m`, `height_m`, and `spacing_m` (see `mixed`).
It can include a `pit` with `center_xy_m`, `radius_m`, `depth_m` and `terraces`
(see `mining`). Pit benches alternate with continuous sloping ramps. Both radar
ground samples and the rendered mesh evaluate the same height function.
Optional `depressions` specify `center_xy_m`, `radius_m`, `depth_m`, `spacing_m`
for smooth bowl-shaped local pits. Optional `road` specifies `centerline_m`,
`width_m`, `wall_height_m`, `wall_thickness_m`, `sample_spacing_m`, and one
material in `surface_segments` for each consecutive polyline segment.
Ground `material` defaults to hard; road materials override it on the road and
walls use rock. Extra road, wall and pit samples count toward the reflector limit.

`duration_s` defaults to 30. Scenarios repeat at the first frame at or beyond that
duration. Each repeat resets object motion and the random generator, and increments
`loop_index`. A scenario switch resets scene time, randomness and loop index, and
increments `scenario_epoch`. Switching to the current name explicitly restarts it.

**Reset tracking state on a new epoch or loop index:** these transitions are scene
resets, not physically continuous object motion.

## Frame format and coordinates

One complete frame is one JSON line; an empty `detections` array is valid:

```json
{
  "schema_version": 1,
  "radar_id": "radar_01",
  "frame_id": 240,
  "simulation_time_s": 11.95,
  "scenario": "approaching",
  "scenario_epoch": 1,
  "loop_index": 0,
  "scenario_time_s": 11.95,
  "coordinate_frame": "radar_local_x_forward_y_left_z_up",
  "radar_ids": ["radar_01"],
  "radar_pose": {"position_m": [0, 0, 1], "yaw_deg": 0, "pitch_deg": 0, "velocity_mps": [0, 0, 0]},
  "platform_pose": {"position_m": [0, 0, 1], "yaw_deg": 0, "velocity_mps": [0, 0, 0], "yaw_rate_radps": 0},
  "truck": {"speed_mps": 0, "control_active": false},
  "detections": [
    {
      "range_m": 26.1,
      "azimuth_rad": 0.03,
      "elevation_rad": -0.01,
      "radial_velocity_mps": -1.99
    }
  ]
}
```

- Measurements are radar-local: **x forward, y left, z up**.
- Angles in the stream are **radians**; scenario configuration angles are degrees.
- Positive radial velocity means **moving away**, negative means approaching.
- Radial velocity is `dot(object_velocity - radar_velocity, radar_to_point_unit_vector)`,
  not total speed. With a moving radar, stationary ground has nonzero Doppler.
- `frame_id` increases globally per simulation tick, including across scenario
  switches. All sensors in a tick share it.
- `simulation_time_s` is a monotonically increasing fixed-step simulation clock,
  not a Unix timestamp. Each step advances by `1/frame_rate_hz`.
- `scenario_time_s` is the local motion time; it resets on switches and repeats.

Convert a detection to local Cartesian coordinates:

```python
x = range_m * math.cos(elevation_rad) * math.cos(azimuth_rad)
y = range_m * math.cos(elevation_rad) * math.sin(azimuth_rad)
z = range_m * math.sin(elevation_rad)
```

Apply sensor pitch and yaw, then translate to obtain world coordinates:

```python
pitch = math.radians(radar_pose["pitch_deg"])
yaw = math.radians(radar_pose["yaw_deg"])
forward = math.cos(pitch) * x - math.sin(pitch) * z
world_x = radar_pose["position_m"][0] + math.cos(yaw) * forward - math.sin(yaw) * y
world_y = radar_pose["position_m"][1] + math.sin(yaw) * forward + math.cos(yaw) * y
world_z = radar_pose["position_m"][2] + math.sin(pitch) * x + math.cos(pitch) * z
```

## Connect your processing pipeline

```python
import json
import socket

with socket.create_connection(("127.0.0.1", 9000)) as connection:
    with connection.makefile("r", encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            # Send frame["detections"] to your processing pipeline.
```

TCP chunks are not frame boundaries: always read through the newline. Multiple
consumers can connect and each receives future frames independently. There is no
history replay. A consumer whose 64-tick outbound queue fills, or whose socket
write blocks for over two seconds, is disconnected with a server log message.
Handle EOF as a disconnection, not success; reconnect explicitly.

On switching, queued old-scenario frames are discarded. Already transmitted frames
may still arrive after the HTTP response; filter by the response's `scenario_epoch`
when you need to discard all earlier frames.

The `/ground-truth` endpoint returns the latest frame's object centres and velocities
in world coordinates, separately from detections. Use its frame ID for evaluation;
it is a latest snapshot, not a buffered per-frame truth stream.

For raw stream output (suitable for capture):

```powershell
.\start.ps1 -Reader --raw
```

## Fidelity limits

This is **synthetic detection data**, not a 77 GHz waveform/antenna simulation.
Box faces, articulated limbs and terrain are sampled geometrically, with an optional
heuristic material return model and first-surface occlusion. There is no calibrated
RCS, resolution merging, false-alarm model or radar-specific scattering, and multipath
only where a scenario defines mirror surfaces.
It supports testing interfaces, geometry, fusion preparation, clustering, tracking
and synthetic gait-Doppler features, not validating real-world accuracy, RF
micro-Doppler spectra, trained classification or reliable pothole detection.

Frame generation is paced with a monotonic wall clock. If the scene is too expensive
for the requested rate, the server logs a warning and runs slower rather than
silently skipping simulation steps.

## Tests

Run them from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Tests cover geometry, Doppler sign, motion, FOV/range filters, ground, deterministic
resets, input validation, slow-consumer handling, live TCP pacing, HTTP switches,
truck movement, relative Doppler, terrain following, control-heartbeat expiry,
pitched coordinate conversion, offset-induced Doppler, radar-visible walls/pits,
analytic limb velocity, material return thresholds, atomic tuning, motion-clock
continuity and synchronized five-radar pacing at changed rates, and the pipeline: the
scheduler, ground filter, terrain map, clustering, tracker, gait analysis, both
classifier models, the dataset logger, pipeline tuning and JARVIS.
One of the 140 tests fails at present and did so before the test file was moved to
`tests\`: `CoordinateQueueTests.test_full_queue_keeps_latest_frames`.
Integration tests bind ephemeral loopback ports, not the normal server ports.
