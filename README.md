# Mining radar simulator

A detection-level POC: fixed or truck-mounted radars observe moving objects,
articulated workers and sampled terrain. It continuously streams multiple reflection points
per object as range, azimuth, elevation and radial velocity. NumPy vectorizes
measurement generation and orjson encodes the high-rate stream. Both are installed
in the included workspace-local runtime. With another Python installation, run
`python -m pip install -r requirements.txt` first.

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
| A / D | Strafe left / right |
| Q / E or left / right arrows | Turn left / right |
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
decorative mountains or every surface. Reconstruction, classification and tracking
are not implemented yet.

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
`signal_strength_rel`, calculated from its material gain and true range:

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
on incidence angle, roughness, moisture and radar configuration. Those effects,
specular reflections, multipath and occlusion are not simulated. Signals can pass
through walls; do not interpret this as a physical ray-tracing simulator.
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
  1.5 m for people) draw as one. A small wall patch is only called OBSTACLE once
  each of its cells holds 150 height samples (`obstacle_min_samples`); before that
  it stays WALL, which is still shown and counted as a hazard.
- Two **path lines** show where the truck's own width will sweep, predicted from its
  speed and yaw rate only: 40 m straight ahead (the danger zone), or an arc while
  steering. The arc is followed only 45 degrees round the turn (`path_max_turn_deg`),
  so the lines do not swing far to the side during a long turn. They are drawn on the
  glass, so fog and terrain never hide them, and
  follow the radar-perceived ground where the map has a cell. The lines turn amber
  from the first mapped wall, edge, obstacle or pit cell, or displayed track, inside
  that corridor, and the distance to it is shown beside the speed. The distance is
  clearance from the truck's body (its foremost radar mount going forward, its
  rearmost when reversing), not from the cab. A cell first seen
  less than 3 s ago is not counted, matching the terrain tint. "No mapped hazard"
  means only that; it is not a clearance, and the HUD track filters can hide
  genuine hazards. The **Distance line opacity** slider in the scene panel (☰) fades
  these lines, down to hidden, when they cover too much of the view.
- A **joystick on the dashboard** (FRONT RADARS / TILT) tilts both front radars
  together. Push it up or down with the mouse, or hold **R** / **F**: the radars tilt
  at up to 20 degrees per second while it is pushed, and stay where they are when it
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
  of detection), strongly for 6 s after a change and faintly while the radar is
  off its starting angle; and within a few seconds the ground it stopped covering
  fades as described above. Objects only that radar could see lose their marker
  about 4 s after it turns away. The small diagram is a horizontal FOV schematic;
  it does not depict vertical coverage or occlusion. The terrain map can include
  older or interpolated data. This is a POC, not a safety system.
- **Dense fog** is on by default. It uses distance-based optical attenuation:
  scene contrast drops below 5% at approximately 36 metres.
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
mine view. The cabin scene is simulator ground truth, **not** a radar reconstruction.
No processed/reconstructed view is implemented here yet, and the POC does not model
physical weather-related radar attenuation.

Driving is by keyboard. **FOG**, **HUD**, **JARVIS** and **HEY JARVIS** buttons at the
top right of the windshield switch dense fog, the radar HUD, the voice assistant and
its hands-free mode on and off; they mirror the checkboxes in the scene panel.
Horizontal speed is limited to 7 m/s (25.2 km/h); diagonal driving does not increase
speed. The truck has mass: holding **W** ramps the speed up at 1.0 m/s² (7 s to full
speed), and releasing the controls or steering the other way brakes at 2.5 m/s² (about
10 m from full speed) instead of stopping at once. Steering follows an arc whose
radius depends on the speed: the steering lock's radius at low speed
(`TRUCK_MIN_TURN_RADIUS_M`, 5 m), widening above about 8 km/h to speed² divided by
`TRUCK_LATERAL_ACCEL_MPS2` (49 m at full speed); the truck cannot turn on the spot.
Both are constants at the top of `radar_simulator.py`. The steering wheel takes 1 s to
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
know, and writes everything it says itself:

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
  that it can no longer stop comfortably before, the end of the mapped ground or a fall
  in the mapped ground inside that range, or a person within 6 m of the moving truck.
  The range is the ground the truck covers while the alert is worded and spoken
  (`alert_lead_s`, 2 s), the operator reacts (1.5 s) and the truck brakes, plus
  `alert_margin_m` (6 m). While the truck is speeding up, the speed it will have reached
  by then is what counts, so pulling away towards a hazard is announced early. At full
  speed (25 km/h) the range is the whole 40 m danger zone. Everything in the danger zone
  at that moment goes into **one** announcement ("Stop now, wall 15 metres ahead, and
  two more beyond it") instead of one each. Hazards the truck can still stop for are
  not announced unless `announce` is set to `warning` or `caution`.
- **A STOP stands** for as long as a hazard is in the danger zone on that side, also
  while the truck is stopped or backs away a little (the caption chip shows STOP ALERT
  STANDS). Driving at the same hazard again repeats the alert: its earlier
  wording is used with the distance of now, without asking the model. Once the danger
  zone is clear the alert is dropped and the next one is worded afresh.
- **At most one announcement every `announce_every_s`** (5 s). Whatever is due waits
  for that time to pass, and what is then said is the situation of that moment, its
  most serious and nearest hazard first. Only something more serious than the last
  announcement (a STOP after a warning) is not kept waiting.
- **When the operator talks to it**: hold **V** (or the TALK button) and speak; a short
  tap keeps the microphone open until the next tap. Small talk gets small talk ("Hey
  Jarvis, what's up!" → "Good morning! How can I assist you today?"); earlier exchanges
  are sent along, so follow-ups such as "how far is he?" work.

**Two modes, never both.** The **JARVIS** button is the mode described above: it
announces when the truck must stop and answers while V is held. The **HEY JARVIS**
button is the hands-free mode; switching one on switches the other off, and pressing
the lit one switches the assistant off.

**Hands-free (the HEY JARVIS button).** The microphone stays open; saying "Hey Jarvis"
starts a conversation, which stays open without the wake word until 30 s pass with no
exchange or until "Bye Jarvis". In this mode JARVIS only answers: it announces nothing
by itself, a STOP included (`"hands_free_announce": "critical"` lets a STOP through,
`"all"` everything that JARVIS mode would say). The microphone is muted while JARVIS
is speaking, so it does not hear itself.

**The greeting** is given when JARVIS mode is first switched on, once per pipeline
run (`"greeting"`: `once`, `always` or `never`). Hands-free mode has no greeting of its
own: "Hey Jarvis, what's up" gets one as its answer.

**Nothing is spoken unchecked.** A small model writing freely makes mistakes, so every
reply is compared with the radar data first, and a rejected reply goes back to the
model with the reason (up to `answer_attempts` tries). Rejected: a number - with its
unit - that the situation does not contain; a distance given to the wrong object or the
wrong direction; a person, machine or terrain feature that does not exist; "nothing in
the way" when something is; a person or machine wrongly said to be on the path; a
promise that it is safe or clear, or permission to drive on. If no reply passes, the
caption shows that there is no answer and nothing is said. Sentences not written by
the model are deliberate and only ever a STOP: if the model fails or takes longer than
`event_timeout_s` when the truck must stop, or a standing STOP has to be said again
and its earlier wording no longer fits, the alert is built from the event's own
data ("Stop. Wall 15 metres ahead."), so a STOP is never lost or late.

Measured with `llama3.2:3b` on 25 questions about scenes with known content: about 21
answered correctly, the rest vague or off the point (for example a follow-up answered
about the wrong object); the STOP announcements were right in every run. A larger model
(`qwen3:14b`) should do better but needs about 10 GB of free memory.

**Settings** are in `jarvis_config.json` and are re-read while the pipeline runs (speech
recognition settings need a restart):

| Key | Meaning |
| --- | --- |
| `model`, `ollama_url` | The Ollama chat model. It must be installed; nothing is downloaded. |
| `temperature`, `max_tokens`, `timeout_s`, `think`, `keep_alive` | Chat parameters. |
| `name`, `operator` | What the assistant is called (also the wake word) and how it addresses the operator. |
| `answer_attempts`, `history_turns`, `focus` | Tries per question; earlier exchanges sent along; whether only the facts a question is about are shown to the model (helps small models). |
| `session_idle_s`, `wake_words`, `bye_words`, `name_sounds_like` | Hands-free conversation: idle time, the words before the name, the goodbye words, and spellings the recogniser may produce for the name. |
| `announce`, `event_timeout_s`, `danger_zone_m` | What is announced unprompted (`critical`, `warning` or `caution`), how long the model gets to word a STOP, and the length of the danger zone. |
| `announce_every_s` | The shortest time between two announcements (5 s). |
| `greeting`, `hands_free_announce` | When JARVIS greets (`once`, `always`, `never`), and what it says unprompted in Hey-Jarvis mode (`none`, `critical`, `all`). |
| `path_max_turn_deg` | While steering, how far round the turn the path is checked for hazards (45). Keep it equal to the value in `web/cabin_config.json`. |

The cabin page has its own small settings file, `web/cabin_config.json`, read when the
page loads: `path_max_turn_deg` (how far round a turn the path lines are drawn),
`path_smoothing_s` (how slowly they follow a steering change), `path_opacity` (where
the Distance line opacity slider starts) and `tilt_rate_deg_s` (joystick tilt speed).
| `alert_lead_s`, `alert_margin_m` | How early a STOP comes: the time allowed for wording and speaking it (the truck keeps moving meanwhile), and the spare distance kept in front of the hazard. |
| `whisper_model`, `whisper_device` | Speech recognition (restart needed). |

`--assistant MODEL` overrides the model of the file; `--assistant-config PATH` names
another file; `--whisper-model` and `--whisper-device` override the file too.

Output is a caption at the bottom of the windshield plus the browser's built-in voice.
The caption opens for what was just said or heard and shrinks back to a small status
chip about ten seconds later, so the view stays free. A critical
announcement interrupts whatever is being said and is spoken even while the operator
is talking; answers wait until the operator pauses. Pressing talk silences the assistant.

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

Whisper (`turbo`) runs in its own process so transcription does not slow the perception
pipeline. Measured on this project's CPU-only setup, one `turbo` pass takes 4–6 s
whatever the length of the clip, so expect about 6 s from the end of speech to the
answer. `"whisper_model": "small.en"` (about 1 s per pass) or `"base.en"` (about 0.4 s)
in `jarvis_config.json` answer much sooner and gave the same text on clear test
speech; `turbo` is the more accurate with accents and noise. The first start with a
model downloads it into `models/whisper` (turbo about 1.5 GB).

The assistant is served by the pipeline viewer on port 9002, with no extra port:
`GET /voice/messages?after=<id>` (every message newer than `id`), `POST /voice/audio`
(16 kHz mono 16-bit PCM chunks), `POST /voice/ask` (`{"text": "..."}`, a typed
question), `POST /voice/settings` (`{"hands_free": true}`), `POST /voice/context`
(the cabin's fog, darkness, site and radar details) and `POST /voice/hello` (greet).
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

The launcher uses the workspace-local Python runtime when present; otherwise it
uses `py` or `python`. Python 3.10+ is required. The local runtime is the official
Python 3.13.9 Windows embeddable distribution, isolated in `.runtime\python`;
it does not modify the system Python installation.

If PowerShell blocks scripts, use the interpreter directly:

```powershell
.\.runtime\python\python.exe .\radar_simulator.py
.\.runtime\python\python.exe .\stream_reader.py
```

With your own Python installation, use `python` in place of that interpreter.
Stop either program with Ctrl+C. Start the reader only after the server is running.

To start the simulator and process world coordinates in one Python program:

```powershell
.\.runtime\python\python.exe .\Radar.py
```

`Radar.py` starts a receiver thread that places frames in
`radar.coordinates_queue` and prints each frame's world coordinates. Printing
large frames can slow the receiver. A future processing feature can consume them:

```python
frame = radar.coordinates_queue.get()
try:
    coordinates = frame["world_detections"]
    # Process coordinates here.
finally:
    radar.coordinates_queue.task_done()
```

Each frame includes `frame_id`, `radar_id` and a list of world detections with
`x_m`, `y_m`, `z_m`, and `radial_velocity_mps`. The mining scenario sends a
separate frame for each sensor. The queue retains up to 100 frames by default;
when full, it drops the oldest and increments `radar.dropped_frames`. No
processing consumer is started by default. Multiple consumers share the queue:
each frame is delivered to only one consumer. Stop with Ctrl+C. Pass the same
scenario and port options shown below if needed.

`scheduler.py` converts the frames into individual coordinate records and
places them in `frame_queue`. Each record is a list of simulation time, x, y,
z, radial velocity and relative signal strength. A different thread can read
records with
`scheduler_instance.read_from_queue(timeout=0.5)`; it raises `queue.Empty` on
timeout. After processing each record, call
`scheduler_instance.frame_queue.task_done()`. The queue holds up to 100
records; if it fills, it drops the oldest and increments
`scheduler_instance.dropped_coordinates`. Multiple consumers share the queue,
so each record goes to only one consumer. Running `scheduler.py` directly
starts a consumer thread that prints records; imported schedulers do not start
that consumer automatically.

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
heuristic material return model. There is no occlusion, calibrated RCS, multipath,
resolution merging, false-alarm model or radar-specific scattering.
It supports testing interfaces, geometry, fusion preparation, clustering, tracking
and synthetic gait-Doppler features, not validating real-world accuracy, RF
micro-Doppler spectra, trained classification or reliable pothole detection.

Frame generation is paced with a monotonic wall clock. If the scene is too expensive
for the requested rate, the server logs a warning and runs slower rather than
silently skipping simulation steps.

## Tests

```powershell
.\.runtime\python\python.exe -m unittest -v test_radar_simulator
```

Tests cover geometry, Doppler sign, motion, FOV/range filters, ground, deterministic
resets, input validation, slow-consumer handling, live TCP pacing, HTTP switches,
truck movement, relative Doppler, terrain following, control-heartbeat expiry,
pitched coordinate conversion, offset-induced Doppler, radar-visible walls/pits,
analytic limb velocity, material return thresholds, atomic tuning, motion-clock
continuity and synchronized five-radar pacing at changed rates.
Integration tests bind ephemeral loopback ports, not the normal server ports.
