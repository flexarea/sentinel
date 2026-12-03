# Zone Watch

A local person-in-zone monitor for macOS. It reads your iPhone camera through
**Continuity Camera**, detects and tracks people with YOLO + ByteTrack, and
raises events when someone enters a zone you draw. A monitor page at
`http://localhost:8000` shows the live annotated feed, the zone editor and a
real-time event log.

Everything runs on your Mac: no cloud, no tunnel, no frontend build step.

```
iPhone ──► capture thread ──► inference worker (YOLO + ByteTrack + zone FSM)
                                   ├─► GET /stream         (MJPEG feed)
                                   └─► GET /events/stream  (SSE: status, detections, events)
Browser ◄── index.html / app.js / zone-editor.js      POST /zone ──► data/zone.json
```

## Requirements

- macOS on Apple silicon (MPS acceleration; falls back to CPU otherwise)
- Python 3.11–3.13 (3.14 is excluded until torch/OpenCV wheels are reliable)
- An iPhone set up for **Continuity Camera**:
  - iPhone and Mac signed in to the same Apple ID, with Wi-Fi and Bluetooth on
  - iPhone locked, mounted still, ideally on power
  - It then shows up as a normal camera, e.g. *"Your iPhone Camera"*
- `ffmpeg` for automatic camera discovery: `brew install ffmpeg`
  (optional: without it the app probes indexes 0–4 and logs each one so you can set `CAMERA_INDEX`)

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env        # optional; edit to override defaults
```

The model weights (`yolo26n.pt`, ~5 MB) download automatically on first run.

**Camera permission:** the first run triggers a macOS prompt for your terminal
app. If you denied it, enable it under **System Settings → Privacy & Security →
Camera**, then restart the terminal.

## Run

```bash
scripts/launch.sh               # starts the server and opens the browser
scripts/launch.sh --no-browser  # server only
```

or directly:

```bash
.venv/bin/python -m app
```

Use `python -m app` rather than bare `uvicorn`: it reads `HOST`/`PORT` from
`.env` and ends open video/SSE streams promptly on Ctrl-C. Shutdown stops the
worker threads and releases the camera.

## Using the monitor

1. **Click anywhere on the page once.** Browsers only allow sound after an interaction.
2. Click **✎ Edit zone** and draw the zone:
   - **Rectangle** (default): drag to draw; drag a corner to resize; drag inside to move.
   - **Polygon**: click to add points; close with Enter, double-click, or a click on the first point.
     Backspace removes the last point; right-click a point to delete it.
   - **Save** applies the zone immediately and persists it to `data/zone.json`.
     **Cancel**/Esc discards changes, and **Clear** removes the zone.
3. Optionally click **Enable notifications** for desktop notifications, or 🔔 to mute the beep.

Draw the zone **on the floor**, because membership is decided by each person's feet (see below).
Use a polygon when perspective makes the floor area look like a trapezoid.

## How events work

Each tracked person is reduced to an **anchor point**, the bottom-centre of the
box (their feet). Only that point is tested against the zone polygon.

| Event | Fires when | Extras |
|---|---|---|
| `zone_enter` | The anchor is inside for `ENTER_FRAMES` consecutive processed frames (≈0.6 s at 5 fps) | JPEG snapshot, beep, border flash, notification |
| `zone_exit` | The anchor hasn't been inside for more than `EXIT_GRACE` seconds (walked out, occluded, or track lost) | Total dwell time |
| `dwell_exceeded` | Inside for longer than `DWELL_LIMIT` seconds; once per visit. Off when `DWELL_LIMIT=0` | Dwell time |

**Cooldown:** after a track exits, a new visit by the *same track ID* within
`COOLDOWN` seconds is tracked but emits no events at all. This prevents alert
spam from someone standing on the edge or briefly occluded. ByteTrack keeps a
lost ID for about 30 frames (≈6 s at 5 fps); after that, a returning person gets
a new ID and alerts normally.

**Snapshots:** on each `zone_enter`, the annotated frame is saved to
`data/snapshots/{timestamp_ms}_{trackId}.jpg`. Only the newest `SNAPSHOT_KEEP`
files are kept, and pruning runs at startup and after each save.

## Configuration

Set these in `.env` (or as environment variables). Defaults match `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA_INDEX` | *(blank)* | Fixed AVFoundation index. Blank means auto-discover by name |
| `CAMERA_NAME_MATCH` | `iPhone` | Discovery picks the first device whose name contains this; "Desk View" devices are deprioritised |
| `MODEL` | `yolo26n.pt` | Ultralytics weights, e.g. `yolo11n.pt` |
| `DEVICE` | `mps` | `mps` or `cpu`; MPS falls back to CPU if unavailable |
| `IMGSZ` | `416` | Inference image size |
| `CONF` | `0.4` | Detection confidence threshold |
| `MAX_FPS` | `5` | Max frames processed per second; the camera still captures at ~30 |
| `ENTER_FRAMES` | `3` | Consecutive in-zone frames to enter |
| `EXIT_GRACE` | `1.5` | Seconds out of the zone before exit |
| `DWELL_LIMIT` | `0` | Seconds before `dwell_exceeded`; `0` disables it |
| `COOLDOWN` | `10` | Seconds after exit during which the same track's re-entry is silent |
| `SNAPSHOT_KEEP` | `500` | Newest snapshots to keep; `0` keeps all. Keep ≥ 200 so event-log thumbnails don't break |
| `HOST` | `127.0.0.1` | Bind address. Local-only by default; there is no authentication |
| `PORT` | `8000` | HTTP port |

`ENTER_FRAMES` is counted in processed frames, so its duration depends on `MAX_FPS`.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Monitor page |
| GET | `/stream` | MJPEG annotated feed |
| GET | `/events/stream` | SSE: `status` (1/s), `detections` (≤5/s), `event`, `zone` |
| GET | `/events?limit=50` | Recent events (1–200), oldest first |
| GET | `/zone` | Current zone `{"points": [[x, y], ...]}`, normalised 0–1 |
| POST | `/zone` | Save and apply a zone (≥3 points, 0–1, no crossing edges); `{"points": []}` clears it |
| GET | `/snapshots/{file}` | Snapshot images |
| GET | `/health` | Camera and worker status |

Try `curl -N localhost:8000/events/stream` to watch the live stream.

## Troubleshooting

- **"No device name contains 'iPhone'"**: unlock and re-lock the phone, check the
  Apple ID, Wi-Fi and Bluetooth, and run `ffmpeg -f avfoundation -list_devices true -i ""`
  to see what macOS lists.
- **Camera opens but returns no frames**: usually camera permission. See *Setup*.
- **Wrong camera picked**: set `CAMERA_INDEX` from the device list logged at startup.
- **No beep**: click the page once, and check the 🔔 toggle.
- **Port in use**: stop the other process or set `PORT`.
- **Phone disconnected**: the app reconnects automatically with backoff and re-runs
  discovery, since the index can change.

## Development

```bash
.venv/bin/pytest
```

```
app/
  main.py         FastAPI app, routes, startup/shutdown, snapshot + event glue
  __main__.py     `python -m app` entry point
  config.py       settings from .env
  camera.py       device discovery, capture thread, reconnect
  detector.py     YOLO + ByteTrack worker, annotation drawing
  zones.py        zone polygon + per-track state machine (pure, no I/O)
  bus.py          SSE fan-out, event history, snapshot save/prune
  static/         index.html, app.js, zone-editor.js, style.css
scripts/launch.sh start the server and open the browser
data/             zone.json, snapshots/ (runtime data)
tests/            zone FSM, bus, frame handler, zone API
```

## Licensing

Ultralytics is AGPL-3.0, which is fine for personal use. Check the licence
before distributing or offering this as a service.
