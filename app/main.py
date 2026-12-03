import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager, suppress
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.bus import EventBus, format_sse, prune_snapshots, save_snapshot
from app.camera import Camera
from app.config import SNAPSHOT_DIR, STATIC_DIR, ZONE_FILE, get_settings
from app.detector import Detector
from app.zones import ZONE_ENTER, TrackView, Zone, ZoneEvent, ZoneTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("zone-watch")

settings = get_settings()
MJPEG_BOUNDARY = "frame"
# Slightly under 0.2s so frames from a 5 fps worker that arrive a few ms early aren't skipped.
DETECTIONS_MIN_INTERVAL_S = 0.18
STATUS_INTERVAL_S = 1.0
SSE_RETRY_MS = 2000
# Set as soon as the server receives a stop signal, before connections drain,
# so long-lived streams can end promptly. See app/__main__.py.
shutdown_event = threading.Event()


def load_zone() -> Zone:
    """Load the persisted zone from disk.

    Returns:
        The saved zone, or an empty zone if the file is missing or invalid.
    """
    if not ZONE_FILE.exists():
        log.info("No zone file at %s; zone is empty.", ZONE_FILE)
        return Zone()
    try:
        zone = Zone(json.loads(ZONE_FILE.read_text())["points"])
        log.info("Loaded zone with %d points.", len(zone.points))
        return zone
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.error("Ignoring invalid zone file %s: %s", ZONE_FILE, e)
        return Zone()


def save_zone(zone: Zone) -> None:
    """Persist the zone atomically (write a temp file, then rename).

    Args:
        zone: Zone to save; an empty zone is saved as `{"points": []}`.
    Raises:
        OSError: If the file cannot be written.
    """
    ZONE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ZONE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"points": [list(p) for p in zone.points]}))
    os.replace(tmp, ZONE_FILE)


class ZoneBody(BaseModel):
    """Request/response body for /zone.

    Attributes:
        points: Polygon vertices as [x, y] in normalized 0-1 coordinates.
    """

    points: list[tuple[float, float]]


def make_frame_handler(bus: EventBus):
    """Build the detector callback that saves snapshots and publishes to the bus.

    Runs on the detector thread. Detections are throttled to about 5/s;
    zone events are always published.

    Args:
        bus: Event bus to publish to.
    Returns:
        A callback(annotated, views, events, ts) for `Detector`.
    """
    last_detections = 0.0

    def handle(
        annotated: Optional[np.ndarray],
        views: list[TrackView],
        events: list[ZoneEvent],
        ts: float,
    ) -> None:
        nonlocal last_detections
        now = time.monotonic()
        if now - last_detections >= DETECTIONS_MIN_INTERVAL_S:
            last_detections = now
            bus.publish(
                "detections",
                {
                    "ts": ts,
                    "tracks": [
                        {
                            "id": v.id,
                            "box": [round(c, 4) for c in v.box],
                            "inZone": v.in_zone,
                            "dwell": round(v.dwell, 1),
                        }
                        for v in views
                    ],
                },
            )

        for e in events:
            snapshot_url = None
            if e.kind == ZONE_ENTER and annotated is not None:
                name = save_snapshot(annotated, SNAPSHOT_DIR, e.ts, e.track_id)
                if name:
                    snapshot_url = f"/snapshots/{name}"
                    prune_snapshots(SNAPSHOT_DIR, settings.snapshot_keep)
            bus.record_event(
                {
                    "kind": e.kind,
                    "trackId": e.track_id,
                    "ts": e.ts,
                    "dwell": round(e.dwell, 1),
                    "snapshotUrl": snapshot_url,
                }
            )

    return handle


def status_payload(camera: Camera, detector: Detector) -> dict:
    """Build the SSE `status` payload.

    Args:
        camera: Camera to report on.
        detector: Detector to report on.
    Returns:
        Status dict in the SSE wire format.
    """
    cam = camera.status()
    det = detector.status()
    return {
        "cameraConnected": cam["connected"],
        "device": cam["device_name"],
        "captureFps": cam["capture_fps"],
        "processFps": det["process_fps"],
        "inferMs": det["infer_ms"],
        "viewers": det["viewers"],
    }


async def publish_status(bus: EventBus, camera: Camera, detector: Detector) -> None:
    """Publish a `status` message every second until cancelled.

    Args:
        bus: Event bus to publish to.
        camera: Camera to report on.
        detector: Detector to report on.
    """
    while True:
        bus.publish("status", status_payload(camera, detector))
        await asyncio.sleep(STATUS_INTERVAL_S)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background threads on startup and release them on shutdown.

    Args:
        app: The FastAPI application.
    Yields:
        Control to the running application.
    """
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    pruned = prune_snapshots(SNAPSHOT_DIR, settings.snapshot_keep)
    if pruned:
        log.info("Pruned %d old snapshots (keeping %d).", pruned, settings.snapshot_keep)
    bus = EventBus()
    bus.bind_loop(asyncio.get_running_loop())
    camera = Camera(settings.camera_index, settings.camera_name_match)
    tracker = ZoneTracker(
        enter_frames=settings.enter_frames,
        exit_grace=settings.exit_grace,
        dwell_limit=settings.dwell_limit,
        cooldown=settings.cooldown,
        zone=load_zone(),
    )
    detector = Detector(settings, camera, tracker, on_frame=make_frame_handler(bus))
    app.state.bus = bus
    app.state.camera = camera
    app.state.detector = detector
    camera.start()
    detector.start()
    status_task = asyncio.create_task(publish_status(bus, camera, detector))
    try:
        yield
    finally:
        log.info("Shutting down: stopping detector and camera.")
        shutdown_event.set()
        status_task.cancel()
        with suppress(asyncio.CancelledError):
            await status_task
        detector.stop()
        camera.stop()


app = FastAPI(title="Zone Watch", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the monitor page.

    Returns:
        The static index.html file.
    """
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """Report camera and worker status.

    Returns:
        A dict with `ok` plus camera and worker sub-statuses.
    """
    cam = app.state.camera.status()
    worker = app.state.detector.status()
    return {
        "ok": cam["connected"] and worker["running"],
        "camera": cam,
        "worker": worker,
        "sseClients": app.state.bus.subscriber_count,
    }


@app.get("/zone")
def get_zone() -> ZoneBody:
    """Return the current zone.

    Returns:
        The zone's normalized points (empty list when no zone is set).
    """
    return ZoneBody(points=app.state.detector.zone.points)


@app.post("/zone")
def post_zone(body: ZoneBody) -> ZoneBody:
    """Validate, persist and apply a new zone; `[]` clears it.

    Args:
        body: New zone points in normalized coordinates.
    Returns:
        The saved zone.
    Raises:
        HTTPException: 422 if the polygon is invalid, 500 if it cannot be saved.
    """
    try:
        zone = Zone(body.points)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        save_zone(zone)
    except OSError as e:
        log.error("Could not save zone: %s", e)
        raise HTTPException(status_code=500, detail="Could not save zone file.")
    app.state.detector.set_zone(zone)
    log.info("Zone updated: %d points.", len(zone.points))
    result = ZoneBody(points=zone.points)
    app.state.bus.publish("zone", result.model_dump())
    return result


@app.get("/events")
def recent_events(limit: int = Query(50, ge=1, le=200)) -> list[dict]:
    """Return recent zone events from the ring buffer.

    Args:
        limit: Maximum number of events (1-200).
    Returns:
        Events in chronological order (oldest first).
    """
    return app.state.bus.recent(limit)


@app.get("/events/stream")
async def events_stream(request: Request) -> StreamingResponse:
    """Stream `status`, `detections` and `event` messages as Server-Sent Events.

    Args:
        request: Incoming request, used to detect client disconnects.
    Returns:
        A text/event-stream response.
    """
    bus: EventBus = app.state.bus

    async def messages():
        q = bus.subscribe()
        try:
            yield f"retry: {SSE_RETRY_MS}\n\n".encode()
            yield format_sse(
                "status",
                json.dumps(status_payload(app.state.camera, app.state.detector), separators=(",", ":")),
            )
            while not shutdown_event.is_set() and not await request.is_disconnected():
                try:
                    name, data = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                yield format_sse(name, data)
        finally:
            bus.unsubscribe(q)

    return StreamingResponse(
        messages(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/stream")
async def stream(request: Request) -> StreamingResponse:
    """Stream the annotated feed as MJPEG (multipart/x-mixed-replace).

    Args:
        request: Incoming request, used to detect client disconnects.
    Returns:
        A streaming response that yields each new annotated JPEG.
    """
    detector: Detector = app.state.detector
    poll = 1.0 / (max(settings.max_fps, 1.0) * 4)

    async def frames():
        detector.add_viewer()
        last_seq = -1
        try:
            while not shutdown_event.is_set() and not await request.is_disconnected():
                jpeg, seq = detector.latest_jpeg()
                if jpeg is None or seq == last_seq:
                    await asyncio.sleep(poll)
                    continue
                last_seq = seq
                yield (
                    f"--{MJPEG_BOUNDARY}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode() + jpeg + b"\r\n"
        finally:
            detector.remove_viewer()

    return StreamingResponse(
        frames(),
        media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
        headers={"Cache-Control": "no-cache, no-store", "Pragma": "no-cache"},
    )
