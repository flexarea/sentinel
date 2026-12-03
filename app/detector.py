import logging
import threading
import time
from collections import deque
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.camera import Camera
from app.config import Settings
from app.zones import Detection, TrackView, Zone, ZoneEvent, ZoneTracker

log = logging.getLogger("zone-watch.detector")

PERSON_CLASS = 0
JPEG_QUALITY = 80
COLOR_OUT = (80, 200, 80)      # BGR green
COLOR_IN = (40, 40, 230)       # BGR red
COLOR_ZONE = (230, 160, 40)    # BGR blue-ish
ZONE_ALPHA = 0.25

FrameCallback = Callable[[np.ndarray, list[TrackView], list[ZoneEvent], float], None]


def resolve_device(requested: str) -> str:
    """Pick the torch device, falling back to CPU when MPS is unavailable.

    Args:
        requested: Device name from settings, e.g. "mps" or "cpu".
    Returns:
        The device string to pass to Ultralytics.
    """
    if requested == "mps" and not torch.backends.mps.is_available():
        log.warning("MPS not available; falling back to CPU.")
        return "cpu"
    return requested


def draw_annotations(frame: np.ndarray, zone: Zone, views: list[TrackView]) -> np.ndarray:
    """Draw the zone, boxes, IDs, dwell timers and anchor dots on a copy of the frame.

    Args:
        frame: Source BGR frame; not modified.
        zone: Current zone.
        views: Track views with normalized coordinates.
    Returns:
        A new annotated BGR frame.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    if not zone.empty:
        pts = np.array(zone.to_pixels(w, h), dtype=np.int32)
        x, y, bw, bh = cv2.boundingRect(pts)
        roi = out[y : y + bh, x : x + bw]
        overlay = roi.copy()
        cv2.fillPoly(overlay, [pts - (x, y)], COLOR_ZONE)
        cv2.addWeighted(overlay, ZONE_ALPHA, roi, 1 - ZONE_ALPHA, 0, dst=roi)
        cv2.polylines(out, [pts], True, COLOR_ZONE, 2, cv2.LINE_AA)

    for v in views:
        color = COLOR_IN if v.in_zone else COLOR_OUT
        x1, y1, x2, y2 = (int(v.box[0] * w), int(v.box[1] * h), int(v.box[2] * w), int(v.box[3] * h))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{v.id}" + (f"  {v.dwell:.1f}s" if v.in_zone else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        ax, ay = int(v.anchor[0] * w), int(v.anchor[1] * h)
        cv2.circle(out, (ax, ay), 5, color, -1, cv2.LINE_AA)
        cv2.circle(out, (ax, ay), 5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def encode_jpeg(frame: np.ndarray) -> Optional[bytes]:
    """Encode a BGR frame as JPEG.

    Args:
        frame: BGR image.
    Returns:
        JPEG bytes, or None if encoding failed.
    """
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else None


class Detector:
    """Inference worker: YOLO + ByteTrack + zone FSM + annotation, in a background thread.

    Args:
        settings: App settings (model, device, imgsz, conf, max_fps).
        camera: Source of the newest frame.
        tracker: Zone state machine; owned by this worker after construction.
        on_frame: Optional callback(annotated_frame, views, events, ts) invoked
            from the worker thread after each processed frame. The annotated
            frame is only rendered when there are viewers or events.
    """

    def __init__(
        self,
        settings: Settings,
        camera: Camera,
        tracker: ZoneTracker,
        on_frame: Optional[FrameCallback] = None,
    ):
        self._settings = settings
        self._camera = camera
        self._tracker = tracker
        self._on_frame = on_frame
        self._device = resolve_device(settings.device)
        self._model: Optional[YOLO] = None

        self._lock = threading.Lock()
        self._zone_lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self._viewers = 0
        self._infer_ms: deque[float] = deque(maxlen=20)
        self._proc_times: deque[float] = deque(maxlen=20)
        self._running = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Load the model (if needed) and start the worker thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="detector", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the worker to stop and wait for it.

        Args:
            timeout: Seconds to wait for the thread to finish.
        """
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    @property
    def zone(self) -> Zone:
        """The zone currently applied to the tracker."""
        return self._tracker.zone

    def set_zone(self, zone: Zone) -> None:
        """Apply a new zone, synchronised with the worker loop.

        Args:
            zone: The new zone.
        """
        with self._zone_lock:
            self._tracker.set_zone(zone)

    def add_viewer(self) -> None:
        """Register a /stream client so frames get JPEG-encoded."""
        with self._lock:
            self._viewers += 1

    def remove_viewer(self) -> None:
        """Unregister a /stream client."""
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    def latest_jpeg(self) -> tuple[Optional[bytes], int]:
        """Return the newest annotated JPEG.

        Returns:
            (jpeg bytes or None, sequence number).
        """
        with self._lock:
            return self._jpeg, self._jpeg_seq

    def status(self) -> dict:
        """Return worker performance stats.

        Returns:
            A dict with `running`, `device`, `infer_ms`, `process_fps` and `viewers`.
        """
        with self._lock:
            infer = list(self._infer_ms)
            times = list(self._proc_times)
            viewers = self._viewers
            running = self._running
        fps = 0.0
        if len(times) >= 2 and times[-1] > times[0] and time.monotonic() - times[-1] < 2.0:
            fps = (len(times) - 1) / (times[-1] - times[0])
        return {
            "running": running,
            "device": self._device,
            "infer_ms": round(sum(infer) / len(infer), 1) if infer else 0.0,
            "process_fps": round(fps, 1),
            "viewers": viewers,
        }

    def _load_model(self) -> YOLO:
        """Load the YOLO model and run one warm-up inference.

        Returns:
            The loaded model.
        """
        s = self._settings
        log.info("Loading model %s on %s", s.model, self._device)
        model = YOLO(s.model)
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        model.predict(dummy, imgsz=s.imgsz, device=self._device, classes=[PERSON_CLASS], verbose=False)
        log.info("Model ready.")
        return model

    def _infer(self, frame: np.ndarray) -> list[Detection]:
        """Run detection + tracking on one frame.

        Args:
            frame: BGR frame.
        Returns:
            Tracked person detections in pixel coordinates.
        """
        s = self._settings
        result = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS],
            imgsz=s.imgsz,
            conf=s.conf,
            device=self._device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        ids = boxes.id.int().cpu().tolist()
        xyxy = boxes.xyxy.cpu().tolist()
        return [Detection(tid, tuple(b)) for tid, b in zip(ids, xyxy)]

    def _run(self) -> None:
        """Worker loop: newest frame -> track -> zone FSM -> annotate -> publish, capped at MAX_FPS."""
        try:
            self._model = self._load_model()
        except Exception:
            log.exception("Failed to load model; detector not running.")
            return

        with self._lock:
            self._running = True
        interval = 1.0 / max(self._settings.max_fps, 0.1)
        last_seq = -1

        while not self._stop.is_set():
            t0 = time.monotonic()
            frame, ts, seq = self._camera.latest()
            if frame is None or seq == last_seq:
                self._stop.wait(0.01)
                continue
            last_seq = seq

            try:
                t_inf = time.monotonic()
                dets = self._infer(frame)
                infer_ms = (time.monotonic() - t_inf) * 1000
                h, w = frame.shape[:2]
                with self._zone_lock:
                    views, events = self._tracker.update(dets, w, h)
                    zone = self._tracker.zone

                with self._lock:
                    want_render = self._viewers > 0
                annotated = None
                if want_render or events:
                    annotated = draw_annotations(frame, zone, views)
                if want_render:
                    jpeg = encode_jpeg(annotated)
                    if jpeg:
                        with self._lock:
                            self._jpeg = jpeg
                            self._jpeg_seq += 1

                with self._lock:
                    self._infer_ms.append(infer_ms)
                    self._proc_times.append(time.monotonic())

                for e in events:
                    log.info("Event %s track=%d dwell=%.1fs", e.kind, e.track_id, e.dwell)
                if self._on_frame:
                    self._on_frame(annotated, views, events, ts)
            except Exception:
                log.exception("Detector iteration failed")

            remaining = interval - (time.monotonic() - t0)
            if remaining > 0:
                self._stop.wait(remaining)

        with self._lock:
            self._running = False
        log.info("Detector thread stopped.")
