import logging
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("zone-watch.camera")

_DEVICE_LINE = re.compile(r"\[(\d+)\]\s+(.+)$")
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_FAILED_READS = 30
STALE_AFTER_S = 3.0
FIRST_FRAME_TIMEOUT_S = 5.0
BACKOFF_START_S = 1.0
BACKOFF_MAX_S = 10.0


@dataclass
class Device:
    """An AVFoundation video device.

    Attributes:
        index: Device index usable with cv2.CAP_AVFOUNDATION.
        name: Human-readable device name, or a probe description.
    """

    index: int
    name: str


def list_avfoundation_devices() -> Optional[list[Device]]:
    """List AVFoundation video devices using ffmpeg.

    Returns:
        Video devices in ffmpeg order, or None if ffmpeg is unavailable or fails.
    """
    if shutil.which("ffmpeg") is None:
        return None
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("ffmpeg device listing failed: %s", e)
        return None

    devices: list[Device] = []
    in_video = False
    for line in proc.stderr.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if in_video:
            m = _DEVICE_LINE.search(line)
            if m:
                devices.append(Device(int(m.group(1)), m.group(2).strip()))
    return devices


def pick_device(devices: list[Device], name_match: str) -> Optional[Device]:
    """Choose the first device whose name contains `name_match`.

    Devices named "Desk View" are deprioritised because they are a cropped
    virtual view of the same iPhone camera.

    Args:
        devices: Candidate devices in enumeration order.
        name_match: Case-insensitive substring to look for.
    Returns:
        The chosen device, or None if nothing matches.
    """
    needle = name_match.lower()
    matches = [d for d in devices if needle in d.name.lower()]
    matches.sort(key=lambda d: "desk view" in d.name.lower())
    return matches[0] if matches else None


def probe_indexes(max_index: int = 4) -> list[Device]:
    """Open indexes 0..max_index and log the resolution of each that works.

    Used as a fallback when ffmpeg is not installed, so the user can set
    `CAMERA_INDEX` manually.

    Args:
        max_index: Highest index to try, inclusive.
    Returns:
        Devices that produced a frame, named by their resolution.
    """
    found: list[Device] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok and frame is not None:
                h, w = frame.shape[:2]
                log.info("Probe: index %d -> %dx%d", idx, w, h)
                found.append(Device(idx, f"index {idx} ({w}x{h})"))
            else:
                log.info("Probe: index %d -> no frame", idx)
        finally:
            cap.release()
    return found


class Camera:
    """Background capture thread that keeps only the newest frame.

    Args:
        camera_index: Fixed device index, or None to auto-discover.
        name_match: Substring used for discovery by device name.
    """

    def __init__(self, camera_index: Optional[int], name_match: str):
        self._fixed_index = camera_index
        self._name_match = name_match
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._frame_seq: int = 0
        self._connected = False
        self._device: Optional[Device] = None
        self._read_times: deque[float] = deque(maxlen=60)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the capture thread if it is not already running."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the capture thread to stop and wait for it to release the device.

        Args:
            timeout: Seconds to wait for the thread to finish.
        """
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def latest(self) -> tuple[Optional[np.ndarray], float, int]:
        """Return the newest frame.

        Returns:
            A tuple (frame, timestamp, sequence number). The frame is None
            until the first successful read. The caller must not mutate it.
        """
        with self._lock:
            return self._frame, self._frame_ts, self._frame_seq

    def status(self) -> dict:
        """Return a snapshot of the camera state.

        Returns:
            A dict with `connected`, `device_name`, `index` and `capture_fps`.
        """
        with self._lock:
            times = list(self._read_times)
            connected = self._connected
            dev = self._device
        fps = 0.0
        if connected and len(times) >= 2 and times[-1] > times[0]:
            fps = (len(times) - 1) / (times[-1] - times[0])
        return {
            "connected": connected,
            "device_name": dev.name if dev else None,
            "index": dev.index if dev else None,
            "capture_fps": round(fps, 1),
        }

    def _discover(self) -> Optional[Device]:
        """Resolve which device to open, re-running discovery every call.

        Returns:
            The device to open, or None if none was found.
        """
        if self._fixed_index is not None:
            return Device(self._fixed_index, f"index {self._fixed_index} (CAMERA_INDEX)")

        devices = list_avfoundation_devices()
        if devices is None:
            log.warning(
                "ffmpeg not found; probing indexes 0-4. Install it with "
                "`brew install ffmpeg` or set CAMERA_INDEX in .env."
            )
            found = probe_indexes()
            return found[0] if found else None

        log.info("Video devices: %s", ", ".join(f"[{d.index}] {d.name}" for d in devices) or "none")
        dev = pick_device(devices, self._name_match)
        if dev is None:
            log.warning(
                "No device name contains %r. Is the iPhone nearby, locked, "
                "and signed into the same Apple ID?",
                self._name_match,
            )
        return dev

    def _open(self, dev: Device) -> Optional[cv2.VideoCapture]:
        """Open a device at the requested resolution and confirm it delivers frames.

        Args:
            dev: Device to open.
        Returns:
            An opened capture, or None on failure.
        """
        cap = cv2.VideoCapture(dev.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            log.error(
                "Could not open camera index %d. If this is the first run, grant "
                "camera access to your terminal app in System Settings > Privacy & "
                "Security > Camera, then restart the terminal.",
                dev.index,
            )
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
        ok, frame = False, None
        while not self._stop.is_set() and time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.1)
        if self._stop.is_set():
            cap.release()
            return None
        if not ok or frame is None:
            log.error(
                "Camera index %d opened but returned no frame within %.0fs.",
                dev.index,
                FIRST_FRAME_TIMEOUT_S,
            )
            cap.release()
            return None
        h, w = frame.shape[:2]
        log.info("Camera connected: [%d] %s at %dx%d", dev.index, dev.name, w, h)
        return cap

    def _set_disconnected(self) -> None:
        """Mark the camera as disconnected and clear the fps window."""
        with self._lock:
            self._connected = False
            self._read_times.clear()

    def _run(self) -> None:
        """Main loop for discovery, capture, staleness detection and reconnect with backoff."""
        backoff = BACKOFF_START_S
        while not self._stop.is_set():
            dev = self._discover()
            cap = self._open(dev) if dev else None
            if cap is None:
                log.info("Retrying camera in %.0fs", backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX_S)
                continue

            backoff = BACKOFF_START_S
            with self._lock:
                self._device = dev
                self._connected = True
            failures = 0
            last_ok = time.monotonic()
            last_fps_log = last_ok

            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    now = time.monotonic()
                    if ok and frame is not None:
                        failures = 0
                        last_ok = now
                        with self._lock:
                            self._frame = frame
                            self._frame_ts = time.time()
                            self._frame_seq += 1
                            self._read_times.append(now)
                        if now - last_fps_log >= 10:
                            log.info("Capture fps: %.1f", self.status()["capture_fps"])
                            last_fps_log = now
                    else:
                        failures += 1
                        time.sleep(0.01)
                    if failures >= MAX_FAILED_READS or now - last_ok > STALE_AFTER_S:
                        log.warning(
                            "Camera lost (%d failed reads, %.1fs since last frame); reconnecting.",
                            failures,
                            now - last_ok,
                        )
                        break
            finally:
                cap.release()
                self._set_disconnected()

            if not self._stop.is_set():
                self._stop.wait(backoff)
        log.info("Camera thread stopped.")
