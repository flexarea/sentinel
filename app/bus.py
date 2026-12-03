import asyncio
import json
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("zone-watch.bus")

Message = tuple[str, str]  # (SSE event name, JSON data)


class EventBus:
    """Fans messages out from worker threads to asyncio SSE subscribers.

    Publishing is thread-safe: messages are handed to the event loop with
    `call_soon_threadsafe` and pushed into one bounded queue per subscriber.
    A full queue drops its oldest message, so a slow client never blocks
    the worker or other clients. Zone events are also kept in a ring buffer.

    Args:
        history: Number of recent zone events to keep.
        queue_size: Max pending messages per subscriber.
    """

    def __init__(self, history: int = 200, queue_size: int = 100):
        self._queue_size = queue_size
        self._subs: set[asyncio.Queue[Message]] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._history: deque[dict] = deque(maxlen=history)
        self._history_lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach the event loop that owns the subscriber queues.

        Args:
            loop: The running asyncio loop.
        """
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        """Register a subscriber. Must be called from the event loop thread.

        Returns:
            The subscriber's message queue.
        """
        q: asyncio.Queue[Message] = asyncio.Queue(maxsize=self._queue_size)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        """Remove a subscriber. Must be called from the event loop thread.

        Args:
            q: Queue returned by `subscribe`.
        """
        self._subs.discard(q)

    @property
    def subscriber_count(self) -> int:
        """Number of connected SSE subscribers."""
        return len(self._subs)

    def publish(self, name: str, data: dict) -> None:
        """Publish a message to all subscribers from any thread.

        Args:
            name: SSE event name (e.g. "detections", "event", "status").
            data: JSON-serialisable payload.
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        msg = (name, json.dumps(data, separators=(",", ":")))
        try:
            loop.call_soon_threadsafe(self._fanout, msg)
        except RuntimeError:
            pass  # loop shutting down

    def record_event(self, event: dict) -> None:
        """Store a zone event in history and publish it as an SSE `event`.

        Args:
            event: Event payload.
        """
        with self._history_lock:
            self._history.append(event)
        self.publish("event", event)

    def recent(self, limit: int = 50) -> list[dict]:
        """Return the most recent zone events, oldest first.

        Args:
            limit: Maximum number of events.
        Returns:
            Up to `limit` events in chronological order.
        """
        with self._history_lock:
            items = list(self._history)
        return items[-limit:] if limit > 0 else []

    def _fanout(self, msg: Message) -> None:
        """Push a message into every subscriber queue, dropping the oldest when full.

        Args:
            msg: (event name, JSON data).
        """
        for q in self._subs:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)


def save_snapshot(frame: np.ndarray, directory: Path, ts: float, track_id: int) -> Optional[str]:
    """Write a JPEG snapshot named `{ts_ms}_{trackId}.jpg`.

    Args:
        frame: Annotated BGR frame.
        directory: Snapshot directory (created if missing).
        ts: Event wall-clock time in seconds.
        track_id: Track ID for the file name.
    Returns:
        The file name, or None if writing failed.
    """
    name = f"{int(ts * 1000)}_{track_id}.jpg"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(directory / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            return name
        log.error("cv2.imwrite failed for %s", name)
    except OSError as e:
        log.error("Could not save snapshot %s: %s", name, e)
    return None


def prune_snapshots(directory: Path, keep: int) -> int:
    """Delete the oldest snapshots so at most `keep` remain.

    Args:
        directory: Snapshot directory.
        keep: Number of newest snapshots to keep; 0 or less disables pruning.
    Returns:
        Number of files deleted.
    """
    if keep <= 0 or not directory.is_dir():
        return 0
    try:
        files = sorted(directory.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError as e:
        log.error("Could not list snapshots: %s", e)
        return 0
    deleted = 0
    for old in files[keep:]:
        try:
            old.unlink()
            deleted += 1
        except OSError as e:
            log.warning("Could not delete snapshot %s: %s", old.name, e)
    return deleted


def format_sse(name: str, data: str) -> bytes:
    """Format one Server-Sent Events message.

    Args:
        name: Event name.
        data: Single-line JSON payload.
    Returns:
        Encoded SSE frame.
    """
    return f"event: {name}\ndata: {data}\n\n".encode()
