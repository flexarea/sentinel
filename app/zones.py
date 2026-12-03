"""Zone geometry and the per-track enter/exit/dwell state machine.

Pure logic with no I/O; time comes from an injectable clock so it can be unit-tested.
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import shapely
from shapely.geometry import Point, Polygon

Box = tuple[float, float, float, float]

ZONE_ENTER = "zone_enter"
ZONE_EXIT = "zone_exit"
DWELL_EXCEEDED = "dwell_exceeded"


class Zone:
    """A polygon in normalized (0-1) frame coordinates.

    Args:
        points: Polygon vertices as (x, y) pairs in 0-1 range. An empty
            sequence means "no zone".
    Raises:
        ValueError: If there are 1-2 points, any coordinate is outside 0-1,
            or the polygon is degenerate or self-intersecting.
    """

    def __init__(self, points: Sequence[Sequence[float]] = ()):
        pts = [(float(p[0]), float(p[1])) for p in points]
        if pts and len(pts) < 3:
            raise ValueError("A zone needs at least 3 points (or none to clear it).")
        for x, y in pts:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Point ({x}, {y}) is outside the 0-1 range.")
        self.points: list[tuple[float, float]] = pts
        self._poly: Optional[Polygon] = None
        if pts:
            poly = Polygon(pts)
            if not poly.is_valid:
                raise ValueError("Zone polygon edges cross each other.")
            if poly.area <= 0:
                raise ValueError("Zone polygon has zero area.")
            shapely.prepare(poly)
            self._poly = poly

    @property
    def empty(self) -> bool:
        """Whether the zone has no polygon."""
        return self._poly is None

    def contains(self, x: float, y: float) -> bool:
        """Test whether a normalized point is inside or on the zone boundary.

        Args:
            x: Normalized x coordinate.
            y: Normalized y coordinate.
        Returns:
            True if the point is covered by the polygon; False for an empty zone.
        """
        return self._poly is not None and self._poly.covers(Point(x, y))

    def to_pixels(self, width: int, height: int) -> list[tuple[int, int]]:
        """Scale the polygon to a frame size.

        Args:
            width: Frame width in pixels.
            height: Frame height in pixels.
        Returns:
            Vertices in pixel coordinates.
        """
        return [(round(x * width), round(y * height)) for x, y in self.points]


def anchor_point(box: Box) -> tuple[float, float]:
    """Return the bottom-center of a box, used as a person's floor position.

    Args:
        box: (x1, y1, x2, y2) in any consistent coordinate space.
    Returns:
        ((x1 + x2) / 2, y2).
    """
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


@dataclass
class Detection:
    """A tracked person in one frame.

    Attributes:
        track_id: Tracker-assigned ID.
        box: (x1, y1, x2, y2) in pixels.
    """

    track_id: int
    box: Box


@dataclass
class TrackView:
    """Per-frame view of a track for drawing and SSE.

    Attributes:
        id: Track ID.
        box: Normalized (x1, y1, x2, y2).
        anchor: Normalized anchor point.
        in_zone: Whether the track is currently INSIDE (debounced).
        dwell: Seconds since entry while inside, else 0.
    """

    id: int
    box: Box
    anchor: tuple[float, float]
    in_zone: bool
    dwell: float


@dataclass
class ZoneEvent:
    """A zone transition event.

    Attributes:
        kind: One of zone_enter, zone_exit, dwell_exceeded.
        track_id: Track ID the event refers to.
        ts: Wall-clock time of the event.
        dwell: Seconds inside at the time of the event.
    """

    kind: str
    track_id: int
    ts: float
    dwell: float


@dataclass
class _TrackState:
    inside: bool = False
    hits: int = 0
    enter_ts: float = 0.0
    last_in_ts: float = 0.0
    last_seen_ts: float = 0.0
    dwell_fired: bool = False
    cooldown_until: float = 0.0
    suppressed: bool = False


@dataclass
class ZoneTracker:
    """Per-track zone state machine.

    A track becomes INSIDE after `enter_frames` consecutive in-zone frames and
    OUTSIDE once it has not been in the zone for more than `exit_grace` seconds
    (covering occlusion and lost tracks). A visit that starts during the
    track's cooldown is tracked but emits no events (enter, dwell or exit).

    Attributes:
        enter_frames: Consecutive in-zone frames needed to enter.
        exit_grace: Seconds without being in zone before exiting.
        dwell_limit: Seconds inside before `dwell_exceeded`; 0 disables it.
        cooldown: Seconds after exit during which a new visit is silent.
        gc_after: Seconds unseen after which a track's state is dropped.
        clock: Returns the current wall-clock time in seconds.
    """

    enter_frames: int = 3
    exit_grace: float = 1.5
    dwell_limit: float = 0.0
    cooldown: float = 10.0
    gc_after: float = 10.0
    clock: Callable[[], float] = time.time
    zone: Zone = field(default_factory=Zone)
    _tracks: dict[int, _TrackState] = field(default_factory=dict, init=False, repr=False)

    def set_zone(self, zone: Zone) -> None:
        """Replace the zone and silently reset all track state.

        Args:
            zone: The new zone.
        """
        self.zone = zone
        self._tracks.clear()

    def update(
        self,
        detections: Iterable[Detection],
        frame_w: int,
        frame_h: int,
    ) -> tuple[list[TrackView], list[ZoneEvent]]:
        """Advance the state machine with one frame's detections.

        Args:
            detections: Tracked people in this frame, boxes in pixels.
            frame_w: Frame width in pixels.
            frame_h: Frame height in pixels.
        Returns:
            (track_views, events): views for every detection in this frame,
            and the events produced by this update.
        """
        now = self.clock()
        events: list[ZoneEvent] = []
        views: list[TrackView] = []

        for det in detections:
            x1, y1, x2, y2 = det.box
            nbox = (x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h)
            ax, ay = anchor_point(nbox)
            st = self._tracks.setdefault(det.track_id, _TrackState())
            st.last_seen_ts = now

            if self.zone.contains(ax, ay):
                st.hits += 1
                st.last_in_ts = now
                if not st.inside and st.hits >= self.enter_frames:
                    st.inside = True
                    st.enter_ts = now
                    st.dwell_fired = False
                    st.suppressed = now < st.cooldown_until
                    if not st.suppressed:
                        events.append(ZoneEvent(ZONE_ENTER, det.track_id, now, 0.0))
            else:
                st.hits = 0

            views.append(
                TrackView(
                    id=det.track_id,
                    box=nbox,
                    anchor=(ax, ay),
                    in_zone=st.inside,
                    dwell=(now - st.enter_ts) if st.inside else 0.0,
                )
            )

        for tid, st in list(self._tracks.items()):
            if st.inside and now - st.last_in_ts > self.exit_grace:
                self._exit(tid, st, now, events)
            elif (
                st.inside
                and self.dwell_limit > 0
                and not st.dwell_fired
                and now - st.enter_ts > self.dwell_limit
            ):
                st.dwell_fired = True
                if not st.suppressed:
                    events.append(ZoneEvent(DWELL_EXCEEDED, tid, now, now - st.enter_ts))

            if now - st.last_seen_ts > self.gc_after:
                if st.inside:
                    self._exit(tid, st, now, events)
                del self._tracks[tid]

        return views, events

    def _exit(self, tid: int, st: _TrackState, now: float, events: list[ZoneEvent]) -> None:
        """Transition a track to OUTSIDE, emitting zone_exit unless the visit was suppressed.

        Args:
            tid: Track ID.
            st: The track's state, mutated in place.
            now: Current time.
            events: Event list to append to.
        """
        dwell = max(0.0, st.last_in_ts - st.enter_ts)
        if not st.suppressed:
            events.append(ZoneEvent(ZONE_EXIT, tid, now, dwell))
        st.inside = False
        st.hits = 0
        st.suppressed = False
        st.cooldown_until = now + self.cooldown
