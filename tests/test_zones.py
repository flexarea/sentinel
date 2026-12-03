import pytest

from app.zones import (
    DWELL_EXCEEDED,
    ZONE_ENTER,
    ZONE_EXIT,
    Detection,
    Zone,
    ZoneTracker,
    anchor_point,
)

W, H = 1000, 1000
# Left half of the frame.
LEFT_HALF = Zone([(0, 0), (0.5, 0), (0.5, 1), (0, 1)])
IN = (100, 100, 300, 500)    # anchor (200, 500) -> inside
OUT = (700, 100, 900, 500)   # anchor (800, 500) -> outside


class FakeClock:
    """Manually advanced clock for deterministic tests."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def make(clock, **kw) -> ZoneTracker:
    params = dict(enter_frames=3, exit_grace=1.5, dwell_limit=0, cooldown=10, gc_after=10)
    params.update(kw)
    return ZoneTracker(clock=clock, zone=LEFT_HALF, **params)


def step(zt, clock, boxes, dt=0.2, tid=1):
    """Advance the clock by dt and feed one frame; boxes=None means the track is absent."""
    clock.advance(dt)
    dets = [] if boxes is None else [Detection(tid, boxes)]
    return zt.update(dets, W, H)


def kinds(events):
    return [e.kind for e in events]


# --- geometry ---------------------------------------------------------------

def test_anchor_is_bottom_center():
    assert anchor_point((10, 20, 30, 80)) == (20, 80)


def test_anchor_decides_membership_not_box_center():
    clock = FakeClock()
    zt = make(clock, enter_frames=1)
    # Box mostly outside the zone (center y=0.3) but feet (y2) inside a bottom strip.
    zt.set_zone(Zone([(0, 0.8), (1, 0.8), (1, 1), (0, 1)]))
    views, events = step(zt, clock, (100, 100, 300, 900))
    assert views[0].in_zone and kinds(events) == [ZONE_ENTER]
    # Feet above the strip -> outside even though box overlaps it.
    clock2 = FakeClock()
    zt2 = make(clock2, enter_frames=1)
    zt2.set_zone(Zone([(0, 0.8), (1, 0.8), (1, 1), (0, 1)]))
    views, events = step(zt2, clock2, (100, 500, 300, 790))
    assert not views[0].in_zone and events == []


def test_point_in_polygon_concave():
    # L-shaped zone; the notch (0.75, 0.25) is outside.
    z = Zone([(0, 0), (0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1), (0, 1)])
    assert z.contains(0.25, 0.25)
    assert z.contains(0.75, 0.75)
    assert not z.contains(0.75, 0.25)
    assert z.contains(0.5, 0.25)  # boundary counts as inside


@pytest.mark.parametrize(
    "points",
    [
        [(0, 0), (1, 1)],                          # too few
        [(0, 0), (1.2, 0), (1, 1)],                # out of range
        [(0, 0), (1, 1), (1, 0), (0, 1)],          # self-intersecting bowtie
        [(0, 0), (0.5, 0.5), (1, 1)],              # zero area
    ],
)
def test_invalid_zones_rejected(points):
    with pytest.raises(ValueError):
        Zone(points)


def test_empty_zone_never_fires():
    clock = FakeClock()
    zt = make(clock)
    zt.set_zone(Zone([]))
    for _ in range(10):
        views, events = step(zt, clock, IN)
        assert events == [] and not views[0].in_zone


# --- entry debounce ---------------------------------------------------------

def test_entry_requires_consecutive_frames():
    clock = FakeClock()
    zt = make(clock)
    assert step(zt, clock, IN)[1] == []
    assert step(zt, clock, IN)[1] == []
    _, events = step(zt, clock, IN)
    assert kinds(events) == [ZONE_ENTER]
    assert step(zt, clock, IN)[1] == []  # no duplicate enter


def test_entry_debounce_resets_on_out_frame():
    clock = FakeClock()
    zt = make(clock)
    step(zt, clock, IN)
    step(zt, clock, IN)
    step(zt, clock, OUT)  # breaks the streak
    assert step(zt, clock, IN)[1] == []
    assert step(zt, clock, IN)[1] == []
    assert kinds(step(zt, clock, IN)[1]) == [ZONE_ENTER]


# --- exit grace -------------------------------------------------------------

def enter(zt, clock, tid=1):
    for _ in range(zt.enter_frames):
        _, ev = step(zt, clock, IN, tid=tid)
    assert kinds(ev) == [ZONE_ENTER]


def test_brief_disappearance_within_grace_does_not_exit():
    clock = FakeClock()
    zt = make(clock)
    enter(zt, clock)
    for _ in range(5):  # 1.0s missing < 1.5s grace
        views, events = step(zt, clock, None)
        assert events == []
    views, events = step(zt, clock, IN)
    assert events == [] and views[0].in_zone


def test_exit_after_grace_reports_dwell():
    clock = FakeClock()
    zt = make(clock)
    enter(zt, clock)                 # enter_ts = t0
    for _ in range(10):              # 2.0s more inside
        step(zt, clock, IN)
    _, events = step(zt, clock, OUT, dt=1.0)
    assert events == []
    _, events = step(zt, clock, OUT, dt=1.0)  # 2.0s since last_in > 1.5
    assert kinds(events) == [ZONE_EXIT]
    assert events[0].dwell == pytest.approx(2.0)


def test_disappearance_beyond_grace_exits():
    clock = FakeClock()
    zt = make(clock)
    enter(zt, clock)
    _, events = step(zt, clock, None, dt=1.6)
    assert kinds(events) == [ZONE_EXIT]


# --- dwell ------------------------------------------------------------------

def test_dwell_exceeded_fires_once_per_visit():
    clock = FakeClock()
    zt = make(clock, dwell_limit=2.0, cooldown=0)
    enter(zt, clock)
    fired = []
    for _ in range(30):  # 6s inside
        fired += kinds(step(zt, clock, IN)[1])
    assert fired.count(DWELL_EXCEEDED) == 1

    # Leave, come back: a new visit can fire again.
    step(zt, clock, OUT, dt=2.0)
    enter(zt, clock)
    fired = []
    for _ in range(30):
        fired += kinds(step(zt, clock, IN)[1])
    assert fired.count(DWELL_EXCEEDED) == 1


def test_dwell_limit_zero_disables():
    clock = FakeClock()
    zt = make(clock, dwell_limit=0)
    enter(zt, clock)
    for _ in range(100):
        assert DWELL_EXCEEDED not in kinds(step(zt, clock, IN)[1])


# --- cooldown ---------------------------------------------------------------

def test_cooldown_suppresses_whole_reentry_visit():
    clock = FakeClock()
    zt = make(clock, cooldown=10, dwell_limit=1.0)
    enter(zt, clock)
    _, events = step(zt, clock, OUT, dt=2.0)
    assert kinds(events) == [ZONE_EXIT]

    # Re-enter within cooldown: tracked as inside but no events at all.
    all_events = []
    for _ in range(3):
        views, ev = step(zt, clock, IN)
        all_events += ev
    assert views[0].in_zone
    for _ in range(10):  # exceed dwell_limit
        all_events += step(zt, clock, IN)[1]
    all_events += step(zt, clock, OUT, dt=2.0)[1]  # exit
    assert all_events == []


def test_reentry_after_cooldown_fires():
    clock = FakeClock()
    zt = make(clock, cooldown=3)
    enter(zt, clock)
    step(zt, clock, OUT, dt=2.0)        # exit, cooldown until +3s
    step(zt, clock, OUT, dt=3.5)        # cooldown over
    enter(zt, clock)                    # asserts ZONE_ENTER


def test_cooldown_is_per_track():
    clock = FakeClock()
    zt = make(clock, cooldown=10)
    enter(zt, clock, tid=1)
    step(zt, clock, OUT, dt=2.0, tid=1)
    enter(zt, clock, tid=2)             # different track is unaffected


# --- garbage collection -----------------------------------------------------

def test_gc_emits_exit_for_inside_track():
    clock = FakeClock()
    # Grace longer than GC so GC is what ends the visit.
    zt = make(clock, exit_grace=30, gc_after=10)
    enter(zt, clock)
    _, events = step(zt, clock, None, dt=5)
    assert events == []
    _, events = step(zt, clock, None, dt=6)
    assert kinds(events) == [ZONE_EXIT]
    assert zt._tracks == {}


def test_gc_drops_outside_tracks_silently():
    clock = FakeClock()
    zt = make(clock)
    step(zt, clock, OUT)
    _, events = step(zt, clock, None, dt=11)
    assert events == [] and zt._tracks == {}


def test_set_zone_resets_state_silently():
    clock = FakeClock()
    zt = make(clock)
    enter(zt, clock)
    zt.set_zone(LEFT_HALF)
    _, events = step(zt, clock, None, dt=5)
    assert events == []


def test_views_report_normalized_box_and_dwell():
    clock = FakeClock()
    zt = make(clock)
    enter(zt, clock)
    views, _ = step(zt, clock, IN, dt=1.0)
    v = views[0]
    assert v.box == (0.1, 0.1, 0.3, 0.5)
    assert v.anchor == (0.2, 0.5)
    assert v.dwell == pytest.approx(1.0)
