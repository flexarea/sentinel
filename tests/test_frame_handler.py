import numpy as np

import app.main as main
from app.zones import DWELL_EXCEEDED, ZONE_ENTER, ZONE_EXIT, TrackView, ZoneEvent


class RecordingBus:
    def __init__(self):
        self.published = []
        self.events = []

    def publish(self, name, data):
        self.published.append((name, data))

    def record_event(self, event):
        self.events.append(event)


def test_enter_saves_snapshot_and_other_events_do_not(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "SNAPSHOT_DIR", tmp_path)
    bus = RecordingBus()
    handle = main.make_frame_handler(bus)
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    views = [TrackView(id=7, box=(0.1, 0.2, 0.3, 0.4), anchor=(0.2, 0.4), in_zone=True, dwell=0.0)]
    events = [
        ZoneEvent(ZONE_ENTER, 7, 1000.5, 0.0),
        ZoneEvent(DWELL_EXCEEDED, 7, 1000.5, 12.34),
        ZoneEvent(ZONE_EXIT, 7, 1000.5, 13.0),
    ]

    handle(frame, views, events, 1000.5)

    enter, dwell, exit_ = bus.events
    assert enter == {
        "kind": "zone_enter",
        "trackId": 7,
        "ts": 1000.5,
        "dwell": 0.0,
        "snapshotUrl": "/snapshots/1000500_7.jpg",
    }
    assert (tmp_path / "1000500_7.jpg").stat().st_size > 0
    assert dwell["snapshotUrl"] is None and dwell["dwell"] == 12.3
    assert exit_["snapshotUrl"] is None

    name, det = bus.published[0]
    assert name == "detections"
    assert det["tracks"] == [{"id": 7, "box": [0.1, 0.2, 0.3, 0.4], "inZone": True, "dwell": 0.0}]


def test_detections_are_throttled_but_events_are_not(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "SNAPSHOT_DIR", tmp_path)
    bus = RecordingBus()
    handle = main.make_frame_handler(bus)
    for _ in range(3):
        handle(None, [], [ZoneEvent(ZONE_EXIT, 1, 1.0, 1.0)], 1.0)
    assert [n for n, _ in bus.published] == ["detections"]
    assert len(bus.events) == 3


def test_enter_prunes_old_snapshots(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(main, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(main.settings, "snapshot_keep", 2)
    for i in range(3):
        p = tmp_path / f"{i}_1.jpg"
        p.write_bytes(b"x")
        os.utime(p, (i, i))
    handle = main.make_frame_handler(RecordingBus())
    handle(np.zeros((8, 8, 3), dtype=np.uint8), [], [ZoneEvent(ZONE_ENTER, 9, 5000.0, 0.0)], 5000.0)
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["2_1.jpg", "5000000_9.jpg"]
