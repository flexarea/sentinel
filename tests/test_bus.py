import asyncio
import json
import threading

from app.bus import EventBus, format_sse


def test_recent_keeps_last_n_in_order():
    bus = EventBus(history=3)
    for i in range(5):
        bus.record_event({"n": i})
    assert [e["n"] for e in bus.recent(10)] == [2, 3, 4]
    assert [e["n"] for e in bus.recent(2)] == [3, 4]


def test_publish_from_thread_reaches_subscriber():
    async def run():
        bus = EventBus()
        bus.bind_loop(asyncio.get_running_loop())
        q = bus.subscribe()
        t = threading.Thread(target=bus.publish, args=("event", {"kind": "zone_enter"}))
        t.start()
        t.join()
        name, data = await asyncio.wait_for(q.get(), 1)
        assert name == "event" and json.loads(data) == {"kind": "zone_enter"}

    asyncio.run(run())


def test_full_queue_drops_oldest():
    async def run():
        bus = EventBus(queue_size=2)
        bus.bind_loop(asyncio.get_running_loop())
        q = bus.subscribe()
        for i in range(4):
            bus.publish("detections", {"i": i})
        await asyncio.sleep(0)  # let call_soon_threadsafe callbacks run
        got = [json.loads(q.get_nowait()[1])["i"] for _ in range(q.qsize())]
        assert got == [2, 3]

    asyncio.run(run())


def test_publish_without_loop_is_noop():
    EventBus().publish("status", {})


def test_format_sse():
    assert format_sse("status", '{"a":1}') == b'event: status\ndata: {"a":1}\n\n'


def _make_snapshots(directory, n):
    import os

    paths = []
    for i in range(n):
        p = directory / f"{1000 + i}_1.jpg"
        p.write_bytes(b"x")
        os.utime(p, (1000 + i, 1000 + i))  # deterministic age order
        paths.append(p)
    return paths


def test_prune_keeps_newest(tmp_path):
    from app.bus import prune_snapshots

    paths = _make_snapshots(tmp_path, 5)
    (tmp_path / "notes.txt").write_text("not a snapshot")
    assert prune_snapshots(tmp_path, 2) == 3
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == [paths[3].name, paths[4].name]
    assert (tmp_path / "notes.txt").exists()


def test_prune_zero_keeps_all_and_missing_dir_is_ok(tmp_path):
    from app.bus import prune_snapshots

    _make_snapshots(tmp_path, 3)
    assert prune_snapshots(tmp_path, 0) == 0
    assert len(list(tmp_path.glob("*.jpg"))) == 3
    assert prune_snapshots(tmp_path / "missing", 10) == 0
