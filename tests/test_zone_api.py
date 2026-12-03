import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.zones import Zone


class FakeDetector:
    def __init__(self):
        self.zone = Zone()

    def set_zone(self, zone):
        self.zone = zone


class FakeBus:
    def __init__(self):
        self.published = []

    def publish(self, name, data):
        self.published.append((name, data))


@pytest.fixture
def client(tmp_path, monkeypatch):
    zone_file = tmp_path / "zone.json"
    monkeypatch.setattr(main, "ZONE_FILE", zone_file)
    main.app.state.detector = FakeDetector()
    main.app.state.bus = FakeBus()
    # No `with`: lifespan (camera, model) is not started.
    yield TestClient(main.app), zone_file


SQUARE = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.7], [0.1, 0.7]]


def test_get_zone_initially_empty(client):
    c, _ = client
    assert c.get("/zone").json() == {"points": []}


def test_post_zone_saves_applies_and_broadcasts(client):
    c, zone_file = client
    r = c.post("/zone", json={"points": SQUARE})
    assert r.status_code == 200 and r.json() == {"points": SQUARE}
    assert json.loads(zone_file.read_text()) == {"points": SQUARE}
    assert main.app.state.detector.zone.points == [tuple(p) for p in SQUARE]
    assert main.app.state.bus.published == [("zone", {"points": [tuple(p) for p in SQUARE]})]
    assert c.get("/zone").json() == {"points": SQUARE}


def test_saved_zone_survives_reload(client):
    c, _ = client
    c.post("/zone", json={"points": SQUARE})
    assert main.load_zone().points == [tuple(p) for p in SQUARE]


def test_post_empty_clears(client):
    c, zone_file = client
    c.post("/zone", json={"points": SQUARE})
    r = c.post("/zone", json={"points": []})
    assert r.status_code == 200
    assert main.app.state.detector.zone.empty
    assert json.loads(zone_file.read_text()) == {"points": []}
    assert main.load_zone().empty


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [1, 1]],
        [[0, 0], [1.5, 0], [1, 1]],
        [[0, 0], [1, 1], [1, 0], [0, 1]],
    ],
)
def test_invalid_zone_rejected_and_not_saved(client, points):
    c, zone_file = client
    r = c.post("/zone", json={"points": points})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str)
    assert not zone_file.exists()


def test_malformed_body_rejected(client):
    c, _ = client
    assert c.post("/zone", json={"points": [[0.1]]}).status_code == 422
    assert c.post("/zone", json={"pts": []}).status_code == 422
