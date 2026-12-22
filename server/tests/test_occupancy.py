"""場域人數：跨日延續、手動修正、復原與自動清理。"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.main import create_app
from config import Config
from vision.events import EventStore
from vision.pipeline import Pipeline
from vision.types import Frame

T0 = datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc)


def zone(store, direction, minutes):
    store.add_zone_event(ts=(T0 + timedelta(minutes=minutes)).timestamp(), person_no=1, person_name=None,
                         direction=direction)


def ts(minutes):
    return (T0 + timedelta(minutes=minutes)).timestamp()


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "data")
    s.init_occupancy(T0)
    return s


def test_starts_from_base_and_ignores_older_events(store):
    zone(store, "out", -5)
    zone(store, "in", 1)
    zone(store, "in", 2)
    assert store.occupancy() == 2
    store.init_occupancy(T0 + timedelta(minutes=10))  # 重新啟動不會移動起算點
    assert store.occupancy() == 2


def test_overnight_stay_does_not_go_negative(store):
    zone(store, "in", 1)
    zone(store, "out", 24 * 60)
    assert store.occupancy() == 0


def test_correction_keeps_events_and_continues_counting(store):
    for m in (1, 2, 3):
        zone(store, "in", m)
    item = store.correct_occupancy(5, ts=ts(10), note=" 實際數過 ")
    assert (item["before"], item["count"], item["note"]) == (3, 5, "實際數過")
    assert store.occupancy() == 5
    zone(store, "in", 11)
    zone(store, "out", 12)
    zone(store, "out", 13)
    assert store.occupancy() == 4
    assert store.list_zone_events()[0] == 6


def test_late_written_exit_before_correction_is_not_subtracted_again(store):
    store.correct_occupancy(4, ts=ts(10))
    zone(store, "out", 9.9)  # 修正前就離開，跟丟時間過後才寫入
    assert store.occupancy() == 4


def test_undo_only_latest_and_keeps_record(store):
    zone(store, "in", 1)
    first = store.correct_occupancy(5, ts=ts(10))
    second = store.correct_occupancy(8, ts=ts(20))
    zone(store, "in", 21)
    assert store.undo_occupancy(first["id"], ts=ts(22)) is None
    assert store.undo_occupancy(second["id"], ts=ts(22))["undone_at"]
    assert store.occupancy() == 6
    assert store.undo_occupancy(first["id"], ts=ts(23))
    assert store.occupancy() == 2
    total, items = store.list_occupancy_corrections()
    assert total == 2 and all(i["undone_at"] for i in items)
    assert store.undo_occupancy(first["id"], ts=ts(24)) is None


def test_cleanup_of_old_events_keeps_occupancy(store):
    zone(store, "in", 1)
    zone(store, "in", 2)
    item = store.correct_occupancy(5, ts=ts(10))
    zone(store, "out", 11)
    zone(store, "in", 60 * 24 * 40)
    store.cleanup(event_days=30, now=T0 + timedelta(days=41))
    assert store.list_zone_events()[0] == 1
    assert store.occupancy() == 5
    store.undo_occupancy(item["id"], ts=ts(60 * 24 * 41))
    assert store.occupancy() == 2


def test_existing_database_gets_table(tmp_path):
    s = EventStore(tmp_path / "data")
    with s.engine.begin() as conn:
        conn.execute(text("DROP TABLE occupancy_bases"))
    s = EventStore(tmp_path / "data")
    s.init_occupancy(T0)
    assert s.occupancy() == 0


class EmptyDetector:
    def detect_people(self, frame):
        return []

    def detect_objects(self, frame):
        return []

    def reset_tracking(self):
        pass


def test_api_and_day_reset(tmp_path):
    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"vlm": {"enabled": False}, "faces": {"enabled": False}, "gesture": {"enabled": False}})
    store = EventStore(tmp_path / "data")
    pipe = Pipeline(cfg, store, detector=EmptyDetector())
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    url = "/api/occupancy/corrections"
    assert client.post(url, json={"count": 3}).status_code == 401
    client.post("/api/login", json={"password": "pw"})

    for bad in (-1, 1000, 1.5, None, "x"):
        assert client.post(url, json={"count": bad}).status_code == 422
    first = client.post(url, json={"count": 3, "note": "起點"}).json()
    second = client.post(url, json={"count": 6}).json()
    assert client.get("/api/state").json()["occupancy"] == 6
    assert [i["id"] for i in client.get(url).json()["items"]] == [second["id"], first["id"]]

    # 跨日只歸零今日進出，場域人數延續
    image = np.full((120, 160, 3), 120, np.uint8)
    day = datetime(2026, 12, 16, 15, 59, 58, tzinfo=timezone.utc).timestamp()  # 台北 23:59:58
    pipe.process(Frame(image=image, timestamp=day))
    pipe.counter.count_in = 4
    pipe.process(Frame(image=image, timestamp=day + 4))
    assert pipe.counter.count_in == 0
    assert client.get("/api/state").json()["occupancy"] == 6

    assert client.post(f"{url}/{first['id']}/undo").status_code == 409
    assert client.post(f"{url}/{second['id']}/undo").status_code == 200
    assert client.get("/api/state").json()["occupancy"] == 3
    assert Pipeline(cfg, store, detector=EmptyDetector())._occupancy == 3  # 重新啟動後延續
