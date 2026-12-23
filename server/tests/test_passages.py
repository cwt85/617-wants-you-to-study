"""開門紀錄：分段、截圖挑選、人工確認、場域人數與自動清理。"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from conftest import person, upright
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.main import create_app
from config import Config
from vision.events import EventStore
from vision.pipeline import Pipeline
from vision.types import Frame
from vision.zones import ZoneEvent
from vision.zones.passages import PassageEvent, PassageRecorder

IMAGE = np.full((90, 120, 3), 120, np.uint8)
T0 = datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc)


def ts(minutes):
    return (T0 + timedelta(minutes=minutes)).timestamp()


def play(rec, end, opens, events=(), step=0.2, start=0.0):
    """opens = [(開, 關)]；events = [(寫入時間, 方向, 事件時間)]。"""
    done, pending = [], sorted(events)
    for i in range(int((end - start) / step) + 1):
        now = start + i * step
        due = []
        while pending and pending[0][0] <= now:
            _, direction, at = pending.pop(0)
            due.append(PassageEvent(len(pending), direction, at))
        done += rec.update(now, any(a <= now < b for a, b in opens), IMAGE, due)
    return done


def counts(passages):
    return [(p.count("in"), p.count("out")) for p in passages]


def test_late_exit_belongs_to_its_own_opening():
    # 第一次的離場在追蹤跟丟後（第二次開門之後）才寫入
    done = play(PassageRecorder(14), 60, [(10, 14), (20, 24)], [(21.5, "out", 11), (22, "in", 22)])
    assert counts(done) == [(0, 1), (1, 0)]


def test_flicker_is_merged_and_blip_is_dropped():
    done = play(PassageRecorder(14), 60, [(5, 5.3), (20, 22), (22.8, 25)])
    assert [round(p.opened_at) for p in done] == [20]


def test_opening_split_by_person_in_doorway_is_joined():
    """開門途中被人擋住切成兩筆，前一筆沒有人進出就併入下一筆。"""
    done = play(PassageRecorder(14), 60, [(10, 12), (16, 20)], [(28, "out", 17)])
    assert counts(done) == [(0, 1)]
    assert round(done[0].opened_at) == 10 and done[0].shots[0].timestamp < 10


def test_opening_with_nobody_is_kept_when_next_is_not_close():
    done = play(PassageRecorder(14), 60, [(10, 12), (18, 20)], [(28, "out", 19)])
    assert counts(done) == [(0, 0), (0, 1)]


def test_door_held_open_is_split():
    done = play(PassageRecorder(14), 800, [(10, 700)], [(400, "in", 400)], step=0.5)
    assert counts(done) == [(0, 0), (1, 0)]  # 第三段沒有人進出，不留紀錄


def test_stream_gap_does_not_join_openings():
    rec = PassageRecorder(14)
    play(rec, 12, [(10, 99)])
    done = play(rec, 130, [(100, 104)], start=100)
    assert [round(p.opened_at) for p in done] == [10, 100]


def test_shots_cover_before_event_and_after():
    p = play(PassageRecorder(14), 40, [(10, 14)], [(21, "out", 11)])[0]
    shots = [s.timestamp for s in PassageRecorder.pick_shots(p)]
    assert len(shots) == PassageRecorder.KEEP_SHOTS and shots == sorted(shots)
    assert shots[0] < 7 and shots[-1] > 15 and min(abs(t - 11) for t in shots) < 0.4


def test_long_opening_keeps_memory_bounded():
    rec = PassageRecorder(14)
    play(rec, 250, [(1, 999)], [(30, "in", 30)])
    shots = rec._active[0].shots
    assert len(shots) <= rec.MAX_SHOTS and min(abs(s.timestamp - 30) for s in shots) < 0.4
    assert len(rec.flush()) == 1 and rec.flush() == []


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "data")
    s.init_occupancy(T0)
    return s


def add(store, minutes, *directions):
    events = [(store.add_zone_event(ts=ts(minutes), person_no=1, person_name="小明", direction=d), d) for d in directions]
    return store.add_passage(opened_at=ts(minutes) - 2, closed_at=ts(minutes) + 2, events=events,
                             photos=[(ts(minutes), b"a"), (ts(minutes) + 1, b"b")])


def test_only_unclear_openings_need_review(store):
    add(store, 1, "in", "in")
    add(store, 2)
    add(store, 3, "in", "out")
    total, items = store.list_passages()
    assert total == 3 and [i["status"] for i in items] == ["pending", "pending", "auto"]
    assert [i["reasons"] for i in items] == [["mixed"], ["nobody"], []]
    assert items[2]["events"][0] == {"direction": "in", "person_no": 1, "person_name": "小明",
                                     "unswiped": False}
    assert store.pending_passages() == store.list_passages(pending_only=True)[0] == 2


def test_review_adjusts_occupancy_and_keeps_events(store):
    pid = add(store, 1, "in")
    assert store.review_passage(pid, 3, 0, ts=ts(5))["status"] == "reviewed"
    assert store.occupancy() == 3 and store.list_zone_events()[0] == 1
    store.review_passage(pid, 0, 1, ts=ts(6))
    assert store.occupancy() == -1
    store.review_passage(pid, None, None, ts=ts(7))
    assert store.occupancy() == 1
    assert store.review_passage(999, 1, 0, ts=ts(8)) is None


def test_accuracy_counts_reviewed_only(store):
    a, b = add(store, 1, "in"), add(store, 2, "out")
    add(store, 3, "in")
    store.review_passage(a, 1, 0, ts=ts(5))
    store.review_passage(b, 0, 2, ts=ts(5))
    assert store.passage_accuracy() == {"reviewed": 2, "correct": 1}


def test_manual_correction_settles_earlier_openings(store):
    pid = add(store, 1)
    item = store.correct_occupancy(5, ts=ts(10))
    assert store.pending_passages() == 0
    assert store.review_passage(pid, 2, 0, ts=ts(11))["affects_occupancy"] is False
    assert store.occupancy() == 5  # 實際數過的人數已包含這次
    later = add(store, 12)
    store.review_passage(later, 1, 0, ts=ts(13))
    assert store.occupancy() == 6
    store.undo_occupancy(item["id"], ts=ts(14))
    assert store.occupancy() == 3


def test_photos_expire_before_records(store):
    pid = add(store, 1, "in")
    store.review_passage(pid, 2, 0, ts=ts(2))
    rel = store.list_passages()[1][0]["photos"][0]
    assert store.snapshot_path(rel).read_bytes() == b"a"
    store.cleanup(passage_photo_days=7, now=T0 + timedelta(days=6))
    assert store.snapshot_path(rel)
    store.cleanup(passage_photo_days=7, now=T0 + timedelta(days=8))
    assert store.snapshot_path(rel) is None and store.list_passages()[1][0]["photos"] == []
    store.cleanup(event_days=30, now=T0 + timedelta(days=31))
    assert store.list_passages()[0] == 0 and store.occupancy() == 2


def test_existing_database_is_migrated(tmp_path):
    s = EventStore(tmp_path / "data")
    with s.engine.begin() as conn:
        conn.execute(text("DROP TABLE door_passages"))
        conn.execute(text("DROP INDEX ix_zone_events_passage_id"))
        conn.execute(text("ALTER TABLE zone_events DROP COLUMN passage_id"))
    s = EventStore(tmp_path / "data")
    add(s, 1, "in")
    assert s.list_passages()[1][0]["events"]


def test_pipeline_and_api(tmp_path):
    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"vlm": {"enabled": False}, "faces": {"enabled": False}, "gesture": {"enabled": False},
                "zones": {"entrance": [[0.7, 0.2], [0.9, 0.2], [0.9, 0.9]]}})
    store = EventStore(tmp_path / "data")
    pipe = Pipeline(cfg, store, detector=object())
    pipe.door_sensor.update = lambda image, people, polygon, now, extra: 10 <= now - T0.timestamp() < 13
    for i in range(200):
        pipe._handle_zones([], [], (120, 90), T0.timestamp() + i * 0.2, IMAGE, {})

    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.get("/api/passages").status_code == 401
    client.post("/api/login", json={"password": "pw"})
    body = client.get("/api/passages").json()
    assert body["total"] == 1 and len(body["items"][0]["photos"]) == 6
    assert client.get(f"/api/snapshots/{body['items'][0]['photos'][0]}").status_code == 200
    url = f"/api/passages/{body['items'][0]['id']}/review"
    for bad in ({"count_in": -1, "count_out": 0}, {"count_in": 1}, {"count_in": None, "count_out": None}):
        assert client.put(url, json=bad).status_code == 422
    assert client.put(url, json={"count_in": 2, "count_out": 0}).json()["count_in"] == 2
    assert client.get("/api/passages").json()["accuracy"] == {"reviewed": 1, "correct": 0}
    assert client.delete(url).json()["count_in"] is None
    assert client.put("/api/passages/999/review", json={"count_in": 0, "count_out": 0}).status_code == 404
    assert client.put("/api/config", json={"zones": {"passage_photo_days": -1}}).status_code == 400
    assert "pending_passages" in client.get("/api/state").json()


def test_unswiped_opening_needs_review_until_marked_false(store):
    add(store, 1, "out")
    event = store.list_zone_events()[1][0]["id"]
    store.mark_intrusion(event)  # 沒接刷卡來源時的標記不列入待確認
    assert store.pending_passages() == 0
    store.mark_intrusion(event, verified=True)
    item = store.list_passages(pending_only=True)[1][0]
    assert item["reasons"] == ["no_swipe"] and store.occupancy() == -1
    store.set_zone_feedback(event, false_positive=True)
    assert store.pending_passages() == 0


@pytest.mark.parametrize("swipe_at, connected, flagged", [(5, True, False), (None, True, True), (None, False, False)])
def test_exit_is_checked_but_never_alerted(tmp_path, swipe_at, connected, flagged):
    cfg = Config(tmp_path / "cfg.yaml")
    source = {"type": "file", "path": str(tmp_path / "swipes.txt")} if connected else {"type": "none"}
    cfg.update({"vlm": {"enabled": False}, "faces": {"enabled": False}, "gesture": {"enabled": False},
                "zones": {"entrance": [[0.7, 0.2], [0.9, 0.2], [0.9, 0.9]], "swipe_source": source,
                          "intrusion_alert": True}})
    if swipe_at is not None:
        (tmp_path / "swipes.txt").write_text((T0 + timedelta(seconds=swipe_at)).isoformat())
    store = EventStore(tmp_path / "data")
    pipe = Pipeline(cfg, store, detector=object())
    sent = []
    pipe.notifier.send_photos = lambda *a: sent.append(a)
    pipe.door_sensor.update = lambda image, people, polygon, now, extra: 6 <= now - T0.timestamp() < 9
    events = {85: [ZoneEvent("out", 1, T0.timestamp() + 7)]}
    for i in range(200):
        pipe.counter.update = lambda *a, i=i: events.get(i, [])
        pipe._handle_zones([], [], (120, 90), T0.timestamp() + i * 0.2, IMAGE, {})
    item = store.list_passages()[1][0]
    assert item["auto_out"] == 1 and item["reasons"] == (["no_swipe"] if flagged else [])
    assert store.list_zone_events()[1][0]["intrusion"] is flagged and sent == []


def lights_off_pipeline(tmp_path, dark_level):
    """門邊的人在第 8 秒關燈，第 9～12 秒開門，第 10 秒離開。"""

    class Detector:
        def detect_people(self, frame):
            self.levels.append(float(frame.image.mean()))
            t = frame.timestamp - T0.timestamp()
            return [person(upright(), track_id=1, number=None, box=(360, 150, 460, 460))] if t < 10 else []

        def detect_objects(self, frame):
            return []

    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"vlm": {"enabled": False}, "faces": {"enabled": False}, "gesture": {"enabled": False},
                "analysis": {"min_brightness": 30, "idle_fps": 0},
                "zones": {"entrance": [[0.7, 0.1], [0.9, 0.1], [0.9, 0.9], [0.7, 0.9]]}})
    store, det = EventStore(tmp_path / "data"), Detector()
    det.levels = []
    store.init_occupancy(T0)
    pipe = Pipeline(cfg, store, detector=det)
    for i in range(200):
        t = i * 0.2
        image = np.full((480, 640, 3), 140, np.uint8)
        if 9 < t < 12:
            for x in range(450, 580, 8):
                image[40:440, x:x + 4] = 46
        if t >= 8:
            image = (image * (dark_level / 140)).astype(np.uint8)
        pipe.process(Frame(image=image, timestamp=T0.timestamp() + t))
        if i == 100:
            state = pipe.state()
    return store, det, state


def test_exit_after_lights_off_is_counted(tmp_path):
    store, det, state = lights_off_pipeline(tmp_path, 25)
    assert [z["direction"] for z in store.list_zone_events()[1]] == ["out"]
    assert store.list_passages()[1][0]["status"] == "auto"
    assert min(det.levels) > 80  # 偵測用的是提亮後的畫面
    assert state["schedule_reason"] == "dark" and state["monitoring_active"] is False


def test_exit_in_total_darkness_asks_for_review(tmp_path):
    store, _, state = lights_off_pipeline(tmp_path, 8)
    assert store.list_zone_events()[0] == 0
    total, items = store.list_passages()
    assert total == 1 and items[0]["status"] == "pending" and items[0]["photos"]
    assert state["schedule_reason"] == "too_dark"
