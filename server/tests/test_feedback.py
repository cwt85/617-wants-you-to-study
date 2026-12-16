"""誤報回報機制：舊 DB 自動補欄、API 標記／取消、後端篩選與分頁。"""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from api.main import create_app
from config import Config
from vision.events import EventStore
from vision.pipeline import Pipeline


def test_legacy_db_migration_adds_feedback_columns(tmp_path):
    """舊版 SQLite（無 false_positive / feedback_label / feedback_note）開啟 EventStore 時應自動補齊欄位。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    db_path = data_dir / "events.db"
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE behavior_events (
            id INTEGER PRIMARY KEY,
            started_at DATETIME,
            ended_at DATETIME,
            person_no INTEGER,
            person_name VARCHAR(64),
            face_person_id INTEGER,
            behavior VARCHAR(8),
            duration_s FLOAT,
            confidence FLOAT,
            description VARCHAR(500),
            snapshot VARCHAR(255),
            alerts_sent INTEGER
        )
        """
    )
    con.execute(
        """
        CREATE TABLE zone_events (
            id INTEGER PRIMARY KEY,
            at DATETIME,
            person_no INTEGER,
            person_name VARCHAR(64),
            face_person_id INTEGER,
            direction VARCHAR(3),
            intrusion BOOLEAN,
            snapshot VARCHAR(255)
        )
        """
    )
    con.execute(
        "INSERT INTO behavior_events (started_at, person_no, behavior, duration_s, confidence, alerts_sent) "
        "VALUES ('2026-12-16 10:00:00', 1, 'B0', 15, 0.85, 1)"
    )
    con.commit()
    con.close()

    store = EventStore(data_dir)
    total, rows = store.list_behaviors()
    assert total == 1
    assert rows[0]["false_positive"] is False
    assert rows[0]["feedback_label"] is None


def test_feedback_api_mark_filter_and_unmark(tmp_path):
    cfg = Config(tmp_path / "cfg.yaml")
    store = EventStore(tmp_path / "data")

    class DummyDet:
        def detect_people(self, frame):
            return []

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    pipe = Pipeline(cfg, store, detector=DummyDet())
    app = create_app(cfg=cfg, pipeline=pipe, autostart=False, password="secret")
    client = TestClient(app)

    # /api/health 未登入也可讀，且只回最小摘要（不洩漏內部元件清單）
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["ok"] is True and "pipeline_running" in body and "components" not in body

    assert client.post("/api/login", json={"password": "secret"}).status_code == 200
    ev1 = store.open_behavior(
        start=1_800_000_000.0, person_no=1, person_name="小明", behavior="B0",
        duration=15, confidence=0.85, description="滑手機", snapshot=None,
    )
    ev2 = store.open_behavior(
        start=1_800_000_100.0, person_no=2, person_name=None, behavior="B0",
        duration=20, confidence=0.85, description="發呆", snapshot=None,
    )

    # 標記 ev2 為誤報
    res = client.patch(
        f"/api/events/{ev2}/feedback",
        json={"false_positive": True, "feedback_label": "讀書用電腦", "feedback_note": "螢幕在畫面外"},
    )
    assert res.status_code == 200
    assert res.json()["false_positive"] is True
    assert res.json()["feedback_label"] == "讀書用電腦"
    assert res.json()["feedback_note"] == "螢幕在畫面外"

    # 不存在的事件回 404
    assert client.patch("/api/events/99999/feedback", json={"false_positive": True}).status_code == 404

    # 篩選僅誤報 vs 排除誤報
    only_fp = client.get("/api/events?false_positive=true").json()
    assert only_fp["total"] == 1 and [x["id"] for x in only_fp["items"]] == [ev2]

    valid = client.get("/api/events?false_positive=false").json()
    assert valid["total"] == 1 and [x["id"] for x in valid["items"]] == [ev1]

    # 取消誤報
    unmark = client.patch(f"/api/events/{ev2}/feedback", json={"false_positive": False}).json()
    assert unmark["false_positive"] is False and unmark["feedback_label"] is None and unmark["feedback_note"] is None
