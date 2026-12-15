"""整合測試：用假的偵測器跑完整流程（不載入任何模型），再透過 API 查結果。"""

import numpy as np
import pytest
import yaml
from conftest import person, phone_pose
from fastapi.testclient import TestClient

from api.main import create_app
from config import Config
from vision.events import EventStore
from vision.pipeline import Pipeline
from vision.types import Frame
from vision.vlm import VlmResult


class FakeDetector:
    """每張都回傳同一個在滑手機的人。"""

    def detect_people(self, frame):
        return [person(phone_pose(), track_id=7, number=None)]

    def detect_objects(self, frame):
        return []

    def reset_tracking(self):
        pass


class FakeVlm:
    """被要求確認之後，一律回「滑手機」（結果時間 = 送出的時間）。"""

    enabled = True

    def __init__(self):
        self.urgent_calls = 0
        self.answered_at = None

    def maybe_submit(self, image, people, now, urgent=False):
        if urgent:
            self.urgent_calls += 1
            self.answered_at = now
        return urgent

    def get(self, number, now):
        return None if self.answered_at is None else VlmResult("phone", "低頭滑手機", self.answered_at)

    def reset(self):
        pass

    def update_config(self, cfg):
        pass


@pytest.fixture
def setup(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"data_dir": str(tmp_path / "data")}), encoding="utf-8")
    cfg = Config(cfg_path)
    store = EventStore(cfg.data_dir())
    pipe = Pipeline(cfg, store, detector=FakeDetector())
    pipe.vlm = FakeVlm()
    return cfg, store, pipe


def feed(pipe, seconds, start=1_800_000_000.0, fps=5):
    image = np.zeros((480, 640, 3), np.uint8)
    events = []
    for i in range(int(seconds * fps)):
        events += pipe.process(Frame(image=image, timestamp=start + i / fps))
    return events


def test_pipeline_triggers_and_records(setup):
    cfg, store, pipe = setup
    events = feed(pipe, 12)
    assert [e.action.value for e in events] == ["trigger"]
    total, items = store.list_behaviors()
    assert total == 1
    ev = items[0]
    assert ev["behavior"] == "B1" and ev["person_no"] == 1 and ev["ended_at"] is None
    assert ev["snapshot"] and store.snapshot_path(ev["snapshot"]) is not None
    assert pipe.latest_jpeg() is not None
    state = pipe.state()
    assert state["people"][0]["label"] == "#1"
    assert state["people"][0]["behaviors"]["B1"] >= 10
    assert pipe.vlm.urgent_calls > 0  # 有候選時會要求立刻確認


def test_api(setup):
    cfg, store, pipe = setup
    feed(pipe, 12)
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200

    data = client.get("/api/events").json()
    assert data["total"] == 1
    snap = data["items"][0]["snapshot"]
    r = client.get(f"/api/snapshots/{snap}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get("/api/snapshots/../config.yaml").status_code == 404

    assert client.get("/api/state").json()["people"][0]["number"] == 1
    assert client.get("/api/snapshot.jpg").status_code == 200

    # 改門檻 → 寫回 config.yaml 並立即生效
    r = client.put("/api/config", json={"behaviors": {"B1_phone": 20}})
    assert r.status_code == 200
    assert yaml.safe_load(cfg.path.read_text(encoding="utf-8"))["behaviors"]["B1_phone"] == 20
    assert pipe.thresholds["B1"] == 20

    assert client.put("/api/config", json={"behaviors": {"B1_phone": -1}}).status_code == 400
    assert client.put("/api/config", json={"zones": {"entrance": [[0, 0], [2, 0], [1, 1]]}}).status_code == 400
    assert client.put("/api/config", json={"web": {"port": 1}}).status_code == 400


def test_auth(setup):
    cfg, store, pipe = setup
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))

    assert client.get("/api/session").json() == {"authenticated": False}
    for path in ("/api/state", "/api/events", "/api/config", "/api/snapshot.jpg", "/api/stream.mjpg", "/openapi.json"):
        assert client.get(path).status_code == 401, path
    assert client.put("/api/config", json={"behaviors": {"B1_phone": 20}}).status_code == 401

    assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    assert client.get("/api/session").json() == {"authenticated": True}
    assert client.get("/api/state").status_code == 200

    client.post("/api/logout")
    assert client.get("/api/state").status_code == 401

    # 偽造的 cookie 無效
    client.cookies.set("moli_session", "1800000000.deadbeef")
    assert client.get("/api/state").status_code == 401


def test_auth_lockout(setup):
    cfg, store, pipe = setup
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    for _ in range(10):
        assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert client.post("/api/login", json={"password": "pw"}).status_code == 429


def test_requires_password(setup):
    cfg, store, pipe = setup
    with pytest.raises(RuntimeError):
        create_app(cfg, pipe, autostart=False, password="")
