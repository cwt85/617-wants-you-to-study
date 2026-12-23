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
    """被要求或定時送出之後，一律回「滑手機」（結果時間 = 送出的時間）。"""

    enabled = True

    def __init__(self):
        self.urgent_calls = 0
        self.answered_at = None
        self.invalidated = 0

    def maybe_submit(self, image, people, now, urgent=False):
        if urgent:
            self.urgent_calls += 1
        if self.answered_at is None or now - self.answered_at >= 8.0:
            self.answered_at = now
            return True
        return False

    def get(self, number, now):
        return None if self.answered_at is None else VlmResult("phone", "低頭滑手機", self.answered_at)

    def invalidate(self, number):
        self.invalidated += 1
        self.answered_at = None

    def reset(self):
        pass

    def update_config(self, cfg):
        pass


@pytest.fixture
def setup(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "data_dir": str(tmp_path / "data"),
            "faces": {"enabled": False},
            "gesture": {"enabled": False},
            "behaviors": {"B0_slacking": None, "B1_phone": 10},
        }),
        encoding="utf-8",
    )
    cfg = Config(cfg_path)
    store = EventStore(cfg.data_dir())
    pipe = Pipeline(cfg, store, detector=FakeDetector())
    pipe.vlm = FakeVlm()
    return cfg, store, pipe


def feed(pipe, seconds, start=1_800_000_000.0, fps=5, brightness=120):
    image = np.full((480, 640, 3), brightness, np.uint8)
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


def test_faces_api(setup):
    cfg, store, pipe = setup
    fs = pipe.face_store
    emb = np.ones(128, np.float32) / np.sqrt(128)
    face = np.zeros((112, 112, 3), np.uint8)
    a, _ = fs.create_person(1.0)
    b, _ = fs.create_person(2.0)
    fs.add_sample(a, 1.0, 0.9, emb, face)
    fs.add_sample(b, 2.0, 0.8, emb, face)

    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.get("/api/faces").status_code == 401
    client.post("/api/login", json={"password": "pw"})

    items = client.get("/api/faces").json()["items"]
    assert len(items) == 2
    photo = items[0]["photos"][0]["image"]
    assert client.get(f"/api/face-images/{photo}").status_code == 200
    assert client.get("/api/face-images/../events.db").status_code == 404

    assert client.patch(f"/api/faces/{a}", json={"name": "小明"}).status_code == 200
    assert client.post("/api/faces/merge", json={"target": a, "sources": [b]}).status_code == 200
    items = client.get("/api/faces").json()["items"]
    assert [(x["display"], x["samples"]) for x in items] == [("小明", 2)]
    assert client.post("/api/faces/merge", json={"target": a, "sources": [b]}).status_code == 400

    sample = items[0]["photos"][0]["id"]
    assert client.delete(f"/api/faces/samples/{sample}").status_code == 200
    assert client.delete(f"/api/faces/{a}").status_code == 200
    assert client.get("/api/faces").json()["items"] == []


def test_dark_frame_skips_detection(setup):
    """關燈後平均亮度低於 min_brightness，應跳過偵測且不產生人與事件。"""
    _, store, pipe = setup
    events = feed(pipe, 2, brightness=5)
    assert events == []
    assert pipe.state()["people"] == []
    assert store.list_behaviors()[0] == 0


def test_posture_change_stops_b0_timer(tmp_path):
    """B0 白名單摸魚計時中，一旦人大幅移動（站起離開）應立刻撤銷 VLM 標籤停止讀條。"""

    class MovingDetector:
        def __init__(self):
            self.box = (100.0, 100.0, 220.0, 300.0)

        def detect_people(self, frame):
            return [person(phone_pose(), track_id=1, number=None, box=self.box)]

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "data_dir": str(tmp_path / "data"),
            "faces": {"enabled": False},
            "analysis": {"grace_seconds": 1.0},
            "behaviors": {"B0_slacking": 12, "B1_phone": None},
        }),
        encoding="utf-8",
    )
    cfg = Config(cfg_path)
    store = EventStore(cfg.data_dir())
    det = MovingDetector()
    pipe = Pipeline(cfg, store, detector=det)
    vlm = FakeVlm()
    pipe.vlm = vlm
    img = np.full((480, 640, 3), 120, np.uint8)

    # 先靜止滑手機 3 秒 → 讀條順利累計
    for i in range(15):
        pipe.process(Frame(image=img, timestamp=1000.0 + i * 0.2))
    assert pipe.state()["people"][0]["behaviors"]["B0"] >= 2.0

    # 人突然大幅移位（站起來走掉）→ 立刻 invalidate VLM 標籤
    det.box = (400.0, 80.0, 520.0, 380.0)
    # 停掉 FakeVlm 自動回 phone，模擬下一輪還沒回來
    vlm.maybe_submit = lambda *a, **k: False
    pipe.process(Frame(image=img, timestamp=1003.2))
    assert vlm.invalidated == 1
    assert vlm.answered_at is None


def test_alert_requires_recognized_face(setup):
    """認出臉才計時與警報，沒命名的代號也算；沒認出臉只顯示描述。"""
    cfg, store, pipe = setup
    cfg.update({"faces": {"enabled": True}})
    face = {"id": None}

    def identify(image, people, now):
        for p in people:
            p.face_id = face["id"]
            p.name = f"P{face['id']:03d}" if face["id"] else None

    pipe.faces.identify = identify
    assert feed(pipe, 20) == []
    state = pipe.state()["people"][0]
    assert state["behaviors"] == {} and state["activity"] == "滑手機"
    assert store.list_behaviors()[0] == 0

    face["id"] = 7
    events = feed(pipe, 12, start=1_800_000_020.0)
    assert [e.action.value for e in events] == ["trigger"]
    assert store.list_behaviors()[1][0]["person_name"] == "P007"

    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    client.post("/api/login", json={"password": "pw"})
    assert client.put("/api/config", json={"alerts": {"require_face": "yes"}}).status_code == 400


def test_uncertain_identity_alerts_with_number_only(setup):
    """身分不確定時警報照發，但只寫編號、不標人，紀錄也不掛名字。"""
    cfg, store, pipe = setup
    cfg.update({"faces": {"enabled": True}})
    sent, asked = [], []
    pipe.notifier.send_photo = lambda image, text, tag=None: sent.append((text, tag))
    pipe.telegram.mention = lambda pid, label: asked.append(pid) or (f"@{label}" if pid else None)

    def identify(image, people, now):
        for p in people:
            p.face_id, p.name, p.named, p.uncertain = 7, "小明", True, True

    pipe.faces.identify = identify
    events = feed(pipe, 12)
    assert [e.action.value for e in events] == ["trigger"]
    text, tag = sent[0]
    assert "#1" in text and "小明" not in text and tag is None and set(asked) == {None}
    row = store.list_behaviors()[1][0]
    assert row["person_name"] is None and row["face_person_id"] is None
    shown = pipe.state()["people"][0]
    assert shown["label"] == "小明？" and shown["uncertain"] is True


@pytest.mark.parametrize("result", [
    VlmResult("empty", "無人", 0.0),
    VlmResult("phone", "滑手機", 0.0, confirmed=False),
])
def test_empty_box_or_single_answer_never_alerts(setup, result):
    from dataclasses import replace

    _, store, pipe = setup
    pipe.vlm.get = lambda number, now: replace(result, timestamp=now)
    assert feed(pipe, 20) == []
    assert store.list_behaviors()[0] == 0
    assert pipe.state()["people"][0]["empty"] is (result.activity == "empty")
