"""中指手勢辨識、骨架繪製、已命名人臉門檻與 Web 開門狀態測試。"""

from __future__ import annotations

import math
import os
import threading

import numpy as np
import pytest
import yaml
from conftest import person, upright
from fastapi.testclient import TestClient

from api.main import create_app
from config import Config
from vision.events import EventStore
from vision.faces import FaceIdentifier
from vision.faces.store import FaceStore
from vision.gesture import (
    DetectedHand,
    GestureRecognizer,
    GestureTrigger,
    draw_hand_skeletons,
    draw_pose_skeleton,
    is_middle_finger,
)
from vision.pipeline import Pipeline
from vision.types import L_ELBOW, L_WRIST, R_ELBOW, R_WRIST, Frame


def _make_hand(
    *,
    index_up: bool = False,
    middle_up: bool = True,
    ring_up: bool = False,
    pinky_up: bool = False,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """建立 21 點合成手部骨架（預設為直立比中指），可旋轉任意角度。"""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (100, 200, 0)  # wrist

    # thumb (1-4)
    pts[1] = (82, 182, 0)
    pts[2] = (72, 165, 0)
    pts[3] = (80, 152, 0)
    pts[4] = (92, 148, 0)

    def _finger(base_idx: int, x: float, extended: bool) -> None:
        pts[base_idx] = (x, 145, 0)  # MCP (palm_len = 55)
        if extended:
            pts[base_idx + 1] = (x, 115, 0)
            pts[base_idx + 2] = (x, 90, 0)
            pts[base_idx + 3] = (x, 65, 0)
        else:
            pts[base_idx + 1] = (x, 132, 0)
            pts[base_idx + 2] = (x, 146, 0)
            pts[base_idx + 3] = (x, 156, 0)

    _finger(5, 84, index_up)
    _finger(9, 100, middle_up)
    _finger(13, 116, ring_up)
    _finger(17, 130, pinky_up)

    if angle_deg != 0.0:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        origin = pts[0, :2].copy()
        pts[:, :2] = (pts[:, :2] - origin) @ rot.T + origin
    return pts


def test_is_middle_finger_geometry():
    # 直立與旋轉 35 度、-45 度的中指都能正確辨識
    assert is_middle_finger(_make_hand(middle_up=True)) is True
    assert is_middle_finger(_make_hand(middle_up=True, angle_deg=35)) is True
    assert is_middle_finger(_make_hand(middle_up=True, angle_deg=-45)) is True

    # 握拳、全張、比 YA、食指指人皆不可誤判為中指
    assert is_middle_finger(_make_hand(middle_up=False)) is False
    assert is_middle_finger(_make_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True)) is False
    assert is_middle_finger(_make_hand(index_up=True, middle_up=True)) is False
    assert is_middle_finger(_make_hand(index_up=True, middle_up=False)) is False


class _FakeHandModels:
    def __init__(self, landmarks: np.ndarray | None):
        self.landmarks = landmarks

    def detect_hands(self, roi: np.ndarray):
        if self.landmarks is None:
            return []
        return [((10.0, 10.0, 90.0, 90.0), self.landmarks.copy(), 0.95)]


def test_gesture_requires_named_face_and_two_hits():
    img = np.full((480, 640, 3), 120, np.uint8)
    rec = GestureRecognizer(
        cfg={
            "enabled": True,
            "interval_seconds": 0.0,
            "cooldown_seconds": 8.0,
            "display_seconds": 5.0,
            "require_named_face": True,
        },
        models_factory=lambda: _FakeHandModels(_make_hand(middle_up=True)),
    )

    # 1) 未命名人員（P001）比中指：會標示 unnamed，不觸發開門
    p_unnamed = person(upright(), track_id=1, number=1)
    p_unnamed.face_id = 1
    p_unnamed.name = "P001"
    p_unnamed.named = False
    assert rec.update(img, [p_unnamed], 100.0) == []
    assert rec.update(img, [p_unnamed], 101.0) == []
    assert rec.status_of(1).status == "unnamed"
    assert rec.door_open_state(101.0)["door_open"] is False

    # 2) 已輸入自訂姓名並辨識到：最近 3 次檢查有 2 次認到就觸發開門
    p_named = person(upright(), track_id=2, number=2)
    p_named.face_id = 2
    p_named.name = "小明"
    p_named.named = True
    assert rec.update(img, [p_named], 190.0) == []
    assert rec.update(img, [p_named], 191.0) == []
    assert rec.status_of(2).status == "unverified"  # 還沒用臉確認是本人
    rec.reset()
    p_named.face_verified = True
    assert rec.update(img, [p_named], 200.0) == []
    assert rec.status_of(2).status == "holding"
    assert rec.door_open_state(200.0)["door_open"] is False

    triggers = rec.update(img, [p_named], 200.5)
    assert len(triggers) == 1
    assert triggers[0].person_name == "小明"
    st = rec.door_open_state(200.5)
    assert st["door_open"] is True
    assert st["door_open_by"] == "小明"
    assert len(st["recent"]) == 1

    # 冷卻期間不重複觸發
    assert rec.update(img, [p_named], 202.0) == []
    assert len(rec.door_open_state(202.0)["recent"]) == 1

    # 超過 display_seconds（5s）但仍在 cooldown（8s）內：Web 開門結束，個人狀態不應再誤標 door_open
    assert rec.update(img, [p_named], 206.0) == []
    assert rec.door_open_state(206.0)["door_open"] is False
    assert rec.status_of(2).status != "door_open"


def test_face_store_named_ids_and_reload(tmp_path):
    store = EventStore(tmp_path / "data")
    fstore = FaceStore(store)
    pid, code = fstore.create_person(1000.0)
    assert code == "P001"
    assert fstore.named_ids() == set()

    ident = FaceIdentifier({"enabled": True}, fstore)
    assert pid not in ident._named_ids

    assert fstore.rename(pid, "測試同學") is True
    assert fstore.named_ids() == {pid}
    ident.reload()
    assert pid in ident._named_ids


def test_pipeline_and_api_gesture_display_and_skeleton_toggle(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "data_dir": str(tmp_path / "data"),
            "faces": {"enabled": False},
            "gesture": {
                "enabled": True,
                "show_skeleton": True,
                "interval_seconds": 0.0,
                "display_seconds": 6.0,
                "require_named_face": True,
            },
            "behaviors": {"B0_slacking": None},
        }),
        encoding="utf-8",
    )
    cfg = Config(cfg_path)
    store = EventStore(cfg.data_dir())

    class _NamedDetector:
        def detect_people(self, frame):
            p = person(upright(), track_id=9, number=None)
            p.face_id = 5
            p.name = "王大明"
            p.named = p.face_verified = True
            return [p]

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    pipe = Pipeline(cfg, store, detector=_NamedDetector())
    pipe.gesture = GestureRecognizer(
        cfg.get("gesture"),
        models_factory=lambda: _FakeHandModels(_make_hand(middle_up=True)),
    )

    img = np.full((480, 640, 3), 120, np.uint8)
    pipe.process(Frame(image=img, timestamp=1_800_000_000.0))
    pipe.process(Frame(image=img, timestamp=1_800_000_000.5))

    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200

    st = client.get("/api/state").json()
    assert st["gesture"]["door_open"] is True
    assert st["gesture"]["door_open_by"] == "王大明"
    assert st["gesture"]["show_skeleton"] is True
    assert st["people"][0]["named"] is True
    assert st["people"][0]["gesture_status"] == "door_open"

    # 透過 API 切換骨架顯示開關
    res = client.put("/api/config", json={"gesture": {"show_skeleton": False}})
    assert res.status_code == 200
    assert client.get("/api/state").json()["gesture"]["show_skeleton"] is False


def test_draw_skeletons_does_not_crash():
    img = np.zeros((480, 640, 3), np.uint8)
    p = person(upright(), track_id=1, number=1)
    draw_pose_skeleton(img, [p])
    draw_hand_skeletons(img, [DetectedHand(1, (60, 60, 140, 210), _make_hand(middle_up=True), 0.9, True)])
    assert int(img.sum()) > 0


@pytest.mark.parametrize("enabled, named, connected, error, result, asked", [
    (False, True, True, None, None, 0),
    (True, True, True, None, "opened", 1),
    (True, True, True, RuntimeError("HTTP 403"), "failed", 1),
    (True, False, True, None, "failed", 0),
    (True, True, False, None, "failed", 0),
])
def test_gesture_unlock_only_for_named_people(tmp_path, enabled, named, connected, error, result, asked):
    class Client:
        configured = connected
        reasons: list[str] = []

        def unlock(self, reason):
            self.reasons.append(reason)
            if error:
                raise error

    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"faces": {"enabled": False}, "gesture": {"unlock_door": enabled}})
    pipe = Pipeline(cfg, EventStore(tmp_path / "data"), detector=object())
    client = Client()
    client.reasons = []
    pipe.intrusion.source = type("Source", (), {"client": client})()
    trigger = GestureTrigger(100.0, 1, "王大明", 5, named)
    pipe.gesture._recent = [{"timestamp": 100.0, "unlock": None}]
    pipe._open_by_gesture(trigger)
    for t in threading.enumerate():
        if t.name == "gesture-unlock":
            t.join(2)
    assert pipe.gesture._recent[0]["unlock"] == result
    assert client.reasons == ["手勢開門：王大明"] * asked


def _named(raised: bool = False):
    p = person(upright(), track_id=1, number=1)
    p.name, p.face_id, p.named, p.face_verified = "小明", 1, True, True
    p.keypoints[[L_ELBOW, R_ELBOW]] = [[60, 200, 0.9], [140, 200, 0.9]]
    p.keypoints[[L_WRIST, R_WRIST]] = [[60, 150 if raised else 250, 0.9], [140, 250, 0.9]]
    return p


@pytest.mark.parametrize("seen, fires_at", [
    ([1, 1], 1),
    ([1, 0, 1], 2),        # 漏認一次仍觸發
    ([1, 0, 0, 1], None),  # 太零散不算
    ([0, 1, 0, 0], None),
])
def test_two_of_last_three_checks_trigger(seen, fires_at):
    models = _FakeHandModels(None)
    rec = GestureRecognizer({"interval_seconds": 0.0}, models_factory=lambda: models)
    img = np.full((480, 640, 3), 120, np.uint8)
    fired = []
    for i, ok in enumerate(seen):
        models.landmarks = _make_hand(middle_up=True) if ok else None
        for t in rec.update(img, [_named()], 100.0 + i * 0.25):
            fired.append(i)
            assert t.first_seen == 100.0
    assert fired == ([] if fires_at is None else [fires_at])


def test_old_hits_expire():
    rec = GestureRecognizer({"interval_seconds": 0.0}, models_factory=lambda: _FakeHandModels(_make_hand(middle_up=True)))
    img = np.full((480, 640, 3), 120, np.uint8)
    assert rec.update(img, [_named()], 100.0) == []
    assert rec.update(img, [_named()], 103.0) == []
    assert len(rec.update(img, [_named()], 103.3)) == 1


def test_raised_forearm_is_checked_every_frame():
    calls = []

    class Models:
        def detect_hands(self, roi):
            calls.append(1)
            return []

    img = np.full((480, 640, 3), 120, np.uint8)

    def count(p):
        calls.clear()
        rec = GestureRecognizer({"interval_seconds": 10.0}, models_factory=Models)
        for i in range(5):
            rec.update(img, [p], 100.0 + i * 0.2)
        return len(calls)

    low = count(_named())
    assert count(_named(raised=True)) == low * 5
    stranger = _named(raised=True)
    stranger.named = False
    assert count(stranger) == low


def test_opencv_threads_restored_after_ultralytics():
    import cv2

    from vision.detect import _restore_opencv_threads

    cv2.setNumThreads(0)
    _restore_opencv_threads()
    assert cv2.getNumThreads() >= min(2, os.cpu_count() or 1)


def test_long_raised_arm_returns_to_normal_rate_and_focuses_one_person():
    rec = GestureRecognizer({"interval_seconds": 0.35}, models_factory=lambda: _FakeHandModels(None))
    img = np.full((480, 640, 3), 120, np.uint8)
    p, other = _named(raised=True), _named()
    other.number = 2
    rec.update(img, [p, other], 100.0)
    assert rec.focus([p, other], 100.0) == {1}
    assert 2 not in rec._votes                        # 有人舉手時先只看他
    assert rec.focus([p, other], 103.5) == set()      # 一直舉著（例如托腮）就恢復一般頻率
    assert rec.focus([_named()], 104.0) == set()
    assert rec.focus([_named(raised=True)], 104.2) == {1}


def test_first_hit_is_confirmed_on_newest_frame(tmp_path):
    """認到第一次後直接拿最新畫面確認，同一輪就觸發；同一張畫面不重複計次。"""
    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"faces": {"enabled": False}, "gesture": {"unlock_door": False}})

    class Detector:
        def detect_people(self, frame):
            return [_named(raised=True)]

        def detect_objects(self, frame):
            return []

    class Source:
        ahead = 0.2

        def peek_newer(self, ts, timeout=0.0):
            return Frame(image=img, timestamp=ts + self.ahead) if self.ahead else None

    img = np.full((480, 640, 3), 120, np.uint8)
    pipe = Pipeline(cfg, EventStore(tmp_path / "data"), detector=Detector())
    pipe.gesture = GestureRecognizer(cfg.get("gesture"), models_factory=lambda: _FakeHandModels(_make_hand(middle_up=True)))
    pipe.source = Source()
    pipe.process(Frame(image=img, timestamp=1_800_000_000.0))
    assert len(pipe.gesture.door_open_state(1_800_000_000.3)["recent"]) == 1

    pipe.gesture = GestureRecognizer(cfg.get("gesture"), models_factory=lambda: _FakeHandModels(_make_hand(middle_up=True)))
    pipe.source.ahead = 0
    pipe.process(Frame(image=img, timestamp=1_800_000_100.0))
    pipe.process(Frame(image=img, timestamp=1_800_000_100.0))
    assert pipe.gesture.door_open_state(1_800_000_100.0)["recent"] == []


def test_only_failed_unlock_is_announced_on_the_video(tmp_path):
    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"faces": {"enabled": False}})
    pipe = Pipeline(cfg, EventStore(tmp_path / "data"), detector=object())
    img = np.full((480, 640, 3), 120, np.uint8)
    frames = {}
    for result in (None, "opened", "failed"):
        state = {**pipe.gesture.door_open_state(0.0), "door_open": result is not None, "door_open_by": "amy", "unlock": result}
        pipe.gesture.door_open_state = lambda now, state=state: state
        frames[result] = pipe.render(img, [], now=0.0)
    assert np.array_equal(frames["opened"], frames[None])
    assert not np.array_equal(frames["failed"], frames[None])
