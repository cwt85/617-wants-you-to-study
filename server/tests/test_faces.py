"""人臉歸人：用假模型測比對、建立代號、改名、合併、刪除與事件連結。"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import person, upright
from vision.events import EventStore
from vision.faces import FaceIdentifier
from vision.faces.store import FaceStore

IMAGE = np.zeros((480, 640, 3), np.uint8)
CFG = {"enabled": True, "interval_seconds": 0, "resample_seconds": 0, "min_face_px": 10,
       "min_quality": 0.1, "match_threshold": 0.4}


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeModels:
    """detect 回傳一張正面的臉；embed 回傳測試指定的特徵（加一點雜訊）。"""

    def __init__(self):
        self.identity = 1
        self.rng = np.random.default_rng(0)

    def detect(self, image):
        # x, y, w, h, 右眼, 左眼, 鼻, 右嘴角, 左嘴角, 分數
        return np.array([[10, 10, 60, 60, 25, 30, 55, 30, 40, 45, 28, 60, 52, 60, 0.95]], np.float32)

    def embed(self, image, face):
        v = unit(self.identity) + self.rng.normal(scale=0.02, size=128).astype(np.float32)
        return v / np.linalg.norm(v), np.zeros((112, 112, 3), np.uint8)


@pytest.fixture
def env(tmp_path):
    events = EventStore(tmp_path / "data")
    store = FaceStore(events)
    models = FakeModels()
    linked = []
    ident = FaceIdentifier(CFG, store, models_factory=lambda: models,
                           on_identified=lambda n, pid, name: linked.append((n, pid, name)))
    return events, store, models, ident, linked


def see(ident, number, t):
    p = person(upright(), number=number)
    ident.identify(IMAGE, [p], t)
    return p


def test_new_person_needs_two_matching_faces(env):
    _, store, models, ident, linked = env
    assert see(ident, 1, 0).name is None          # 一張臉還不夠
    p = see(ident, 1, 1)
    assert p.name == "P001" and p.face_id is not None
    assert linked == [(1, p.face_id, "P001")]
    assert store.list_people()[0]["samples"] == 2


def test_known_face_is_matched_immediately(env):
    _, _, models, ident, _ = env
    see(ident, 1, 0)
    first = see(ident, 1, 1)
    ident.reset()                                   # 隔天：編號重新開始
    again = see(ident, 7, 10)
    assert again.face_id == first.face_id and again.name == "P001"


def test_different_faces_get_different_codes(env):
    _, store, models, ident, _ = env
    see(ident, 1, 0); a = see(ident, 1, 1)
    models.identity = 2
    see(ident, 2, 2); b = see(ident, 2, 3)
    assert a.face_id != b.face_id
    assert {x["code"] for x in store.list_people()} == {"P001", "P002"}


def test_rename_merge_delete_update_events(env):
    events, store, models, ident, _ = env
    see(ident, 1, 0); a = see(ident, 1, 1)
    models.identity = 2
    see(ident, 2, 2); b = see(ident, 2, 3)
    ev = events.open_behavior(start=1.0, person_no=2, person_name="P002", face_person_id=b.face_id,
                              behavior="B1", duration=10, confidence=0.9, description=None, snapshot=None)

    assert store.rename(a.face_id, "小明")
    assert store.merge(a.face_id, [b.face_id])
    ident.reload()
    _, rows = events.list_behaviors()
    assert rows[0]["id"] == ev and rows[0]["face_person_id"] == a.face_id and rows[0]["person_name"] == "小明"
    people = store.list_people()
    assert len(people) == 1 and people[0]["samples"] == 4

    # 合併後，原本是 b 的編號再出現也認成 a
    ident.reset()
    assert see(ident, 5, 10).face_id == a.face_id

    assert store.delete_person(a.face_id)
    ident.reload()
    _, rows = events.list_behaviors()
    assert rows[0]["face_person_id"] is None and rows[0]["person_name"] is None
    assert store.list_people() == []


def test_link_face_fills_earlier_events(env):
    from datetime import datetime, timezone

    events, *_ = env
    events.open_behavior(start=1_800_000_000.0, person_no=3, person_name=None, behavior="B1",
                         duration=10, confidence=0.9, description=None, snapshot=None)
    events.link_face(3, datetime.fromtimestamp(1_799_990_000.0, timezone.utc), 9, "P009")
    _, rows = events.list_behaviors()
    assert rows[0]["person_name"] == "P009" and rows[0]["face_person_id"] == 9


def test_disabled_does_nothing(env):
    _, store, _, ident, _ = env
    ident.update_config({**CFG, "enabled": False})
    see(ident, 1, 0); see(ident, 1, 1)
    assert store.list_people() == []


def test_same_frame_two_people_cannot_share_face_id(env):
    """同幀兩人就算都像 P001，也不得同時指派同一個 face_id。"""
    _, _, models, ident, _ = env
    see(ident, 1, 0)
    a = see(ident, 1, 1)  # 建立 P001
    ident.reset()
    # 同幀出現 #10 與 #11，兩人都回傳同一個 embedding；連續多幀也不應把 #11 建出重複分身 P002
    for t in (10, 11, 12):
        p10 = person(upright(dx=0), track_id=10, number=10)
        p11 = person(upright(dx=300), track_id=11, number=11)
        ident.identify(IMAGE, [p10, p11], t)
        assigned = [p.face_id for p in (p10, p11) if p.face_id is not None]
        assert assigned == [a.face_id]
    assert len(ident.store.list_people()) == 1  # 不應生出幽靈分身 P002


def test_capture_ignores_edge_neighbor_face(tmp_path):
    """頭部裁切內若有中心臉與邊緣旁人臉，應挑中心臉；若只有邊緣旁人臉則忽略。"""

    class MultiFaceModels:
        def __init__(self, mode: str):
            self.mode = mode
            self.picked_x = None

        def detect(self, image):
            h, w = image.shape[:2]
            # 邊緣高分臉（靠近左邊界 x=2）
            edge = [2, h * 0.4, 24, 24, 9, h * 0.4 + 8, 19, h * 0.4 + 8, 14, h * 0.4 + 14, 10, h * 0.4 + 20, 18, h * 0.4 + 20, 0.99]
            if self.mode == "edge_only":
                return np.array([edge], np.float32)
            # 中心略低分臉
            cx, cy = w * 0.5 - 12, h * 0.5 - 12
            center = [cx, cy, 24, 24, cx + 7, cy + 8, cx + 17, cy + 8, cx + 12, cy + 14, cx + 8, cy + 20, cx + 16, cy + 20, 0.85]
            return np.array([edge, center], np.float32)

        def embed(self, image, face):
            self.picked_x = float(face[0])
            return unit(1), np.zeros((112, 112, 3), np.uint8)

    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    m_both = MultiFaceModels("both")
    ident_both = FaceIdentifier(CFG, store, models_factory=lambda: m_both)
    hit = ident_both._capture(IMAGE, person(upright(), number=1))
    assert hit is not None and m_both.picked_x > 20  # 挑中心臉而非邊緣 x=2

    m_edge = MultiFaceModels("edge_only")
    ident_edge = FaceIdentifier(CFG, store, models_factory=lambda: m_edge)
    assert ident_edge._capture(IMAGE, person(upright(), number=1)) is None
