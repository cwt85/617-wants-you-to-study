"""人臉歸人：用假模型測比對、建立代號、改名、合併、刪除與事件連結。"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import person, upright
from vision.events import EventStore
from vision.faces import FaceHit, FaceIdentifier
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


def test_split_move_and_batch_delete_samples(tmp_path):
    """支援把誤判樣本抽離成新人員（dismerge）、移到其他人員、批次刪除，並即時重置受影響追蹤。"""
    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    crop = np.zeros((112, 112, 3), np.uint8)

    pid_a, _ = store.create_person(1000.0)
    store.rename(pid_a, "小明")
    store.add_sample(pid_a, 1001.0, 0.90, unit(1), crop)
    store.add_sample(pid_a, 1002.0, 0.85, unit(1), crop)
    store.add_sample(pid_a, 1003.0, 0.80, unit(2), crop)  # 誤判進來的別人
    store.add_sample(pid_a, 1004.0, 0.78, unit(2), crop)  # 誤判進來的別人

    samples_a = store.list_samples(pid_a)
    assert samples_a is not None and len(samples_a) == 4
    # 依時間由新到舊排序，前兩張即 1004、1003
    wrong_ids = [samples_a[0]["id"], samples_a[1]["id"]]

    # 1) 全選單一人的所有樣本不可抽離成新人員
    all_ids = [s["id"] for s in samples_a]
    assert store.split_samples(all_ids, "新名字") == (None, set())

    # 2) 把誤判的兩張抽離成新人員「小華」
    created, affected = store.split_samples(wrong_ids, "小華")
    assert created is not None
    assert created["name"] == "小華" and created["moved"] == 2
    pid_b = created["id"]
    assert affected == {pid_a, pid_b}
    assert len(store.list_samples(pid_a)) == 2
    assert len(store.list_samples(pid_b)) == 2

    # reload(reset_person_ids=affected) 應清空受影響人員的當日追蹤快取
    ident = FaceIdentifier(CFG, store)
    ident._tracks[7] = type("T", (), {"person_id": pid_a, "last_try": 0.0, "pending": [], "match_votes": []})()
    ident.reload(reset_person_ids=affected)
    assert ident._tracks[7].person_id is None

    # 3) 把小華的其中 1 張移回小明
    b_samples = store.list_samples(pid_b)
    moved, aff_move = store.move_samples([b_samples[0]["id"]], pid_a)
    assert moved == 1 and aff_move == {pid_a, pid_b}
    assert len(store.list_samples(pid_a)) == 3
    assert len(store.list_samples(pid_b)) == 1

    # 4) 批次刪除小華剩下那 1 張樣本
    rem_id = store.list_samples(pid_b)[0]["id"]
    deleted, aff_del = store.delete_samples([rem_id])
    assert deleted == [rem_id] and aff_del == {pid_b}
    assert len(store.list_samples(pid_b)) == 0


def test_face_samples_api_endpoints(tmp_path):
    """驗證 /api/faces/{id}/samples、split、move、delete 端點。"""
    import yaml
    from fastapi.testclient import TestClient

    from api.main import create_app
    from config import Config
    from vision.pipeline import Pipeline

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"data_dir": str(tmp_path / "data"), "faces": {"enabled": False}, "gesture": {"enabled": False}}),
        encoding="utf-8",
    )
    cfg = Config(cfg_path)
    store = EventStore(cfg.data_dir())
    pipe = Pipeline(cfg, store)
    crop = np.zeros((112, 112, 3), np.uint8)
    pid, _ = pipe.face_store.create_person(1000.0)
    pipe.face_store.add_sample(pid, 1001.0, 0.9, unit(1), crop)
    pipe.face_store.add_sample(pid, 1002.0, 0.8, unit(2), crop)
    pipe.face_store.add_sample(pid, 1003.0, 0.7, unit(3), crop)

    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200

    res = client.get(f"/api/faces/{pid}/samples")
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 3

    # 抽離 1 張成新人員
    sp = client.post("/api/faces/samples/split", json={"sample_ids": [items[0]["id"]], "name": "分身測試"})
    assert sp.status_code == 200
    new_pid = sp.json()["person"]["id"]
    assert sp.json()["person"]["display"] == "分身測試"

    # 移轉 1 張給新人員
    mv = client.post("/api/faces/samples/move", json={"sample_ids": [items[1]["id"]], "target_id": new_pid})
    assert mv.status_code == 200 and mv.json()["moved"] == 1
    assert len(client.get(f"/api/faces/{new_pid}/samples").json()["items"]) == 2

    # 批次刪除
    dl = client.post("/api/faces/samples/delete", json={"sample_ids": [items[0]["id"]]})
    assert dl.status_code == 200 and dl.json()["deleted"] == 1
    assert len(client.get(f"/api/faces/{new_pid}/samples").json()["items"]) == 1


def test_dual_gate_centroid_blocks_black_hole_cluster(tmp_path):
    """P001 若混入少數別人樣本，Top-3 可能達標，但質心門檻應擋掉該外來者避免黑洞效應。"""
    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    crop = np.full((112, 112, 3), 128, np.uint8)
    pid, _ = store.create_person(1000.0)
    # 8 張 A 的臉 + 2 張誤混入的 B 的臉
    for i in range(8):
        store.add_sample(pid, 1000.0 + i, 0.9, unit(1), crop)
    for i in range(2):
        store.add_sample(pid, 1010.0 + i, 0.85, unit(2), crop)

    class BModel(FakeModels):
        def embed(self, image, face):
            return unit(2), crop

    cfg = {**CFG, "match_threshold": 0.42, "centroid_threshold": 0.34, "confirm_hits": 1}
    ident = FaceIdentifier(cfg, store, models_factory=BModel)
    p = see(ident, 9, 2000.0)
    # B 的臉雖對 2 張混入樣本相似度 1.0（Top-3 ~0.67），但對整體質心只有 ~0.24，應被擋掉不誤判成 P001
    assert p.face_id is None


def test_margin_blocks_ambiguous_match(tmp_path):
    """兩位人員分數差距小於 match_margin 時應觀望，不硬猜也不建分身。"""
    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    crop = np.zeros((112, 112, 3), np.uint8)
    va, vb = unit(10), unit(20)
    p1, _ = store.create_person(1000.0)
    p2, _ = store.create_person(1001.0)
    store.add_sample(p1, 1000.0, 0.9, va, crop)
    store.add_sample(p2, 1001.0, 0.9, vb, crop)

    # 介於 A 與 B 正中間（對兩者相似度皆約 0.707，差距 < 0.05）
    mid = va + vb
    mid = mid / np.linalg.norm(mid)

    class MidModel(FakeModels):
        def embed(self, image, face):
            return mid, crop

    cfg = {**CFG, "match_threshold": 0.42, "centroid_threshold": 0.34, "match_margin": 0.05, "confirm_hits": 1}
    ident = FaceIdentifier(cfg, store, models_factory=MidModel)
    p = see(ident, 3, 2000.0)
    assert p.face_id is None
    assert len(store.list_people()) == 2  # 沒硬猜，也沒多建 P003


def test_multiframe_confirm_hits_and_strict_auto_learn(tmp_path):
    """confirm_hits=2 需兩次一致才鎖定；已認出後只有高相似度且清晰的臉才自動補存。"""
    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    sharp_crop = np.zeros((112, 112, 3), np.uint8)
    sharp_crop[::2, ::2] = 255  # 棋盤紋理，高銳利度
    blur_crop = np.full((112, 112, 3), 120, np.uint8)  # 銳利度 = 0

    base = unit(30)
    other = unit(31)
    # 造一個相似度剛好 ~0.48 的邊界臉（達 match_threshold 0.42，但低於 learn_threshold 0.56）
    borderline = 0.48 * base + 0.877 * other
    borderline = borderline / np.linalg.norm(borderline)

    pid, _ = store.create_person(1000.0)
    store.add_sample(pid, 1000.0, 0.9, base, sharp_crop)
    store.add_sample(pid, 1001.0, 0.9, base, sharp_crop)

    class StepModel(FakeModels):
        def __init__(self):
            super().__init__()
            self.vec = borderline
            self.crop = sharp_crop

        def embed(self, image, face):
            return self.vec, self.crop

    m = StepModel()
    cfg = {
        **CFG,
        "min_face_px": 20,
        "min_quality": 0.2,
        "min_sharpness": 0.0,
        "match_threshold": 0.42,
        "centroid_threshold": 0.34,
        "confirm_hits": 2,
        "learn_threshold": 0.56,
        "learn_centroid_threshold": 0.50,
        "learn_min_quality": 0.5,
        "learn_min_face_px": 25,
        "learn_min_sharpness": 10.0,
    }
    ident = FaceIdentifier(cfg, store, models_factory=lambda: m)

    # 第 1 幀：僅累積 1 票，尚未鎖定
    assert see(ident, 1, 2000.0).face_id is None
    # 第 2 幀：湊滿 2 票鎖定 P001，但因僅 0.48 低於自動補存門檻 0.56，不新增樣本
    p = see(ident, 1, 2001.0)
    assert p.face_id == pid
    assert store.list_people()[0]["samples"] == 2

    # 已認出狀態：給一張模糊的高相似度臉（sharpness=0 < 10）→ 仍不補存
    m.vec = base
    m.crop = blur_crop
    see(ident, 1, 2020.0)
    assert store.list_people()[0]["samples"] == 2

    # 給一張清晰且高相似度的臉 → 通過嚴格門檻，自動補存成第 3 張
    m.crop = sharp_crop
    see(ident, 1, 2040.0)
    assert store.list_people()[0]["samples"] == 3


def test_face_quality_rejects_extreme_pitch():
    """嚴重低頭（鼻子擠到嘴線附近）應被 face_quality 濾掉。"""
    from vision.faces import face_quality

    normal = np.array([10, 10, 60, 60, 25, 30, 55, 30, 40, 45, 28, 60, 52, 60, 0.95], np.float32)
    looking_down = np.array([10, 10, 60, 60, 25, 30, 55, 30, 40, 59, 28, 60, 52, 60, 0.95], np.float32)
    assert face_quality(normal, 28) > 0.5
    assert face_quality(looking_down, 28) == 0.0


def test_auto_reembed_on_dimension_upgrade_and_outlier_flag(tmp_path):
    """舊資料庫 128 維遇到 512 維模型會自動重算；list_samples 正確標出離群樣本。"""
    import cv2

    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    # 寫入 4 張亮圖（代表 A）+ 1 張暗圖（代表混入的 B），先以舊 128 維儲存
    pid, _ = store.create_person(1000.0)
    bright = np.full((112, 112, 3), 220, np.uint8)
    dark = np.full((112, 112, 3), 20, np.uint8)
    for i in range(4):
        store.add_sample(pid, 1000.0 + i, 0.9, unit(1), bright)
    store.add_sample(pid, 1009.0, 0.85, unit(2), dark)
    assert store.embedding_dims() == {128}

    v512_a = np.random.default_rng(100).normal(size=512).astype(np.float32)
    v512_a /= np.linalg.norm(v512_a)
    v512_b = np.random.default_rng(200).normal(size=512).astype(np.float32)
    v512_b /= np.linalg.norm(v512_b)

    class Model512(FakeModels):
        embedding_dim = 512

        def embed_crop(self, crop: np.ndarray) -> np.ndarray:
            return v512_a if float(crop.mean()) > 100 else v512_b

        def embed(self, image, face):
            return v512_a, bright

    ident = FaceIdentifier(CFG, store, models_factory=Model512)
    p = see(ident, 1, 2000.0)
    assert store.embedding_dims() == {512}
    assert p.face_id == pid

    samples = store.list_samples(pid)
    assert samples is not None and len(samples) == 5
    outliers = [s for s in samples if s["outlier"]]
    assert len(outliers) == 1
    assert outliers[0]["centroid_sim"] < 0.35


def test_capture_skips_embed_crop_when_blurry_and_api_blocks_model_dir(tmp_path):
    """對齊後若銳利度不足，應在呼叫昂貴的 embed_crop 之前直接略過；API 禁止改 model_dir。"""
    import yaml
    from fastapi.testclient import TestClient

    from api.main import create_app
    from config import Config
    from vision.pipeline import Pipeline

    events = EventStore(tmp_path / "d")
    store = FaceStore(events)
    embed_calls = 0

    class AlignSplitModel(FakeModels):
        embedding_dim = 128

        def align(self, image, face):
            return np.full((112, 112, 3), 120, np.uint8)  # 銳利度 0

        def embed_crop(self, crop):
            nonlocal embed_calls
            embed_calls += 1
            return unit(1)

    cfg_blur = {**CFG, "min_sharpness": 10.0}
    ident = FaceIdentifier(cfg_blur, store, models_factory=AlignSplitModel)
    assert ident._capture(IMAGE, person(upright(), number=1)) is None
    assert embed_calls == 0

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"data_dir": str(tmp_path / "data"), "faces": {"enabled": False}, "gesture": {"enabled": False}}),
        encoding="utf-8",
    )
    cfg = Config(cfg_path)
    pipe = Pipeline(cfg, EventStore(cfg.data_dir()))
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.post("/api/login", json={"password": "pw"}).status_code == 200
    assert client.put("/api/config", json={"faces": {"model_dir": "/tmp/evil"}}).status_code == 400
    assert client.put("/api/config", json={"gesture": {"model_dir": "/tmp/evil"}}).status_code == 400
    # 設定頁儲存時會送回整份設定，未變動的 model_dir 不應擋下儲存
    whole = {k: v for k, v in client.get("/api/config").json().items() if k not in ("data_dir", "web")}
    assert client.put("/api/config", json=whole).status_code == 200
    assert client.put("/api/config", json={"faces": {"recognizer": "unknown"}}).status_code == 400
    assert client.put("/api/config", json={"gesture": "not-a-dict"}).status_code == 400


def test_non_face_crops_are_rejected():
    """特徵太短，或對齊後缺一塊且特徵不夠長的圖，不拿來辨識也不存成樣本。"""
    from vision.faces import FaceModels, missing_ratio

    whole = np.full((112, 112, 3), 120, np.uint8)
    whole[50:60, 50:60] = 0  # 臉中間的黑色（瞳孔、鏡框）不算缺塊
    partial = whole.copy()
    partial[:, :30] = 0
    assert missing_ratio(whole) == 0 and missing_ratio(partial) > 0.2

    m = FaceModels.__new__(FaceModels)
    m.recognizer_type = "arcface_r50"

    def accepted(crop, norm):
        m._raw_feature = lambda _: np.eye(1, 512, dtype=np.float32)[0] * norm
        return m.embed_face(crop) is not None

    assert accepted(whole, 16) and not accepted(whole, 14)
    assert accepted(partial, 21) and not accepted(partial, 18)


def test_swapped_number_is_reidentified(env):
    """兩人交錯後編號接到另一人：先取消確認，看到不同的臉就換成正確的人。"""
    _, _, models, ident, _ = env
    see(ident, 1, 0); a = see(ident, 1, 0.5)
    models.identity = 2
    see(ident, 2, 1); b = see(ident, 2, 1.5)
    models.identity = 1
    assert see(ident, 1, 2).face_verified

    models.identity = 2  # 編號 1 其實已經是 b
    ident.forget({2})
    first = see(ident, 1, 4.5)
    assert first.name == "P001" and not first.face_verified
    again = see(ident, 1, 5)
    if again.face_id != b.face_id:
        again = see(ident, 1, 5.5)
    assert again.face_id == b.face_id != a.face_id and again.face_verified


def test_crossing_or_new_track_needs_fresh_face(env):
    _, _, models, ident, _ = env
    see(ident, 1, 0); assert see(ident, 1, 0.5).face_verified
    models.detect = lambda image: np.zeros((0, 15), np.float32)  # 之後看不到臉
    assert see(ident, 1, 1).face_verified

    def frame(now, *people):
        ident.identify(IMAGE, list(people), now)
        return people[0]

    near = person(upright(), track_id=1, number=1, box=(100, 100, 200, 300))
    other = person(upright(), track_id=5, number=5, box=(150, 100, 250, 300))
    p = frame(1.5, near, other)
    assert p.name == "P001" and not p.face_verified


def test_changed_track_id_needs_fresh_face(env):
    _, _, models, ident, _ = env
    see(ident, 1, 0); see(ident, 1, 0.5)
    models.detect = lambda image: np.zeros((0, 15), np.float32)
    p = person(upright(), track_id=99, number=1)
    ident.identify(IMAGE, [p], 1)
    assert p.name == "P001" and not p.face_verified


def two(ident, now, models, boxes, faces, track_ids=(1, 2)):
    """同時看兩個人；faces 是各自的臉（None 表示背對）。"""
    people = [person(upright(), track_id=t, number=n, box=b) for n, t, b in zip((1, 2), track_ids, boxes)]
    by_number = dict(zip((1, 2), faces))

    def capture(image, p):
        who = by_number[p.number]
        if who is None:
            return None
        models.identity = who
        return FaceHit(models.embed(image, None)[0], 0.9, np.zeros((112, 112, 3), np.uint8))

    ident._capture = capture
    ident.identify(IMAGE, people, now)
    return people


APART = ((0, 40, 100, 260), (300, 40, 400, 260))
CROSS = ((100, 40, 200, 260), (130, 40, 230, 260))


def test_back_turned_after_crossing_is_uncertain_until_face_seen(env):
    _, _, models, ident, linked = env
    two(ident, 0, models, APART, (1, 2)); a, b = two(ident, 0.5, models, APART, (1, 2))
    assert (a.name, b.name) == ("P001", "P002") and not a.uncertain
    a, _ = two(ident, 5, models, APART, (None, None))   # 分析停頓超過上限
    assert a.uncertain
    two(ident, 5.5, models, APART, (1, 2))
    a, _ = two(ident, 6, models, APART, (None, None))   # 只是背對，沒有交錯
    assert not a.uncertain and a.sure_name == "P001"

    a, _ = two(ident, 6.5, models, CROSS, (None, None))
    for t in (7, 7.5, 8):
        a, _ = two(ident, t, models, APART, (None, None))
        assert a.uncertain and a.name == "P001" and a.face_id is not None
        assert a.sure_name is None and a.sure_face_id is None and a.label == "#1"
    assert ident.name_of(1) == (None, None)

    linked.clear()
    a, b = two(ident, 8.5, models, APART, (1, None))
    assert not a.uncertain and a.label == "P001" and b.uncertain
    assert linked == [(1, a.face_id, "P001")]           # 補上不確定期間的紀錄


def test_face_seen_on_other_number_takes_identity_back(env):
    """兩人交換編號，只有一人露臉：他取回自己的身分，背對的人不再掛他的名字。"""
    _, _, models, ident, _ = env
    two(ident, 0, models, APART, (1, 2)); two(ident, 0.5, models, APART, (1, 2))
    two(ident, 1, models, CROSS, (None, None))
    for i in range(8):
        a, b = two(ident, 1.5 + i * 0.5, models, APART, (None, 1))
    assert b.name == "P001" and not b.uncertain
    assert a.name is None and a.face_id is None and a.label == "#1"


def test_facing_people_stay_certain_while_boxes_overlap(env):
    _, _, models, ident, _ = env
    two(ident, 0, models, APART, (1, 2)); two(ident, 0.5, models, APART, (1, 2))
    for i in range(20):
        a, b = two(ident, 0.7 + i * 0.2, models, CROSS, (1, 2))
        if i > 3:
            assert not a.uncertain and not b.uncertain and a.name == "P001" and b.name == "P002"


def test_slow_analysis_does_not_make_people_uncertain(env):
    _, _, models, ident, _ = env
    for t in (0, 2, 4):
        p, _ = two(ident, t, models, APART, (1, 2))
    p, _ = two(ident, 6, models, APART, (None, None))
    assert p.name == "P001" and not p.uncertain


def test_faces_wait_while_someone_gestures(env):
    """有人比手勢時，已確認的人和旁人都不取臉部特徵；還沒確認的本人每張都看。"""
    _, _, models, ident, _ = env
    two(ident, 0, models, APART, (1, 2)); two(ident, 0.5, models, APART, (1, 2))
    seen = []
    ident.focus = lambda people, now: {1}
    ident._capture = lambda image, p: seen.append(p.number)

    def watch():
        return [person(upright(), track_id=n, number=n, box=b) for n, b in zip((1, 2), APART)]

    for t in (3, 3.2):
        ident.identify(IMAGE, watch(), t)
    assert seen == []
    ident._tracks[1].confirmed_at = float("-inf")
    for t in (3.4, 3.6):
        ident.identify(IMAGE, watch(), t)
    assert seen == [1, 1]
