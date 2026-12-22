"""MJPEG 切割、多模態回覆解析、警報文字、設定合併。"""

import numpy as np

from vision.alerts import behavior_message
from vision.sources.mjpeg import extract_jpegs
from vision.types import Person
from vision.vlm import annotate, parse_response

from config import deep_merge


def test_extract_jpegs_across_chunks():
    jpg1 = b"\xff\xd8AAAA\xff\xd9"
    jpg2 = b"\xff\xd8BBBB\xff\xd9"
    stream = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg1 + b"\r\n--frame\r\n\r\n" + jpg2
    buf = bytearray()
    found = []
    for i in range(0, len(stream), 7):  # 故意切成很小的片段
        buf.extend(stream[i : i + 7])
        found += extract_jpegs(buf)
    assert found == [jpg1, jpg2]


def _answer(person="yes", slacking="no", doing="看書"):
    return {"seen": "x", "person": person, "slacking": slacking, "doing": doing}


def test_parse_vlm_response():
    import json

    data = {
        "#1": _answer(doing="使用电脑"),
        "#2": _answer(slacking="yes", doing="坐著休息"),
        "#3": _answer(slacking="yes", doing="滑手機"),
        "#4": _answer(slacking="yes", doing="摺紙飛機"),
        "#5": _answer(person="no", slacking="yes", doing="仰躺"),
        "#6": _answer(person="unsure", slacking="yes", doing="看不清"),
        "#7": _answer(slacking="unsure", doing="坐著"),
        "#8": {"doing": "滑手機"},
    }
    assert parse_response(f"```json\n{json.dumps(data, ensure_ascii=False)}\n```") == {
        1: ("working", "使用電腦"),
        2: ("idle_at_computer", "坐著休息"),
        3: ("phone", "滑手機"),
        4: ("slacking", "摺紙飛機"),
        5: ("empty", "無人"),
        6: ("other", "看不清"),
        7: ("other", "坐著"),
        8: ("other", "滑手機"),
    }
    assert parse_response("模型掛了") == {}
    # 嚴格鍵名：不應把 "#1, #2" 誤拼成 #12，且能容忍前後多個大括號
    weird = "備註 {忽略} 結果如下 " + json.dumps({"#1, #2": _answer(), "#4": _answer(slacking="yes", doing="躺著")})
    assert parse_response(weird) == {4: ("lying", "躺著")}


def test_vlm_slacking_needs_two_consecutive_answers():
    from vision.vlm import VlmDescriber

    vlm = VlmDescriber({"enabled": True, "result_ttl_seconds": 30}, api_key=None)
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    def answer(activity, ts):
        vlm._request = lambda images, prompt: {1: (activity, "x")}  # type: ignore[method-assign]
        vlm._busy.acquire()
        vlm._run([img], img, ts=ts, submitted={1})
        return vlm.get(1, now=ts).confirmed

    assert answer("phone", 0.0) is False
    assert answer("lying", 8.0) is True      # 描述不同，但連續兩次都在摸魚
    assert answer("working", 16.0) is True
    assert answer("phone", 24.0) is False    # 中間恢復正常，重新確認
    assert answer("phone", 60.0) is False    # 上一次已過期
    vlm.invalidate(1, now=61.0)
    assert answer("phone", 62.0) is False    # 姿勢大變後重新確認


def test_vlm_sends_full_image_and_crops():
    import time

    from vision.vlm import VlmDescriber

    vlm = VlmDescriber({"enabled": True}, api_key=None)
    sent = []
    vlm._request = lambda images, prompt: sent.append((images, prompt)) or {}  # type: ignore[method-assign]
    kp = np.zeros((17, 3), dtype=np.float32)
    people = [Person(track_id=n, xyxy=(100.0 * n, 50.0, 100.0 * n + 80, 250.0), conf=0.9, keypoints=kp, number=n) for n in (1, 2)]
    assert vlm.maybe_submit(np.zeros((480, 640, 3), dtype=np.uint8), people, now=0.0)
    for _ in range(100):
        if sent:
            break
        time.sleep(0.01)
    images, prompt = sent[0]
    assert len(images) == 3 and max(images[1].shape[:2]) == 640
    assert "#1、#2" in prompt and "{crops}" not in prompt


def test_vlm_invalidate_blocks_stale_async_response():
    """送出 VLM 後若因姿勢大變被 invalidate，晚到的舊回覆不應覆寫結果，也不應接受幻覺編號。"""
    from vision.vlm import VlmDescriber

    vlm = VlmDescriber({"enabled": True, "interval_seconds": 8, "result_ttl_seconds": 30}, api_key=None)
    vlm._request = lambda images, prompt: {1: ("phone", "滑手機"), 99: ("lying", "幻覺")}  # type: ignore[method-assign]
    vlm._busy.acquire()
    # 模擬 t=10 送出，t=12 姿勢大變撤銷 #1，接著 t=10 的回覆才剛回來
    vlm.invalidate(1, now=12.0)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    vlm._run([img], img, ts=10.0, submitted={1})
    assert vlm.get(1, now=13.0) is None
    assert vlm.get(99, now=13.0) is None
    # 後續 t=15 的新回覆應正常生效（且仍忽略幻覺 #99）
    vlm._busy.acquire()
    vlm._run([img], img, ts=15.0, submitted={1})
    r = vlm.get(1, now=16.0)
    assert r is not None and r.activity == "phone"
    assert vlm.get(99, now=16.0) is None
    # 同幀姿勢撤銷後立刻送出急件（ts == invalidated_at）：應正常生效，不被自己擋掉
    vlm.invalidate(1, now=20.0)
    vlm._busy.acquire()
    vlm._run([img], img, ts=20.0, submitted={1})
    r2 = vlm.get(1, now=21.0)
    assert r2 is not None and r2.activity == "phone" and r2.timestamp == 20.0


def test_pipeline_urgent_vlm_dual_speed_and_recheck_pending(tmp_path):
    """正常坐姿走 interval=12s；出現可疑低頭／滑手機姿態於 refresh=6s 後即提早觸發；posture_broken 撞鎖不會遺失。"""
    from conftest import person, phone_pose, upright
    from config import Config
    from vision.events import EventStore
    from vision.pipeline import Pipeline
    from vision.types import Frame
    from vision.vlm import VlmResult

    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({
        "vlm": {"enabled": True, "interval_seconds": 12, "confirm_min_gap_seconds": 4, "confirm_refresh_seconds": 6},
        "faces": {"enabled": False},
        "analysis": {"min_brightness": 0},
    })
    store = EventStore(tmp_path / "data")

    class FakeDetector:
        def __init__(self):
            self.pose = upright()
            self.box = (100.0, 100.0, 260.0, 320.0)

        def detect_people(self, frame):
            return [person(self.pose, track_id=1, number=None, box=self.box)]

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    det = FakeDetector()
    pipe = Pipeline(cfg, store, detector=det)
    submits: list[tuple[float, bool]] = []
    block_submit = False

    def fake_submit(image, people, now, urgent=False):
        if block_submit:
            return False
        submits.append((now, urgent))
        return True

    pipe.vlm.maybe_submit = fake_submit  # type: ignore[method-assign]
    img = np.full((360, 480, 3), 120, dtype=np.uint8)

    # t=0 已有正常結果 working，t=7 正常坐姿不應 urgent
    pipe.vlm._results[1] = VlmResult("working", "看電腦", timestamp=0.0)
    pipe.process(Frame(image=img, timestamp=7.0))
    assert submits[-1] == (7.0, False)

    # t=7 換成低頭滑手機姿勢（距離上次 VLM 7s > refresh 6s）→ urgent=True
    det.pose = phone_pose()
    pipe.process(Frame(image=img, timestamp=7.5))
    assert submits[-1] == (7.5, True)

    # 測試 posture_broken 遇上 _busy（fake_submit 回 False）時，下一幀不遺失 urgent
    pipe.vlm._results[1] = VlmResult("phone", "滑手機", timestamp=7.5)
    pipe.process(Frame(image=img, timestamp=8.0))  # 建錨點
    det.pose = upright()
    det.box = (100.0, 20.0, 260.0, 360.0)  # 站起來高度大幅變化
    block_submit = True
    pipe.process(Frame(image=img, timestamp=9.0))  # 撞鎖沒送出
    assert 1 in pipe._vlm_recheck_pending
    block_submit = False
    pipe.process(Frame(image=img, timestamp=9.5))  # 下一幀補送仍為 urgent=True
    assert submits[-1] == (9.5, True)
    assert not pipe._vlm_recheck_pending


def test_pipeline_idle_motion_gate_and_entrance_wakeup(tmp_path):
    """空畫面靜止超過 idle_after_seconds 後應降頻到 idle_fps；入口區有小範圍動靜應當幀立刻喚醒。"""
    from config import Config
    from vision.events import EventStore
    from vision.pipeline import Pipeline
    from vision.types import Frame

    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({
        "vlm": {"enabled": False},
        "faces": {"enabled": False},
        "analysis": {"min_brightness": 0, "idle_fps": 1.0, "idle_after_seconds": 3.0, "motion_threshold": 0.01},
        "zones": {"entrance": [[0.8, 0.0], [1.0, 0.0], [1.0, 0.25], [0.8, 0.25]]},
    })
    store = EventStore(tmp_path / "data")
    calls = 0

    class CountingDetector:
        def detect_people(self, frame):
            nonlocal calls
            calls += 1
            return []

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    pipe = Pipeline(cfg, store, detector=CountingDetector())
    still = np.full((240, 320, 3), 120, dtype=np.uint8)

    # t=0..3s（還沒滿 idle_after_seconds=3s），每幀都跑
    for i in range(15):
        pipe.process(Frame(image=still, timestamp=i * 0.2))
    before_idle = calls

    # t=3.2..5.0s 共 10 幀（每 0.2s），靜止狀態應降到 ~1 fps（最多跑 2~3 次，而非 10 次）
    for i in range(16, 26):
        pipe.process(Frame(image=still, timestamp=i * 0.2))
    idle_calls = calls - before_idle
    assert idle_calls <= 3

    # 在入口區小範圍（右上角）出現畫面變動 → 距離上次偵測不到 1s 也應當幀立刻喚醒
    moved = still.copy()
    moved[10:45, 270:310] = 240
    calls_before_wake = calls
    pipe.process(Frame(image=moved, timestamp=5.1))
    assert calls == calls_before_wake + 1


def test_dark_mode_midnight_still_triggers_day_reset(tmp_path):
    """半夜 00:00 關燈處於暗光模式時，跨日仍應觸發 _on_day_reset 歸零今日進出數與 VLM 狀態。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from config import Config
    from vision.events import EventStore
    from vision.pipeline import Pipeline
    from vision.types import Frame
    from vision.vlm import VlmResult

    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({"vlm": {"enabled": False}, "faces": {"enabled": False}, "analysis": {"min_brightness": 30}})
    store = EventStore(tmp_path / "data")

    class EmptyDet:
        def detect_people(self, frame):
            return []

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    pipe = Pipeline(cfg, store, detector=EmptyDet())
    tpe = ZoneInfo("Asia/Taipei")
    before = datetime(2026, 12, 16, 23, 59, 58, tzinfo=tpe).timestamp()
    after = datetime(2026, 12, 17, 0, 0, 2, tzinfo=tpe).timestamp()
    dark_img = np.zeros((120, 160, 3), dtype=np.uint8)

    pipe.counter.count_in = 5
    pipe.vlm._results[1] = VlmResult("phone", "滑手機", timestamp=before)
    pipe.process(Frame(image=dark_img, timestamp=before))
    assert pipe.counter.count_in == 5

    # 關燈狀態下跨過 00:00 → 應立即歸零
    pipe.process(Frame(image=dark_img, timestamp=after))
    assert pipe.counter.count_in == 0
    assert pipe.vlm.get(1, after) is None


def test_behavior_message():
    assert behavior_message("#3", "滑手機", "滑手機。", 185) == "劉怡欣叫#3不要再滑手機 已3分鐘"
    assert behavior_message("小明", "摸魚", "正在躺著，。", 12) == "劉怡欣叫小明不要再躺著 已12秒"
    assert behavior_message("#1", "摸魚", "戴著帽子坐在椅子上面向桌子但沒有明顯操作電腦或讀書的動作。", 61) == "劉怡欣叫#1不要再摸魚 已1分鐘"
    assert behavior_message("#1", "趴睡", None, 61) == "劉怡欣叫#1不要再趴睡 已1分鐘"
    assert behavior_message("小明", "滑手機", "滑手機", 60, cumulative=True) == "劉怡欣叫小明不要再滑手機 累計已1分鐘"


def test_deep_merge():
    base = {"a": {"x": 1, "y": 2}, "b": [1]}
    assert deep_merge(base, {"a": {"y": 3}, "b": [2]}) == {"a": {"x": 1, "y": 3}, "b": [2]}
    assert base["a"]["y"] == 2  # 不改動原本的 dict


def test_vlm_annotate_resize_and_top_edge():
    kp = np.zeros((17, 3), dtype=np.float32)
    p = Person(track_id=1, xyxy=(10.0, 0.0, 300.0, 400.0), conf=0.9, keypoints=kp, number=7)
    big = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = annotate(big, [p], max_size=960)
    assert out.shape == (540, 960, 3)
    # 頂端 y1=0 的 #7 標籤應畫進畫面內（非全黑）
    assert int(out[:60, :100].sum()) > 0
    # 原圖小於 max_size 時不應放大
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert annotate(small, [p], max_size=960).shape == (480, 640, 3)
