"""入口區進出計數與闖空門。"""

import cv2
import numpy as np
from conftest import person, upright

from vision.track import Disappeared
from vision.zones import (
    DoorApiSwipeSource,
    EntranceCounter,
    EntryFrameBuffer,
    FileSwipeSource,
    IntrusionDetector,
    NoSwipeSource,
    ZoneEvent,
    point_in_polygon,
    sharpness_score,
)

SIZE = (1000, 1000)
ENTRANCE = [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]]  # 左上角 200x200 是入口區


def at(number, cx, cy):
    return person(upright(), track_id=number, number=number, box=(cx - 50, cy - 50, cx + 50, cy + 50))


def test_point_in_polygon():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon(0.5, 0.5, sq)
    assert not point_in_polygon(1.5, 0.5, sq)


def test_enter_counted_once():
    c = EntranceCounter(ENTRANCE)
    assert c.update([at(1, 100, 100)], [], SIZE, 0) == []        # 出現在入口區
    events = c.update([at(1, 500, 500)], [], SIZE, 1)             # 走進室內
    assert [(e.direction, e.number) for e in events] == [("in", 1)]
    c.update([at(1, 100, 100)], [], SIZE, 2)                      # 在邊界來回
    assert c.update([at(1, 500, 500)], [], SIZE, 3) == []         # 不重複計數
    assert c.count_in == 1


def test_exit_when_disappears_in_entrance():
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 500, 500)], [], SIZE, 0)                      # 在室內
    c.update([at(1, 100, 100)], [], SIZE, 1)                      # 走到入口區
    events = c.update([], [Disappeared(1, (100, 100), 1)], SIZE, 5)
    assert [(e.direction, e.number) for e in events] == [("out", 1)]


def test_disappear_indoor_is_not_exit():
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 500, 500)], [], SIZE, 0)
    assert c.update([], [Disappeared(1, (500, 500), 0)], SIZE, 5) == []


def test_disabled_without_polygon():
    c = EntranceCounter([])
    assert not c.enabled
    assert c.update([at(1, 100, 100)], [], SIZE, 0) == []


def test_intrusion_without_swipe():
    d = IntrusionDetector(NoSwipeSource(), window_before=60, window_after=15)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    assert d.check(110) == []          # 還在等刷卡
    result = d.check(116)
    assert len(result) == 1 and result[0].intrusion


def test_swipe_matches_entry(tmp_path):
    f = tmp_path / "swipes.txt"
    f.write_text("# 模擬刷卡\n1970-01-01T00:01:30+00:00\n", encoding="utf-8")  # timestamp 90
    d = IntrusionDetector(FileSwipeSource(f), window_before=60, window_after=15)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    d.add_entry(ZoneEvent("in", 2, 101.0))  # 跟在後面進來，同一張卡只能抵一次
    result = d.check(120)
    assert [e.number for e in result] == [2]


def test_right_edge_strip_occupancy():
    """入口區設成畫面右側直條：從右邊進來 +1，往右邊出去 −1，可以是負數。"""
    c = EntranceCounter([[0.85, 0.0], [1.0, 0.0], [1.0, 1.0], [0.85, 1.0]])
    c.update([at(1, 950, 500)], [], SIZE, 0)                      # 從右邊進畫面
    c.update([at(1, 600, 500)], [], SIZE, 1)                      # 往左走進室內
    assert c.occupancy == 1

    c.update([at(2, 400, 500)], [], SIZE, 2)                      # 原本就在室內的人
    c.update([at(2, 950, 500)], [], SIZE, 3)                      # 走到右邊
    c.update([], [Disappeared(2, (950, 500), 3)], SIZE, 6)        # 從右邊離開
    assert c.occupancy == 0

    c.update([at(3, 300, 500)], [], SIZE, 7)
    c.update([at(3, 960, 500)], [], SIZE, 8)
    c.update([], [Disappeared(3, (960, 500), 8)], SIZE, 11)
    assert c.occupancy == -1


def test_entry_frame_buffer_picks_two_sharp_spaced_frames():
    """進場連拍緩衝：忽略糊掉的圖，挑出兩張時間間隔至少 1 秒且最清晰的畫面。"""
    blurry = np.full((240, 320, 3), 128, dtype=np.uint8)
    sharp1 = blurry.copy()
    cv2.rectangle(sharp1, (40, 40), (140, 180), (255, 255, 255), 2)
    cv2.line(sharp1, (40, 40), (140, 180), (0, 0, 0), 2)
    sharp2 = sharp1.copy()
    cv2.line(sharp2, (140, 40), (40, 180), (0, 0, 0), 2)

    assert sharpness_score(sharp1, (30, 30, 150, 190)) > sharpness_score(blurry, (30, 30, 150, 190))

    buf = EntryFrameBuffer(capture_seconds=4.0, sample_gap_seconds=0.3)
    p = person(upright(), track_id=1, number=1, box=(30, 30, 150, 190))
    buf.start(row_id=9, person_no=1, ts=100.0, image=blurry, box=p.xyxy)
    buf.observe(100.5, sharp1, {1: p})
    buf.observe(101.0, blurry, {1: p})
    buf.observe(102.0, sharp2, {1: p})
    buf.observe(102.5, blurry, {1: p})

    pair = buf.pop_best_pair(row_id=9, min_gap_seconds=1.0)
    assert len(pair) == 2
    assert np.array_equal(pair[0], sharp1)
    assert np.array_equal(pair[1], sharp2)


def test_door_api_swipe_source_and_held_open():
    """門禁唯讀 API：上鎖時照刷卡比對；門常開（door_unlocked=True）時不誤報闖空門。"""

    class FakeDoorClient:
        configured = True

        def __init__(self, unlocked: bool, swipes: list[float]):
            self.unlocked = unlocked
            self.swipes = swipes

        def recent_unlock_status(self, seconds: int = 120):
            return self.unlocked, self.swipes

    # 上鎖狀態、有 1 筆刷卡（t=95）→ 第 1 人合法，第 2 人尾隨未刷卡
    src_locked = DoorApiSwipeSource(FakeDoorClient(False, [95.0]), cache_seconds=0)
    d = IntrusionDetector(src_locked, window_before=60, window_after=10)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    d.add_entry(ZoneEvent("in", 2, 102.0))
    assert [e.number for e in d.check(115.0)] == [2]

    # 常開免刷卡狀態（door_unlocked=True）、無刷卡紀錄 → 應放行不報闖空門
    src_open = DoorApiSwipeSource(FakeDoorClient(True, []), cache_seconds=0)
    d_open = IntrusionDetector(src_open, window_before=60, window_after=10)
    d_open.add_entry(ZoneEvent("in", 3, 200.0))
    assert d_open.check(215.0) == []


def test_same_second_two_swipes_not_swallowed():
    """兩人在同一秒刷卡（相同 timestamp 出現兩次），兩人都應被正常配對放行。"""

    class FixedSwipes:
        def swipes(self):
            return [98.0, 98.0]

        def is_door_unlocked(self):
            return False

    d = IntrusionDetector(FixedSwipes(), window_before=60, window_after=10)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    d.add_entry(ZoneEvent("in", 2, 101.0))
    assert d.check(115.0) == []


def test_tailgater_entering_first_does_not_steal_next_persons_swipe():
    """A 沒刷卡先走進來（t=100），B 在 t=103 刷卡並於 t=105 進來：應檢舉 A 而放行 B。"""

    class FixedSwipes:
        def swipes(self):
            return [103.0]

        def is_door_unlocked(self):
            return False

    d = IntrusionDetector(FixedSwipes(), window_before=60, window_after=10)
    d.add_entry(ZoneEvent("in", 1, 100.0))  # A 沒刷卡先入
    d.add_entry(ZoneEvent("in", 2, 105.0))  # B t=103 刷卡後 t=105 進門
    intrusions = d.check(120.0)
    assert [e.number for e in intrusions] == [1]
