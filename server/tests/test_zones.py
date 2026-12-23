"""入口區進出計數與闖空門。"""

import cv2
import numpy as np
from conftest import person, upright

from vision.track import Disappeared
from vision.zones import (
    DoorSensor,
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
ENTRANCE = [[0.7, 0.2], [0.9, 0.2], [0.9, 0.9], [0.7, 0.9]]  # 開門時門板出現的牆面


def at(number, cx, cy):
    return person(upright(), track_id=number, number=number, box=(cx - 50, cy - 50, cx + 50, cy + 50))


def test_point_in_polygon():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon(0.5, 0.5, sq)
    assert not point_in_polygon(1.5, 0.5, sq)


def test_enter_counted_once_when_door_open():
    c = EntranceCounter(ENTRANCE)
    c.update([], [], SIZE, 0, door_open=True)
    assert c.update([at(1, 750, 500)], [], SIZE, 1, door_open=True) == []  # 單張不算，避免誤偵測
    events = c.update([at(1, 600, 500)], [], SIZE, 2)
    assert [(e.direction, e.number) for e in events] == [("in", 1)]
    assert c.update([at(1, 750, 500)], [], SIZE, 3, door_open=True) == []
    assert c.update([at(1, 300, 500)], [], SIZE, 4) == []
    assert c.count_in == 1


def test_exit_when_disappears_with_door_open():
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 200, 500)], [], SIZE, 0)
    c.update([at(1, 750, 500)], [], SIZE, 5)
    c.update([], [], SIZE, 7, door_open=True)                    # 人先被擋住，門才打開
    events = c.update([], [Disappeared(1, (750, 500), 5)], SIZE, 16)
    assert [(e.direction, e.number) for e in events] == [("out", 1)]


def test_lost_near_open_door_without_reaching_it_is_not_exit():
    """剛進來的人往室內走，在門附近跟丟時還在室內。"""
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 600, 500)], [], SIZE, 0, door_open=True)
    c.update([at(1, 600, 500)], [], SIZE, 1, door_open=True)
    assert c.update([], [Disappeared(1, (600, 500), 1)], SIZE, 12) == []
    assert c.count_out == 0


def test_walking_past_closed_door_is_ignored():
    """關著門時在門邊出現或消失（例如走過門前的室內地板）都不計數。"""
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 850, 850)], [], SIZE, 0)
    c.update([at(1, 850, 850)], [], SIZE, 1)
    assert c.update([], [Disappeared(1, (850, 850), 1)], SIZE, 12) == []
    assert (c.count_in, c.count_out) == (0, 0)


def test_far_from_door_is_ignored_even_when_open():
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 100, 500)], [], SIZE, 0, door_open=True)
    c.update([at(1, 100, 500)], [], SIZE, 1, door_open=True)
    assert c.update([], [Disappeared(1, (100, 500), 1)], SIZE, 12) == []
    assert (c.count_in, c.count_out) == (0, 0)


def test_open_door_with_new_track_long_after_closing_is_ignored():
    c = EntranceCounter(ENTRANCE)
    c.update([], [], SIZE, 0, door_open=True)
    c.update([at(1, 750, 500)], [], SIZE, 10)
    assert c.update([at(1, 750, 500)], [], SIZE, 11) == []


def test_exit_without_entry_is_still_counted():
    c = EntranceCounter(ENTRANCE)
    c.update([at(1, 300, 500)], [], SIZE, 0)
    c.update([at(1, 750, 500)], [], SIZE, 1, door_open=True)
    c.update([], [Disappeared(1, (750, 500), 1)], SIZE, 12)
    assert (c.count_in, c.count_out) == (0, 1)


def test_door_sensor_open_close_and_person_masked():
    wall = np.full((1000, 1000, 3), 200, np.uint8)
    door = wall.copy()
    for x in range(700, 900, 30):
        cv2.rectangle(door, (x, 200), (x + 12, 900), (40, 60, 40), -1)
    s = DoorSensor()
    poly = [tuple(p) for p in ENTRANCE]
    assert s.update(wall, [], poly, 0) is False
    assert s.update(door, [], poly, 1) is True
    assert s.update(wall, [], poly, 2) is False
    # 人站在牆前造成的邊緣不算開門
    blocked = wall.copy()
    for x in range(720, 800, 20):
        cv2.rectangle(blocked, (x, 250), (x + 8, 640), (0, 0, 0), -1)
    who = person(upright(), track_id=1, number=1, box=(700, 240, 810, 650))
    assert s.update(blocked, [who], poly, 3) is False
    assert s.update(blocked, [], poly, 4) is False  # 漏偵測一張仍記得人框


def test_person_without_number_does_not_look_like_open_door():
    """走太快時追蹤器還沒給編號，仍要扣掉偵測到的人框。"""
    wall = np.full((1000, 1000, 3), 200, np.uint8)
    for x in range(720, 800, 20):
        cv2.rectangle(wall, (x, 250), (x + 8, 640), (0, 0, 0), -1)
    poly = [tuple(p) for p in ENTRANCE]
    assert DoorSensor().update(wall, [], poly, 0) is True
    assert DoorSensor().update(wall, [], poly, 0, [(700, 240, 810, 650)]) is False


def _room(wall: int, floor: int = 90) -> np.ndarray:
    img = np.full((1000, 1000, 3), floor, np.uint8)
    cv2.rectangle(img, (660, 0), (1000, 1000), (wall,) * 3, -1)
    return img


def test_door_sensor_ignores_sunlight_on_wall():
    """沒開燈時陽光照在牆上：光影邊緣柔和，不算開門。"""
    img = _room(150)
    cv2.rectangle(img, (740, 260), (860, 420), (245,) * 3, -1)
    sun = cv2.GaussianBlur(img, (0, 0), 18)
    s = DoorSensor()
    assert not any(s.update(sun, [], [tuple(p) for p in ENTRANCE], t) for t in range(5))


def test_door_sensor_dark_door_panel_without_sharp_edges():
    """門全開時門板蓋滿牆面，只剩木紋，靠牆面變暗判斷。"""
    img = _room(60, floor=150)
    for x in range(700, 900, 24):
        cv2.line(img, (x, 200), (x, 900), (75,) * 3, 6)
    assert DoorSensor().update(img, [], [tuple(p) for p in ENTRANCE], 0)


def test_door_sensor_glare_opens_then_expires():
    poly = [tuple(p) for p in ENTRANCE]
    s = DoorSensor()
    assert not s.update(_room(190), [], poly, 0)
    assert s.update(_room(255), [], poly, 1)            # 門外強光照進來
    assert not s.update(_room(255), [], poly, 30)       # 一直只有過曝，是陽光直射牆面
    assert not s.update(_room(190), [], poly, 31)
    assert not s.update(_room(255, floor=255), [], poly, 32)  # 剛開燈整個畫面過曝，維持原狀態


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
    d.add_entry(ZoneEvent("in", 2, 115.0))  # 隔太久才進來，不算跟著刷卡的人
    result = d.check(130)
    assert [e.number for e in result] == [2]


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

    # 上鎖狀態、有 1 筆刷卡（t=95）→ 第 1 人合法，第 2 人隔太久才進來，未刷卡
    src_locked = DoorApiSwipeSource(FakeDoorClient(False, [95.0]), cache_seconds=0)
    d = IntrusionDetector(src_locked, window_before=60, window_after=10)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    d.add_entry(ZoneEvent("in", 2, 116.0))
    assert [e.number for e in d.check(127.0)] == [2]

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


def test_followers_share_one_swipe_but_late_walk_in_does_not():
    class OneSwipe(NoSwipeSource):
        def swipes(self):
            return [100.0]

    d = IntrusionDetector(OneSwipe(), window_before=60, window_after=10)
    for n, t in ((1, 103.0), (2, 105.0), (3, 108.0), (4, 140.0)):  # 4 號趁門沒關好才進來
        d.add_entry(ZoneEvent("in", n, t))
    assert d.check(114) == []
    assert [e.number for t in (116, 119, 151) for e in d.check(t)] == [4]
