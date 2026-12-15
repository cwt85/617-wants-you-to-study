"""入口區進出計數與闖空門。"""

from conftest import person, upright

from vision.track import Disappeared
from vision.zones import EntranceCounter, FileSwipeSource, IntrusionDetector, NoSwipeSource, ZoneEvent, point_in_polygon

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
