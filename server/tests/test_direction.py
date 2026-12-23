"""回報進出方向：刷卡歸屬、不明確時不回報、重試與開關。"""

import pytest

from vision.zones.direction import DirectionReporter
from vision.zones.passages import Passage, PassageEvent


def passage(opened, closed, *events, **kw):
    return Passage(opened, closed, closed_at=closed, events=[PassageEvent(0, d, t) for d, t in events], **kw)


class Door:
    configured = True

    def __init__(self, swipes, fail=0):
        self.swipes, self.fail, self.sent = swipes, fail, []

    def recent_swipes(self, seconds):
        return self.swipes

    def report_direction(self, swipe_id, direction):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("HTTP 500")
        self.sent.append((swipe_id, direction))


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(DirectionReporter, "RETRY_SECONDS", 0)

    def run(door, *passages, enabled=True):
        r = DirectionReporter()
        for p in passages:
            found = r.window(p)
            if found:
                r._run(door, enabled, *found)
        return door.sent

    return run


def test_swipe_before_opening_gets_camera_direction(report):
    door = Door([(1, 60.0), (2, 97.0)])
    assert report(door, passage(100, 106, ("out", 103.4))) == [(2, "exit")]


def test_repeated_swipes_all_get_same_direction(report):
    assert report(Door([(1, 96.0), (2, 98.0)]), passage(100, 106, ("in", 102))) == [(1, "entry"), (2, "entry")]


def test_mixed_empty_or_dark_opening_is_not_reported(report):
    door = Door([(1, 98.0)])
    assert report(door, passage(100, 106, ("in", 102), ("out", 104))) == []
    assert report(door, passage(100, 106)) == []
    assert report(door, passage(100, 106, ("out", 103), flagged=True)) == []


def test_swipe_belongs_to_only_one_opening(report):
    door = Door([(1, 98.0), (2, 107.0)])
    assert report(door, passage(100, 106, ("out", 103)), passage(109, 113, ("in", 111))) == [(1, "exit"), (2, "entry")]


def test_failure_is_retried_without_repeating(report):
    assert report(Door([(1, 97.0), (2, 98.0)], fail=2), passage(100, 106, ("out", 103))) == [(1, "exit"), (2, "exit")]


def test_disabled_only_logs(report, caplog):
    caplog.set_level("INFO")
    assert report(Door([(1, 98.0)]), passage(100, 106, ("out", 103)), enabled=False) == []
    assert "刷卡 1 鏡頭判定為離開（未開啟回報）" in caplog.text
