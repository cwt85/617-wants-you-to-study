"""每日流水號：沿用、找回、歸零。"""

from datetime import datetime
from zoneinfo import ZoneInfo

from conftest import person, upright

from vision.track import DailyNumberer

TPE = ZoneInfo("Asia/Taipei")
T0 = datetime(2026, 12, 13, 15, 0, tzinfo=TPE).timestamp()


def p(track_id, x=0):
    return person(upright(dx=x), track_id=track_id, number=None, box=(x, 40, x + 200, 260))


def test_sequential_numbers():
    n = DailyNumberer()
    people = [p(11, 0), p(12, 500)]
    n.assign(people, T0)
    assert [x.number for x in people] == [1, 2]
    people = [p(11, 0), p(12, 500), p(13, 1000)]
    n.assign(people, T0 + 0.2)
    assert [x.number for x in people] == [1, 2, 3]


def test_rematch_within_lost_seconds():
    n = DailyNumberer(lost_seconds=3)
    n.assign([p(11, 0)], T0)
    n.assign([], T0 + 1)          # 跟丟
    again = p(99, 30)             # 追蹤器給了新 id，但位置很近
    n.assign([again], T0 + 2.5)
    assert again.number == 1


def test_no_rematch_after_lost_seconds():
    n = DailyNumberer(lost_seconds=3)
    n.assign([p(11, 0)], T0)
    _, gone = n.assign([], T0 + 4)
    assert [g.number for g in gone] == [1]
    again = p(99, 30)
    n.assign([again], T0 + 4.2)
    assert again.number == 2


def test_no_rematch_if_far_away():
    n = DailyNumberer(lost_seconds=3)
    n.assign([p(11, 0)], T0)
    n.assign([], T0 + 1)
    far = p(99, 2000)
    n.assign([far], T0 + 1.2)
    assert far.number == 2


def test_daily_reset_at_taipei_midnight():
    n = DailyNumberer()
    before = datetime(2026, 12, 13, 23, 59, 59, tzinfo=TPE).timestamp()
    n.assign([p(11), p(12, 500)], before)
    after = [p(11), p(12, 500)]
    reset, _ = n.assign(after, before + 2)
    assert reset
    assert sorted(x.number for x in after) == [1, 2]
    newcomer = p(13, 1000)
    n.assign(after + [newcomer], before + 3)
    assert newcomer.number == 3
