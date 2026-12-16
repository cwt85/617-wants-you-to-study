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


def test_global_min_distance_rematch_prevents_id_swap():
    """兩人同時消失又以新 track_id 重現，即使偵測順序反轉，全域最小距離配對也不應互相搶號。"""
    n = DailyNumberer(lost_seconds=5)
    n.assign([p(11, 100), p(12, 300)], T0)  # #1 在 x=100, #2 在 x=300
    n.assign([], T0 + 1)
    # 重現時順序反過來，且新 #1 偏右(x=180 仍較近 #1)，新 #2 在 x=310（超近 #2）
    a_near_2 = p(91, 310)
    b_near_1 = p(92, 180)
    # 若用舊的順序貪婪，把 b_near_1 放前面沒問題，但把較近中間的放前面可能搶錯；測兩種順序都要正確配對
    n.assign([b_near_1, a_near_2], T0 + 2)
    assert b_near_1.number == 1 and a_near_2.number == 2
