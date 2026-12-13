"""計時規則：門檻、grace 中斷、重複提醒、照實際時間累計。"""

from vision.behaviors import Action, BehaviorTimer

TH = {"B1": 10.0}


def run(timer, schedule):
    """schedule: [(時間, 是否成立)]，回傳所有事件 (時間, action, duration)。"""
    out = []
    for t, active in schedule:
        results = {3: {"B1": (active, 0.8)}} if active is not None else {}
        for ev in timer.step(t, results, TH):
            out.append((t, ev.action, round(ev.duration, 2)))
    return out


def test_trigger_after_threshold():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=300)
    events = run(timer, [(t * 0.2, True) for t in range(60)])  # 每秒 5 張，共 12 秒
    assert events[0][1] == Action.TRIGGER
    assert events[0][0] == 10.0  # 剛好第 10 秒觸發
    assert len(events) == 1  # 只觸發一次


def test_low_fps_still_counts_real_time():
    """每 2 秒才分析一張（掉張數），時間仍照實際經過算。"""
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=300)
    events = run(timer, [(t, True) for t in range(0, 14, 2)])
    assert events[0][:2] == (10, Action.TRIGGER)


def test_short_gap_keeps_accumulated_time():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=300)
    schedule = [(t, True) for t in range(0, 6)] + [(t, False) for t in range(6, 8)] + [(t, True) for t in range(8, 12)]
    events = run(timer, schedule)
    # 第 5 秒後中斷 2 秒（< 3 秒），沿用 → 第 10 秒觸發
    assert events[0][:2] == (10, Action.TRIGGER)


def test_long_gap_resets():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=300)
    schedule = [(t, True) for t in range(0, 6)] + [(t, False) for t in range(6, 11)] + [(t, True) for t in range(11, 20)]
    events = run(timer, schedule)
    # 中斷 5 秒 → 重新從 11 秒開始算 → 21 秒才會觸發，這段期間不會觸發
    assert events == []


def test_person_missing_counts_as_inactive():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=300)
    schedule = [(t, True) for t in range(0, 12)] + [(t, None) for t in range(12, 17)]
    events = run(timer, schedule)
    assert [e[1] for e in events] == [Action.TRIGGER, Action.END]
    assert events[1][2] == 11.0  # 結束時長算到最後一次成立


def test_repeat_reminder():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=60)
    events = run(timer, [(t, True) for t in range(0, 131)])
    actions = [(t, a) for t, a, _ in events]
    assert actions == [(10, Action.TRIGGER), (70, Action.REPEAT), (130, Action.REPEAT)]


def test_unalerted_episode_leaves_no_record():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=60)
    events = run(timer, [(t, True) for t in range(5)] + [(t, False) for t in range(5, 10)])
    assert events == []


def test_end_all():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=60)
    run(timer, [(t, True) for t in range(12)])
    ended = timer.end_all()
    assert len(ended) == 1 and ended[0].action == Action.END
    assert timer.ongoing(12) == {}
