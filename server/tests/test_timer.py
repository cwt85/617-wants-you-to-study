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


def test_disabled_behavior_not_in_ongoing():
    """門檻為停用（不在 thresholds 裡）的舊規則不應進入計時或顯示第二條讀條。"""
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=60)
    timer.step(0.0, {1: {"B0": (True, 0.85), "B1": (True, 0.75)}}, {"B0": 12.0})
    timer.step(5.0, {1: {"B0": (True, 0.85), "B1": (True, 0.75)}}, {"B0": 12.0})
    assert list(timer.ongoing(5.0)[1].keys()) == ["B0"]


def test_end_all():
    timer = BehaviorTimer(grace_seconds=3, repeat_seconds=60)
    run(timer, [(t, True) for t in range(12)])
    ended = timer.end_all()
    assert len(ended) == 1 and ended[0].action == Action.END
    assert timer.ongoing(12) == {}


def test_stage2_escalation_continuous():
    """第一階段 12 秒觸發後，持續不停到 60 秒進入第二階段（已1分鐘），之後依 repeat 提醒。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    for t in range(0, 365):
        for ev in timer.step(float(t), {1: {"B0": (True, 0.85)}}, th):
            fired.append((t, ev.action, int(ev.duration)))
    assert fired == [
        (12, Action.TRIGGER, 12),
        (60, Action.REPEAT, 60),
        (360, Action.REPEAT, 360),
    ]


def test_cooldown_prevents_spam_and_continues_to_stage2():
    """12 秒觸發後安分 16 秒再摸魚：不把中間安分時間算進去，真實累計滿 60 秒才發第二階段（累計）。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    # 0..14s 摸魚（14s，12s 觸發第一階段）；15..30s 安分 16s；31..80s 再摸魚（31..77s 為 46s，真實累計 14+46=60s）
    for t in range(0, 81):
        active = t <= 14 or t >= 31
        for ev in timer.step(float(t), {1: {"B0": (active, 0.85)}}, th):
            fired.append((t, ev.action, int(ev.duration), int(ev.total_duration or 0), ev.cumulative))
    assert fired == [
        (12, Action.TRIGGER, 12, 12, False),
        (20, Action.END, 14, 14, False),
        (77, Action.REPEAT, 46, 60, True),
    ]


def test_cooldown_does_not_inflate_study_time():
    """摸魚 12s 後安分 55s（< cooldown 60s）再看手機 3s：真實累計僅 15s，不應誤觸 60s 第二階段。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    for t in range(0, 75):
        active = t <= 12 or (68 <= t <= 71)
        for ev in timer.step(float(t), {1: {"B0": (active, 0.85)}}, th):
            fired.append((t, ev.action, int(ev.duration), int(ev.total_duration or 0)))
    assert fired == [
        (12, Action.TRIGGER, 12, 12),
        (18, Action.END, 12, 12),
    ]


def test_cooldown_tracks_same_face_across_number_change():
    """同一個人跟丟換編號（#1 -> #2），只要人臉識別鍵相同（face:7），冷卻內仍不重複洗版且真實累計滿 60 秒才升級。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    for t in range(0, 15):  # 0..14s，真實摸魚 14s
        for ev in timer.step(float(t), {1: {"B0": (True, 0.85)}}, th, identities={1: "face:7"}):
            fired.append((t, ev.episode.number, ev.action, int(ev.duration), int(ev.total_duration or 0), ev.cumulative))
    # 消失 10 秒後以新編號 #2 重新出現（同一個人 face:7）
    for t in range(15, 25):
        timer.step(float(t), {}, th)
    # 25..75s 再摸魚：25..71s 經過 46s，真實累計 14+46=60s
    for t in range(25, 75):
        for ev in timer.step(float(t), {2: {"B0": (True, 0.85)}}, th, identities={2: "face:7"}):
            fired.append((t, ev.episode.number, ev.action, int(ev.duration), int(ev.total_duration or 0), ev.cumulative))
    assert fired == [
        (12, 1, Action.TRIGGER, 12, 12, False),
        (71, 2, Action.REPEAT, 46, 60, True),
    ]


def test_cooldown_adopted_when_face_recognized_mid_episode():
    """新編號 #2 剛開始摸魚時還沒認出臉，第 5 秒認出是正在冷卻的 face:7 → 立刻接軌冷卻，不於第 12 秒重發第一階段。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    for t in range(0, 14):
        for ev in timer.step(float(t), {1: {"B0": (True, 0.85)}}, th, identities={1: "face:7"}):
            fired.append((t, ev.episode.number, ev.action))
    for t in range(14, 25):
        timer.step(float(t), {}, th)
    # #2 在 t=25..29 還沒認出臉，t=30 認出是 face:7
    for t in range(25, 45):
        ident = {2: "face:7"} if t >= 30 else {2: "no:2"}
        for ev in timer.step(float(t), {2: {"B0": (True, 0.85)}}, th, identities=ident):
            fired.append((t, ev.episode.number, ev.action))
    assert fired == [(12, 1, Action.TRIGGER)]


def test_cooldown_resets_after_behaving():
    """安分超過冷卻時間（> 60 秒）後再次摸魚，才重新從第一階段（12 秒）起算。"""
    timer = BehaviorTimer(grace_seconds=5, repeat_seconds=300, cooldown_seconds=60, stage2_seconds=60)
    th = {"B0": 12.0}
    fired = []
    for t in range(0, 14):
        for ev in timer.step(float(t), {1: {"B0": (True, 0.85)}}, th):
            fired.append((t, ev.action, int(ev.duration)))
    # 安分 75 秒（14..89s）
    for t in range(14, 90):
        timer.step(float(t), {1: {"B0": (False, 0.0)}}, th)
    # 90s 重新開始摸魚 → 102s 應重新觸發第一階段（12 秒）
    for t in range(90, 105):
        for ev in timer.step(float(t), {1: {"B0": (True, 0.85)}}, th):
            fired.append((t, ev.action, int(ev.duration)))
    assert fired == [
        (12, Action.TRIGGER, 12),
        (102, Action.TRIGGER, 12),
    ]
