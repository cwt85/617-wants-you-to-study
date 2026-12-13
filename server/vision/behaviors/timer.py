"""行為計時：決定一次「事件」何時開始、何時超過門檻、何時結束。

規則（規格 2.1、2.5）：
- 持續時間 = 現在時間 - 開始時間（用畫面的 timestamp，不是數張數），
  所以分析張數掉下來也不會漏算。
- 行為中斷不超過 grace 秒又出現 → 同一次事件繼續算；超過 → 事件結束，下次從 0 算。
- 第一次超過門檻 → TRIGGER（發警報、存截圖、寫資料庫）。
- 之後若一直沒停，每 repeat 秒 → REPEAT（再提醒一次）。
- 事件結束 → END（只更新紀錄，不通知）；沒超過門檻就結束的事件直接丟掉，不寫資料庫，
  否則每次低頭一下都會變成一筆紀錄。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    TRIGGER = "trigger"
    REPEAT = "repeat"
    END = "end"


@dataclass
class Episode:
    number: int
    code: str
    start: float
    last_active: float
    conf_sum: float = 0.0
    conf_n: int = 0
    alerted_at: float | None = None   # 第一次超過門檻的時間
    last_alert: float | None = None   # 最近一次發通知的時間
    event_id: int | None = None       # 資料庫裡對應的事件 id（TRIGGER 之後由外部填）
    extra: dict = field(default_factory=dict)

    def duration(self, now: float | None = None) -> float:
        """事件長度。進行中時算到 now；中斷等待中（grace）則只算到最後一次成立。"""
        end = self.last_active if now is None else max(self.last_active, now)
        return end - self.start

    @property
    def confidence(self) -> float:
        return self.conf_sum / self.conf_n if self.conf_n else 0.0


@dataclass
class TimerEvent:
    action: Action
    episode: Episode
    duration: float


class BehaviorTimer:
    def __init__(self, grace_seconds: float = 3.0, repeat_seconds: float = 300.0):
        self.grace = grace_seconds
        self.repeat = repeat_seconds
        self._episodes: dict[tuple[int, str], Episode] = {}

    def step(
        self,
        now: float,
        results: dict[int, dict[str, tuple[bool, float]]],
        thresholds: dict[str, float],
    ) -> list[TimerEvent]:
        """餵入這一張畫面的判定結果。

        results: 編號 → {行為代號: (是否成立, 信心)}；畫面上沒出現的人不用給，視為不成立。
        thresholds: 行為代號 → 門檻秒數。
        """
        out: list[TimerEvent] = []

        # 1) 成立的行為：延續或開新事件
        for number, per_behavior in results.items():
            for code, (active, conf) in per_behavior.items():
                if not active:
                    continue
                key = (number, code)
                ep = self._episodes.get(key)
                if ep is None or now - ep.last_active > self.grace:
                    if ep is not None:  # 舊事件其實早就該結束了
                        out += self._close(key, ep)
                    ep = Episode(number=number, code=code, start=now, last_active=now)
                    self._episodes[key] = ep
                ep.last_active = now
                ep.conf_sum += conf
                ep.conf_n += 1

                dur = ep.duration()
                limit = thresholds.get(code)
                if limit is None:
                    continue
                if ep.alerted_at is None and dur >= limit:
                    ep.alerted_at = ep.last_alert = now
                    out.append(TimerEvent(Action.TRIGGER, ep, dur))
                elif ep.alerted_at is not None and self.repeat > 0 and now - ep.last_alert >= self.repeat:
                    ep.last_alert = now
                    out.append(TimerEvent(Action.REPEAT, ep, dur))

        # 2) 超過 grace 沒再成立的事件 → 結束
        for key, ep in list(self._episodes.items()):
            if now - ep.last_active > self.grace:
                out += self._close(key, ep)
        return out

    def end_all(self) -> list[TimerEvent]:
        """強制結束所有事件（每日歸零、程式關閉時用）。"""
        out: list[TimerEvent] = []
        for key, ep in list(self._episodes.items()):
            out += self._close(key, ep)
        return out

    def _close(self, key, ep: Episode) -> list[TimerEvent]:
        self._episodes.pop(key, None)
        if ep.alerted_at is None:
            return []  # 沒超過門檻，不留紀錄
        return [TimerEvent(Action.END, ep, ep.duration())]

    def ongoing(self, now: float) -> dict[int, dict[str, float]]:
        """目前成立中（含 grace 等待中）的事件：編號 → {行為代號: 已持續秒數}，給畫面標註用。"""
        out: dict[int, dict[str, float]] = {}
        for (number, code), ep in self._episodes.items():
            if now - ep.last_active <= self.grace:
                out.setdefault(number, {})[code] = ep.duration()
        return out
