"""行為計時：決定一次「事件」何時開始、何時超過門檻、冷卻與第二階段升級、何時結束。

規則（規格 2.1、2.5 + 冷卻／第二階段擴充）：
- 持續時間 = 現在時間 - 開始時間（用畫面的 timestamp，不是數張數），
  所以分析張數掉下來也不會漏算。
- 行為中斷不超過 grace 秒又出現 → 同一次事件繼續算；超過 → 事件結束。
- 第一次超過門檻（第一階段）→ TRIGGER（發警報、存截圖、寫資料庫）。
- 同一個人（優先以人臉身分鍵辨識）發過警報後進入冷卻（cooldown 秒）：
  - 冷卻期內若中斷一下又繼續摸魚，會自動接續原本的累計起始時間，不重發第一階段洗版。
  - 若設有第二階段門檻（stage2 秒，例如 60 秒），累計滿 stage2 秒即發第二階段升級提醒（REPEAT，例如「已1分鐘」）。
  - 進入第二階段（或未設第二階段）後若仍未停止，每隔 repeat 秒再提醒一次（REPEAT）。
  - 若安分超過 cooldown 秒都沒再摸魚，冷卻解除，下次才重新從第一階段起算。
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
    stage: int = 0                    # 0=尚未警報, 1=第一階段已發, 2=第二階段已發
    identity: str | None = None       # 同人識別鍵（例如 face:12 或 no:3）
    emitted: bool = False             # 這次 episode 本身是否發出過 TRIGGER 或 REPEAT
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


@dataclass
class _AlertHistory:
    streak_start: float
    last_active: float
    last_alert: float
    stage: int


class BehaviorTimer:
    def __init__(
        self,
        grace_seconds: float = 3.0,
        repeat_seconds: float = 300.0,
        cooldown_seconds: float = 0.0,
        stage2_seconds: float = 0.0,
    ):
        self.grace = grace_seconds
        self.repeat = repeat_seconds
        self.cooldown = cooldown_seconds
        self.stage2 = stage2_seconds
        self._episodes: dict[tuple[int, str], Episode] = {}
        self._history: dict[tuple[str, str], _AlertHistory] = {}

    def step(
        self,
        now: float,
        results: dict[int, dict[str, tuple[bool, float]]],
        thresholds: dict[str, float],
        identities: dict[int, str] | None = None,
    ) -> list[TimerEvent]:
        """餵入這一張畫面的判定結果。

        results: 編號 → {行為代號: (是否成立, 信心)}；畫面上沒出現的人不用給，視為不成立。
        thresholds: 行為代號 → 門檻秒數。
        identities: 編號 → 同人識別鍵（有臉用 face:<id>，沒臉用 no:<number>）。
        """
        out: list[TimerEvent] = []

        # 1) 成立的行為：延續或開新事件
        for number, per_behavior in results.items():
            ident = (identities or {}).get(number, f"no:{number}")
            for code, (active, conf) in per_behavior.items():
                if not active:
                    continue
                key = (number, code)
                ep = self._episodes.get(key)
                if ep is None or now - ep.last_active > self.grace:
                    if ep is not None:  # 舊事件其實早就該結束了
                        out += self._close(key, ep)
                    ep = self._start_episode(number, code, ident, now)
                    self._episodes[key] = ep
                else:
                    # 進行中若剛好認出人臉，把身分鍵同步升級成 face:<id>
                    if ep.identity != ident and ep.alerted_at is not None:
                        old_h = self._history.pop((ep.identity, code), None) if ep.identity else None
                        if old_h is not None:
                            self._history[(ident, code)] = old_h
                    ep.identity = ident

                ep.last_active = now
                ep.conf_sum += conf
                ep.conf_n += 1

                hkey = (ident, code)
                if hkey in self._history:
                    self._history[hkey].last_active = now

                dur = ep.duration()
                limit = thresholds.get(code)
                if limit is None:
                    continue

                # 第一階段：首次達門檻
                if ep.stage == 0 and dur >= limit:
                    ep.stage = 1
                    ep.alerted_at = ep.last_alert = now
                    ep.emitted = True
                    self._history[hkey] = _AlertHistory(ep.start, now, now, stage=1)
                    out.append(TimerEvent(Action.TRIGGER, ep, dur))
                # 第二階段：已發過第一階段，累計滿 stage2 秒（例如 60 秒 →「已1分鐘」）
                elif ep.stage == 1 and self.stage2 > 0 and dur >= self.stage2:
                    min_gap = max(1.0, min(self.cooldown, self.stage2 - limit)) if self.stage2 > limit else self.cooldown
                    if ep.last_alert is None or now - ep.last_alert >= min_gap:
                        ep.stage = 2
                        ep.last_alert = now
                        ep.emitted = True
                        self._history[hkey] = _AlertHistory(ep.start, now, now, stage=2)
                        out.append(TimerEvent(Action.REPEAT, ep, dur))
                # 後續重複提醒（未設第二階段，或已進入第二階段後仍沒停）
                elif ep.stage >= 1 and (self.stage2 <= 0 or ep.stage >= 2):
                    interval = max(self.repeat, self.cooldown) if self.repeat > 0 else 0.0
                    if interval > 0 and ep.last_alert is not None and now - ep.last_alert >= interval:
                        ep.last_alert = now
                        ep.emitted = True
                        self._history[hkey] = _AlertHistory(ep.start, now, now, stage=ep.stage)
                        out.append(TimerEvent(Action.REPEAT, ep, dur))

        # 2) 超過 grace 沒再成立的事件 → 結束
        for key, ep in list(self._episodes.items()):
            if now - ep.last_active > self.grace:
                out += self._close(key, ep)
        return out

    def _start_episode(self, number: int, code: str, ident: str, now: float) -> Episode:
        """開新事件；若同一人仍在冷卻期內，延續上次累計起始時間與階段，避免洗版。"""
        hkey = (ident, code)
        hist = self._history.get(hkey)
        if hist is not None and self.cooldown > 0:
            if now - hist.last_active <= self.cooldown:
                return Episode(
                    number=number,
                    code=code,
                    start=hist.streak_start,
                    last_active=now,
                    alerted_at=hist.last_alert,
                    last_alert=hist.last_alert,
                    stage=hist.stage,
                    identity=ident,
                )
            self._history.pop(hkey, None)
        return Episode(number=number, code=code, start=now, last_active=now, identity=ident)

    def end_all(self) -> list[TimerEvent]:
        """強制結束所有事件（每日歸零、程式關閉時用）。"""
        out: list[TimerEvent] = []
        for key, ep in list(self._episodes.items()):
            out += self._close(key, ep)
        return out

    def reset_history(self) -> None:
        """跨日時清除同人冷卻紀錄。"""
        self._history.clear()

    def _close(self, key, ep: Episode) -> list[TimerEvent]:
        self._episodes.pop(key, None)
        if ep.identity is not None and (ep.identity, ep.code) in self._history:
            self._history[(ep.identity, ep.code)].last_active = ep.last_active
        if not ep.emitted:
            return []  # 沒發過通知（未達門檻，或冷卻期內延續但未達第二階段），不發 END
        return [TimerEvent(Action.END, ep, ep.duration())]

    def ongoing(self, now: float) -> dict[int, dict[str, float]]:
        """目前成立中（含 grace 等待中）的事件：編號 → {行為代號: 已持續秒數}，給畫面標註用。"""
        out: dict[int, dict[str, float]] = {}
        for (number, code), ep in self._episodes.items():
            if now - ep.last_active <= self.grace:
                out.setdefault(number, {})[code] = ep.duration()
        return out
