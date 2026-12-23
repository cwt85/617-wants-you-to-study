"""開門紀錄：把每次開門整理成一筆，連同期間的進出事件與前後畫面。

- 門打開就開始一筆，開門前 PRE_SECONDS 秒的畫面一併收進來。
- 離場要等追蹤跟丟才會確定，所以關門後再等 settle_seconds 秒才結案。
- 門一直開著時，每 MAX_OPEN_SECONDS 秒切成一筆，避免待確認的進出越積越多。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Shot:
    timestamp: float
    jpeg: bytes


@dataclass
class PassageEvent:
    row_id: int
    direction: str
    timestamp: float


@dataclass
class Passage:
    opened_at: float
    last_open: float
    closed_at: float | None = None
    continued: bool = False  # 門持續開著，接續上一筆
    flagged: bool = False    # 畫面太暗看不到後續，一定保留
    events: list[PassageEvent] = field(default_factory=list)
    shots: list[Shot] = field(default_factory=list)
    shot_interval: float = 0.0

    def distance(self, ts: float) -> float:
        """時間點離這次開門多遠；門開著的期間為 0。"""
        end = self.closed_at if self.closed_at is not None else float("inf")
        return max(self.opened_at - ts, ts - end, 0.0)

    def count(self, direction: str) -> int:
        return sum(e.direction == direction for e in self.events)


class PassageRecorder:
    PRE_SECONDS = 4.0          # 收進開門前幾秒的畫面（離場的人可能在開門前就被門擋住）
    POST_SECONDS = 2.5         # 關門後再收幾秒畫面
    SHOT_INTERVAL = 0.5
    SHOT_WIDTH = 960
    MAX_SHOTS = 40             # 單筆暫存上限，超過就隔張捨棄並拉長間隔
    KEEP_SHOTS = 6             # 結案時挑幾張存檔
    MERGE_SECONDS = 3.0        # 關門後幾秒內又偵測到開門，視為同一次
    ABSORB_SECONDS = 5.0       # 沒有人進出的紀錄，關門後幾秒內又開門就併入下一筆
    MIN_OPEN_SECONDS = 0.6     # 開門時間更短且沒有人進出，視為誤判
    MAX_OPEN_SECONDS = 300.0
    MAX_GAP_SECONDS = 30.0     # 畫面中斷超過此秒數，中斷前後視為不同次

    def __init__(self, settle_seconds: float = 14.0):
        self.settle_seconds = settle_seconds
        self._recent: deque[Shot] = deque()
        self._active: list[Passage] = []

    def update(self, now: float, door_open: bool, image: np.ndarray, events: list[PassageEvent]) -> list[Passage]:
        """每張畫面呼叫一次，回傳這次結案的紀錄。"""
        shot = self._take_shot(now, image)
        self._track_door(now, door_open)
        if shot is not None:
            for p in self._active:
                if p.closed_at is None or now - p.closed_at <= self.POST_SECONDS:
                    self._add_shot(p, shot)
        for e in events:
            if self._active:
                min(reversed(self._active), key=lambda p: p.distance(e.timestamp)).events.append(e)
        done = [p for p in self._active if p.closed_at is not None and now - p.closed_at >= self.settle_seconds]
        self._active = [p for p in self._active if p not in done]
        return [p for p in done if self._worth_keeping(p) and not self._absorb(p)]

    def flag(self, now: float) -> None:
        """門邊有人時畫面看不見了：沒有正在進行的開門紀錄就補一筆，交由人工確認。"""
        cur = self._active[-1] if self._active else None
        if cur is not None and (cur.closed_at is None or now - cur.closed_at <= self.MERGE_SECONDS):
            cur.flagged = True
            return
        self._active.append(Passage(now, now, closed_at=now, flagged=True, shot_interval=self.SHOT_INTERVAL,
                                    shots=list(self._recent)))

    def flush(self) -> list[Passage]:
        """停止分析時，把還沒結案的紀錄全部結案。"""
        done, self._active = self._active, []
        for p in done:
            if p.closed_at is None:
                p.closed_at = p.last_open
        self._recent.clear()
        return [p for p in done if self._worth_keeping(p)]

    def _absorb(self, p: Passage) -> bool:
        """開門途中被人擋住會切成兩筆；前一筆沒有人進出時，連同畫面併入下一筆。"""
        if p.events or p.flagged:
            return False
        following = next((q for q in self._active
                          if not q.continued and 0 <= q.opened_at - p.closed_at <= self.ABSORB_SECONDS), None)
        if following is None:
            return False
        first = following.shots[0].timestamp if following.shots else float("inf")
        following.shots = [s for s in p.shots if s.timestamp < first] + following.shots
        following.opened_at = p.opened_at
        return True

    def _worth_keeping(self, p: Passage) -> bool:
        return p.flagged or bool(p.events) or (not p.continued and p.last_open - p.opened_at >= self.MIN_OPEN_SECONDS)

    def _track_door(self, now: float, door_open: bool) -> None:
        cur = self._active[-1] if self._active else None
        if cur is not None and cur.closed_at is None and (
                not door_open or now - cur.last_open > self.MAX_GAP_SECONDS):
            cur.closed_at = cur.last_open
        if not door_open:
            return
        if cur is not None and cur.closed_at is not None and now - cur.closed_at <= self.MERGE_SECONDS:
            cur.closed_at = None
        continued = False
        if cur is not None and cur.closed_at is None:
            cur.last_open = now
            if now - cur.opened_at < self.MAX_OPEN_SECONDS:
                return
            cur.closed_at = now
            continued = True
        self._active.append(Passage(now, now, continued=continued, shot_interval=self.SHOT_INTERVAL,
                                    shots=[s for s in self._recent if s.timestamp < now]))

    def _take_shot(self, now: float, image: np.ndarray) -> Shot | None:
        while self._recent and not 0 <= now - self._recent[0].timestamp <= self.PRE_SECONDS:
            self._recent.popleft()
        if self._recent and now - self._recent[-1].timestamp < self.SHOT_INTERVAL:
            return None
        h, w = image.shape[:2]
        if w > self.SHOT_WIDTH:
            image = cv2.resize(image, (self.SHOT_WIDTH, round(h * self.SHOT_WIDTH / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        shot = Shot(now, jpg.tobytes())
        self._recent.append(shot)
        return shot

    def _add_shot(self, p: Passage, shot: Shot) -> None:
        if p.shots and shot.timestamp - p.shots[-1].timestamp < p.shot_interval:
            return
        p.shots.append(shot)
        if len(p.shots) > self.MAX_SHOTS:
            pinned = {id(_nearest(p.shots, e.timestamp)) for e in p.events}
            p.shots = [s for i, s in enumerate(p.shots) if i % 2 == 0 or id(s) in pinned]
            p.shot_interval *= 2

    @classmethod
    def pick_shots(cls, p: Passage) -> list[Shot]:
        """挑出頭尾、每個進出事件當下，其餘平均分布，依時間排序。"""
        if len(p.shots) <= cls.KEEP_SHOTS:
            return list(p.shots)
        chosen = [p.shots[0], p.shots[-1]]
        for e in p.events:
            s = _nearest(p.shots, e.timestamp)
            if s not in chosen and len(chosen) < cls.KEEP_SHOTS:
                chosen.append(s)
        while len(chosen) < cls.KEEP_SHOTS:
            chosen.append(max((s for s in p.shots if s not in chosen),
                              key=lambda s: min(abs(s.timestamp - c.timestamp) for c in chosen)))
        return sorted(chosen, key=lambda s: s.timestamp)


def _nearest(shots: list[Shot], ts: float) -> Shot:
    return min(shots, key=lambda s: abs(s.timestamp - ts))
