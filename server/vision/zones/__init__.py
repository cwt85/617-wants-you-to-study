"""入口區、進出計數、闖空門偵測（規格 2.4）。

鏡頭拍不到門，但拍得到門附近，所以在畫面上框一塊「入口區」：
- 進場：人從入口區走進室內（狀態 入口區 → 室內）。
- 離場：人從室內走進入口區後消失（追蹤跟丟超過容忍時間，且最後位置在入口區）。

闖空門：進場後，在 [進場前 N 秒, 進場後 M 秒] 內找不到刷卡紀錄 → 警報。
因為刷卡可能比人晚一點被記錄，所以進場後要等 M 秒才下結論。
刷卡來源做成可抽換介面（SwipeSource），開發時讀模擬檔。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..track import Disappeared
from ..types import Person

log = logging.getLogger(__name__)


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """射線法：從點往右射一條線，穿過多邊形邊界奇數次就在裡面。"""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):  # 這條邊跨過水平線 y
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class ZoneEvent:
    direction: str            # "in" | "out"
    number: int
    timestamp: float
    intrusion: bool = False   # 只有 "in" 會被判定


@dataclass
class _TrackState:
    in_entrance: bool
    was_indoor: bool = False   # 曾經在室內出現過（離場的必要條件）
    came_from_entrance: bool = False


class EntranceCounter:
    def __init__(self, polygon: list[list[float]] | None = None):
        self.set_polygon(polygon or [])
        self._states: dict[int, _TrackState] = {}
        self.count_in = 0
        self.count_out = 0

    @property
    def occupancy(self) -> int:
        """場域人數 = 進場 − 離場；漏算時可能是負數。"""
        return self.count_in - self.count_out

    def set_polygon(self, polygon: list[list[float]]) -> None:
        """polygon 是 0~1 的比例座標；少於 3 點代表不啟用。"""
        self.polygon = [(float(x), float(y)) for x, y in polygon] if len(polygon) >= 3 else []

    @property
    def enabled(self) -> bool:
        return bool(self.polygon)

    def _inside(self, center: tuple[float, float], size: tuple[int, int]) -> bool:
        w, h = size
        return point_in_polygon(center[0] / w, center[1] / h, self.polygon)

    def update(self, people: list[Person], gone: list[Disappeared], size: tuple[int, int], now: float) -> list[ZoneEvent]:
        """size = (寬, 高)。每張畫面呼叫一次。"""
        if not self.enabled:
            return []
        events: list[ZoneEvent] = []
        for p in people:
            inside = self._inside(p.center, size)
            st = self._states.get(p.number)
            if st is None:
                # 第一次出現：記住是不是從入口區冒出來的
                self._states[p.number] = _TrackState(in_entrance=inside, was_indoor=not inside, came_from_entrance=inside)
                continue
            if st.in_entrance and not inside:
                # 入口區 → 室內 = 進場（同一人只算一次，避免在邊界來回抖動重複計數）
                if st.came_from_entrance:
                    events.append(ZoneEvent("in", p.number, now))
                    self.count_in += 1
                    st.came_from_entrance = False
            if not inside:
                st.was_indoor = True
            st.in_entrance = inside

        for g in gone:
            st = self._states.pop(g.number, None)
            if st is None:
                continue
            if st.in_entrance and st.was_indoor and self._inside(g.center, size):
                events.append(ZoneEvent("out", g.number, g.last_seen))
                self.count_out += 1
        return events

    def reset(self) -> None:
        """每日 0 點歸零。"""
        self._states.clear()
        self.count_in = 0
        self.count_out = 0


# ---------- 刷卡紀錄來源 ----------

class SwipeSource(ABC):
    @abstractmethod
    def swipes(self) -> list[float]:
        """所有刷卡時間（Unix timestamp）。"""


class NoSwipeSource(SwipeSource):
    def swipes(self) -> list[float]:
        return []


class FileSwipeSource(SwipeSource):
    """模擬檔：每行一個 ISO 8601 時間（沒寫時區當 UTC），# 開頭為註解。檔案變更時自動重讀。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._mtime = None
        self._cache: list[float] = []

    def swipes(self) -> list[float]:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            return []
        if mtime != self._mtime:
            self._mtime = mtime
            out = []
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    dt = datetime.fromisoformat(line)
                except ValueError:
                    log.warning("刷卡檔格式錯誤：%s", line)
                    continue
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                out.append(dt.timestamp())
            self._cache = sorted(out)
        return self._cache


def create_swipe_source(cfg: dict, base_dir: Path) -> SwipeSource:
    if cfg.get("type") == "file":
        p = Path(cfg.get("path", "data/swipes.txt"))
        return FileSwipeSource(p if p.is_absolute() else base_dir / p)
    return NoSwipeSource()


@dataclass
class IntrusionDetector:
    """進場後等 window_after 秒，再檢查前後時間窗內有沒有刷卡。一次刷卡只抵銷一次進場。"""

    source: SwipeSource
    window_before: float = 60.0
    window_after: float = 15.0
    _pending: list[ZoneEvent] = field(default_factory=list)
    _used: set[float] = field(default_factory=set)

    def add_entry(self, event: ZoneEvent) -> None:
        self._pending.append(event)

    def check(self, now: float) -> list[ZoneEvent]:
        """回傳已經可以下結論、而且「沒有刷卡」的進場事件。"""
        ready = [e for e in self._pending if now - e.timestamp >= self.window_after]
        if not ready:
            return []
        self._pending = [e for e in self._pending if e not in ready]
        swipes = self.source.swipes()
        intrusions = []
        for e in ready:
            match = next(
                (s for s in swipes
                 if s not in self._used and e.timestamp - self.window_before <= s <= e.timestamp + self.window_after),
                None,
            )
            if match is None:
                e.intrusion = True
                intrusions.append(e)
            else:
                self._used.add(match)
        return intrusions
