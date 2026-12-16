"""入口區、進出計數、闖空門偵測與進場雙清晰截圖挑選（規格 2.4）。

流程：
- 進場：人從入口區走進室內（狀態 入口區 → 室內）。
- 離場：人從室內走進入口區後消失（追蹤跟丟超過容忍時間，且最後位置在入口區）。
- 進場後 3~4 秒內持續緩衝該人員畫面，計算銳利度（Laplacian 方差）。
- 等 window_after 秒檢查刷卡紀錄（檔案模擬或門禁 HTTP API）：
  - 有刷卡 → 丟棄緩衝畫面。
  - 無刷卡 → 挑出時間間隔至少 min_gap_seconds、最不糊的 2 張圖發群組警報。
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..door import DoorClient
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


# ---------- 進場雙清晰截圖挑選 ----------

def sharpness_score(image: np.ndarray, box: tuple[float, float, float, float] | None = None) -> float:
    """用 Laplacian 方差評估清晰度；有提供人員框時只評估該人員區域，並獎勵較完整的身形。"""
    h, w = image.shape[:2]
    region = image
    completeness = 1.0
    if box is not None:
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2]))
        y2 = min(h, int(box[3]))
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            region = image[y1:y2, x1:x2]
            area_ratio = ((x2 - x1) * (y2 - y1)) / max(float(w * h), 1.0)
            completeness = min(1.5, 0.7 + area_ratio * 4.0)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return var * completeness


@dataclass
class _EntrySample:
    timestamp: float
    score: float
    image: np.ndarray


@dataclass
class _EntryCapture:
    person_no: int
    started_at: float
    samples: list[_EntrySample] = field(default_factory=list)


class EntryFrameBuffer:
    """進場後在 capture_seconds 內持續收集候選畫面，確認闖空門時挑 2 張時間錯開且最清楚的圖。"""

    def __init__(self, capture_seconds: float = 4.0, sample_gap_seconds: float = 0.35, max_samples: int = 12):
        self.capture_seconds = capture_seconds
        self.sample_gap_seconds = sample_gap_seconds
        self.max_samples = max_samples
        self._slots: dict[int, _EntryCapture] = {}

    def start(self, row_id: int, person_no: int, ts: float, image: np.ndarray,
              box: tuple[float, float, float, float] | None = None, has_face: bool = False) -> None:
        score = sharpness_score(image, box) * (1.25 if has_face else 1.0)
        self._slots[row_id] = _EntryCapture(
            person_no=person_no,
            started_at=ts,
            samples=[_EntrySample(ts, score, image.copy())],
        )

    def observe(self, now: float, image: np.ndarray, people_by_no: dict[int, Person]) -> None:
        """每張畫面呼叫，為仍在收集窗內的進場事件補收候選截圖。"""
        for slot in self._slots.values():
            if now - slot.started_at > self.capture_seconds or len(slot.samples) >= self.max_samples:
                continue
            if slot.samples and now - slot.samples[-1].timestamp < self.sample_gap_seconds:
                continue
            p = people_by_no.get(slot.person_no)
            if p is None:
                continue
            score = sharpness_score(image, p.xyxy) * (1.25 if p.face_id is not None else 1.0)
            slot.samples.append(_EntrySample(now, score, image.copy()))

    def pop_best_pair(self, row_id: int, min_gap_seconds: float = 1.0) -> list[np.ndarray]:
        """取出最多 2 張最清晰、且彼此時間盡量錯開的畫面（依時間先後排序）。"""
        slot = self._slots.pop(row_id, None)
        if slot is None or not slot.samples:
            return []
        samples = slot.samples
        if len(samples) == 1:
            return [samples[0].image]

        best1 = max(samples, key=lambda s: s.score)
        others = [s for s in samples if s is not best1]
        spaced = [s for s in others if abs(s.timestamp - best1.timestamp) >= min_gap_seconds]
        if spaced:
            best2 = max(spaced, key=lambda s: s.score)
        else:
            # 若整段進場不到 1 秒，挑與 best1 時間距離最遠的一張避免重複殘影
            best2 = max(others, key=lambda s: (abs(s.timestamp - best1.timestamp), s.score))

        pair = sorted([best1, best2], key=lambda s: s.timestamp)
        return [pair[0].image, pair[1].image]

    def prune(self, keep_row_ids: set[int]) -> None:
        self._slots = {k: v for k, v in self._slots.items() if k in keep_row_ids}


# ---------- 刷卡紀錄來源 ----------

class SwipeSource(ABC):
    @abstractmethod
    def swipes(self) -> list[float]:
        """所有刷卡時間（Unix timestamp）。"""

    def is_door_unlocked(self) -> bool:
        """門禁目前是否處於常開免刷卡狀態（True 時不判闖空門）。"""
        return False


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


class DoorApiSwipeSource(SwipeSource):
    """透過門禁唯讀 API（GET /api/door/recent-unlocks）查詢刷卡／開門紀錄與是否常開。"""

    def __init__(self, client: DoorClient, cache_seconds: float = 3.0, window_seconds: int = 120):
        self.client = client
        self.cache_seconds = cache_seconds
        self.window_seconds = window_seconds
        self._last_fetch = 0.0
        self._cache: list[float] = []
        self._door_unlocked = False
        self._warned = False

    def _refresh(self) -> None:
        now = time.monotonic()
        if now - self._last_fetch < self.cache_seconds:
            return
        self._last_fetch = now
        if not self.client.configured:
            if not self._warned:
                log.warning("門禁刷卡 API 尚未設定完整（請檢查 door_api.base_url 與 .env 的 DOOR_READONLY_TOKEN）")
                self._warned = True
            return
        try:
            self._door_unlocked, self._cache = self.client.recent_unlock_status(seconds=self.window_seconds)
            self._warned = False
        except Exception as exc:
            log.warning("讀取門禁刷卡 API 失敗：%s", exc)

    def swipes(self) -> list[float]:
        self._refresh()
        return self._cache

    def is_door_unlocked(self) -> bool:
        self._refresh()
        return self._door_unlocked


def create_swipe_source(
    cfg: dict,
    base_dir: Path,
    door_cfg: dict | None = None,
    door_username: str | None = None,
    door_password: str | None = None,
    door_readonly_token: str | None = None,
) -> SwipeSource:
    kind = (cfg or {}).get("type")
    if kind == "file":
        p = Path(cfg.get("path", "data/swipes.txt"))
        return FileSwipeSource(p if p.is_absolute() else base_dir / p)
    if kind == "door_api":
        base_url = (door_cfg or {}).get("base_url") or cfg.get("base_url") or ""
        client = DoorClient(base_url, door_username, door_password, readonly_token=door_readonly_token)
        return DoorApiSwipeSource(
            client,
            cache_seconds=float(cfg.get("cache_seconds", 3.0)),
            window_seconds=int(cfg.get("window_seconds", 120)),
        )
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
        """回傳已經可以下結論、而且「沒有刷卡」的進場事件；門處於常開免刷卡時不判闖空門。"""
        ready = [e for e in self._pending if now - e.timestamp >= self.window_after]
        if not ready:
            return []
        self._pending = [e for e in self._pending if e not in ready]
        swipes = self.source.swipes()
        if self.source.is_door_unlocked():
            return []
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
