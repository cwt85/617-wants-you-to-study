"""入口區、進出計數、闖空門偵測與進場雙清晰截圖挑選（規格 2.4）。

流程：
- 進場：門開著（或剛關上）時，有人在門邊出現。
- 離場：有人在碰到入口區的位置消失（追蹤跟丟超過容忍時間），且當時門開著。
- 進場後 3~4 秒內持續緩衝該人員畫面，計算銳利度（Laplacian 方差）。
- 等 window_after 秒檢查刷卡紀錄（檔案模擬或門禁 HTTP API）：
  - 有刷卡 → 丟棄緩衝畫面。
  - 無刷卡 → 挑出時間間隔至少 min_gap_seconds、最不糊的 2 張圖發群組警報。
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter, deque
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
    person_name: str | None = None


class DoorSensor:
    """用畫面判斷門是否開著。

    入口區框的是開門時門板會出現的牆面。符合任一項就算開門：
    - 銳利邊緣：門框、窗與把手的邊緣很銳利；照在牆上的陽光邊緣柔和，不會超過門檻。
    - 突然過曝：門外強光照進來，整片牆變成全白。
    - 偏暗：牆面原本比畫面其他地方亮，被深色門板蓋住後反而較暗。
    人會遮住牆面，所以先扣掉人框，包含追蹤器還沒給編號的人。
    """

    SHARP_LEVEL = 20.0        # 梯度超過這個值算銳利邊緣（灰階）
    SHARP_OPEN = 0.02         # 銳利邊緣比例高於此值 = 開門
    SHARP_CLOSE = 0.012       # 已開門時，低於此值才算關門
    GLARE_LEVEL = 250         # 灰階高於此值算過曝
    GLARE_OPEN = 0.5          # 牆面過曝比例高於此值 = 門外強光照進來
    GLARE_FRAME = 0.4         # 牆面以外的過曝比例高於此值 = 剛開燈、曝光還沒穩定，不判斷
    GLARE_MAX_SECONDS = 15.0  # 只有過曝、一直沒看到門框超過此秒數，視為陽光直射牆面
    SOFT_LEVEL = 5.0
    DARK_RATIO = 0.95         # 牆面亮度低於畫面其他地方的此倍數，且有門板紋理 = 開門
    DARK_TEXTURE = 0.08
    MIN_VISIBLE = 0.3         # 沒被人遮住的比例低於此值時不判斷
    BOX_MEMORY_SECONDS = 1.5  # 漏偵測一兩張時，仍扣掉剛才的人框
    WIDTH = 324

    def __init__(self) -> None:
        self.is_open = False
        self._glare_since: float | None = None  # 從何時開始只有過曝、沒有其他開門跡象
        self._boxes: deque[tuple[float, tuple[float, float, float, float]]] = deque()
        self._mask_key: tuple | None = None
        self._mask: np.ndarray | None = None
        self._roi = (0, 0, 0, 0)

    def _prepare(self, polygon: list[tuple[float, float]], w: int, h: int) -> None:
        key = (tuple(polygon), w, h)
        if key == self._mask_key:
            return
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[int(x * w), int(y * h)] for x, y in polygon], np.int32)
        cv2.fillPoly(mask, [pts], 1)
        # 邊界與下半部有門框、鞋子等固定雜物，只看上方 40%
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        top, bottom = int(pts[:, 1].min()), int(pts[:, 1].max())
        mask[int(top + (bottom - top) * 0.4):] = 0
        self._mask_key, self._mask = key, mask
        ys, xs = np.nonzero(mask)
        self._roi = (0, 0, 0, 0) if len(xs) == 0 else (
            max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1), int(xs.max()) + 2, int(ys.max()) + 2)

    def update(self, image: np.ndarray, people: list[Person], polygon: list[tuple[float, float]], now: float,
               extra_boxes: list[tuple[float, float, float, float]] | None = None) -> bool:
        ih, iw = image.shape[:2]
        w = min(self.WIDTH, iw)
        h = max(1, round(ih * w / iw))
        self._prepare(polygon, w, h)
        for box in [*(p.xyxy for p in people), *(extra_boxes or [])]:
            self._boxes.append((now, box))
        while self._boxes and now - self._boxes[0][0] > self.BOX_MEMORY_SECONDS:
            self._boxes.popleft()
        x1, y1, x2, y2 = self._roi
        if x2 <= x1:
            return self.is_open
        mask = self._mask[y1:y2, x1:x2].copy()
        total = int(mask.sum())
        k = w / iw
        for _, (bx1, by1, bx2, by2) in self._boxes:
            mask[max(0, int(by1 * k) - 3 - y1):max(0, int(by2 * k) + 3 - y1),
                 max(0, int(bx1 * k) - 3 - x1):max(0, int(bx2 * k) + 3 - x1)] = 0
        if total == 0 or mask.sum() < total * self.MIN_VISIBLE:
            return self.is_open
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        full = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray, outside = full[y1:y2, x1:x2], full[self._mask == 0]
        if float((outside > self.GLARE_LEVEL).mean()) > self.GLARE_FRAME:
            return self.is_open
        wall = gray[mask > 0]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = np.hypot(gx, gy)[mask > 0] / 8
        sharp = float((edges > self.SHARP_LEVEL).mean()) > (self.SHARP_CLOSE if self.is_open else self.SHARP_OPEN)
        dark = (float(wall.mean()) < float(outside.mean()) * self.DARK_RATIO
                and float((edges > self.SOFT_LEVEL).mean()) > self.DARK_TEXTURE)
        glare = float((wall > self.GLARE_LEVEL).mean()) > self.GLARE_OPEN
        if sharp or dark or not glare:
            self._glare_since = None
        elif self._glare_since is None:
            self._glare_since = now
        self.is_open = sharp or dark or (glare and now - self._glare_since <= self.GLARE_MAX_SECONDS)
        return self.is_open


@dataclass
class _TrackState:
    box: tuple[float, float, float, float]  # 最後一次看到的框
    entering: bool                          # 開門時在門邊出現，等待確認進場
    hits: int = 1


class EntranceCounter:
    """進出計數：門開著時，在門邊出現算進場、在門邊消失算離場。

    關著門時在門邊走動、被遮住或追蹤中斷都不計數。
    """

    NEAR_RATIO = 0.12           # 人框與入口區的水平距離在畫面寬度的此比例內 = 門邊
    EXIT_NEAR_RATIO = 0.0       # 離場要求最後的人框碰到入口區；只是在門附近跟丟的人多半還在室內
    ENTER_AFTER_OPEN = 4.0      # 門開著或剛關上幾秒內出現，算進場
    EXIT_BEFORE_OPEN = 4.0      # 最後一次看到人之後幾秒內門開著，算離場
    EXIT_AFTER_OPEN = 1.0       # 門剛關上幾秒內消失，仍算離場
    MIN_HITS = 2                # 至少看到幾次才計數，濾掉單張誤偵測
    HISTORY_SECONDS = 120.0

    def __init__(self, polygon: list[list[float]] | None = None):
        self.set_polygon(polygon or [])
        self._states: dict[int, _TrackState] = {}
        self._door_open_at: deque[float] = deque()  # 門開著的畫面時間
        self.count_in = 0
        self.count_out = 0

    def set_polygon(self, polygon: list[list[float]]) -> None:
        """polygon 是 0~1 的比例座標；少於 3 點代表不啟用。"""
        self.polygon = [(float(x), float(y)) for x, y in polygon] if len(polygon) >= 3 else []

    @property
    def enabled(self) -> bool:
        return bool(self.polygon)

    def near_door(self, box: tuple[float, float, float, float], size: tuple[int, int],
                  ratio: float = NEAR_RATIO) -> bool:
        if not self.enabled:
            return False
        w, h = size
        xs = [x * w for x, _ in self.polygon]
        ys = [y * h for _, y in self.polygon]
        gap = max(min(xs) - box[2], box[0] - max(xs), 0)
        return gap <= ratio * w and box[3] >= min(ys) and box[1] <= max(ys)

    def _door_opened_between(self, start: float, end: float) -> bool:
        return any(start <= t <= end for t in self._door_open_at)

    def update(self, people: list[Person], gone: list[Disappeared], size: tuple[int, int], now: float,
               door_open: bool = False) -> list[ZoneEvent]:
        """size = (寬, 高)。每張畫面呼叫一次。"""
        if not self.enabled:
            return []
        if door_open:
            self._door_open_at.append(now)
        while self._door_open_at and now - self._door_open_at[0] > self.HISTORY_SECONDS:
            self._door_open_at.popleft()

        events: list[ZoneEvent] = []
        for p in people:
            st = self._states.get(p.number)
            if st is None:
                entering = self.near_door(p.xyxy, size) and self._door_opened_between(now - self.ENTER_AFTER_OPEN, now)
                self._states[p.number] = _TrackState(box=p.xyxy, entering=entering)
                continue
            st.box = p.xyxy
            st.hits += 1
            if st.entering and st.hits >= self.MIN_HITS:
                st.entering = False
                events.append(ZoneEvent("in", p.number, now))
                self.count_in += 1

        for g in gone:
            st = self._states.pop(g.number, None)
            if st is None or st.hits < self.MIN_HITS or not self.near_door(st.box, size, self.EXIT_NEAR_RATIO):
                continue
            if self._door_opened_between(g.last_seen - self.EXIT_AFTER_OPEN, g.last_seen + self.EXIT_BEFORE_OPEN):
                events.append(ZoneEvent("out", g.number, g.last_seen))
                self.count_out += 1
        return events

    def reset(self) -> None:
        """每日 0 點歸零今日進出數；場域人數由 EventStore 計算，不受影響。"""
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

    @property
    def connected(self) -> bool:
        """是否真的接上刷卡來源；沒接上時「沒有刷卡」不具意義。"""
        return True

    def is_door_unlocked(self) -> bool:
        """門禁目前是否處於常開免刷卡狀態（True 時不判闖空門）。"""
        return False

    def is_unavailable(self) -> bool:
        """刷卡來源目前是否故障不可用（True 時暫緩判闖空門，避免把所有正常刷卡人誤報成闖空門）。"""
        return False

    @property
    def coverage_seconds(self) -> float | None:
        """刷卡來源最多回溯幾秒內的紀錄（None 表示不限）。"""
        return None


class NoSwipeSource(SwipeSource):
    @property
    def connected(self) -> bool:
        return False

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
        self._state_lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self.consecutive_failures = 0
        self.last_ok_at: float | None = None
        self.last_error: str | None = None
        self.last_error_code: str | None = None

    @property
    def connected(self) -> bool:
        return self.client.configured

    @property
    def coverage_seconds(self) -> float | None:
        return float(self.window_seconds)

    def _refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        with self._state_lock:
            if not force and now - self._last_fetch < self.cache_seconds:
                return
        # 網路請求與狀態讀寫分鎖：序列化 DoorClient 同時不阻塞主迴圈讀快取狀態
        acquired = self._fetch_lock.acquire(blocking=force)
        if not acquired:
            return
        try:
            now = time.monotonic()
            with self._state_lock:
                if not force and now - self._last_fetch < self.cache_seconds:
                    return
                self._last_fetch = now
                if not self.client.configured:
                    self.last_error = "門禁刷卡 API 尚未設定完整"
                    self.last_error_code = "not_configured"
                    if not self._warned:
                        log.warning("門禁刷卡 API 尚未設定完整（請檢查 door_api.base_url 與 .env 的 DOOR_READONLY_TOKEN）")
                        self._warned = True
                    return
            try:
                unlocked, swipes = self.client.recent_unlock_status(seconds=self.window_seconds)
                with self._state_lock:
                    self._door_unlocked = unlocked
                    self._cache = swipes
                    self._warned = False
                    self.consecutive_failures = 0
                    self.last_ok_at = time.monotonic()
                    self.last_error = None
                    self.last_error_code = None
            except Exception as exc:
                with self._state_lock:
                    self.consecutive_failures += 1
                    self.last_error = str(exc)
                    self.last_error_code = type(exc).__name__
                    fails = self.consecutive_failures
                log.warning("讀取門禁刷卡 API 失敗（連續 %d 次）：%s", fails, exc)
        finally:
            self._fetch_lock.release()

    def probe(self) -> None:
        """供健康監控低頻主動探活。"""
        if self.client.configured:
            self._refresh(force=True)

    def is_unavailable(self) -> bool:
        with self._state_lock:
            # 只要最近一次刷新失敗就暫緩判定（事件會留著重試），避免拿舊快取誤判刷卡者為闖空門
            return self.client.configured and self.consecutive_failures >= 1

    def swipes(self) -> list[float]:
        self._refresh()
        with self._state_lock:
            return list(self._cache)

    def is_door_unlocked(self) -> bool:
        self._refresh()
        with self._state_lock:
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
        # 預設 300 秒（上限 600 秒）涵蓋 window_before + window_after + 故障重試視窗
        return DoorApiSwipeSource(
            client,
            cache_seconds=float(cfg.get("cache_seconds", 3.0)),
            window_seconds=min(600, max(120, int(cfg.get("window_seconds", 300)))),
        )
    return NoSwipeSource()


@dataclass
class IntrusionDetector:
    """進場或離場後等 window_after 秒，再檢查前後時間窗內有沒有刷卡。

    一次刷卡對應一次進出，以及 follow_seconds 秒內跟著一起走的人；刷卡之前就先走的人不算跟著。
    """

    source: SwipeSource
    window_before: float = 60.0
    window_after: float = 15.0
    max_retry_seconds: float = 180.0
    follow_seconds: float = 10.0
    _pending: list[ZoneEvent] = field(default_factory=list)
    _used_counts: Counter[float] = field(default_factory=Counter)
    _matches: list[tuple[float, float]] = field(default_factory=list)  # (刷卡時間, 進出時間)

    @property
    def pending_entries(self) -> tuple[ZoneEvent, ...]:
        """回傳目前等待刷卡判定的進出事件（唯讀）。"""
        return tuple(self._pending)

    def add_entry(self, event: ZoneEvent) -> None:
        self._pending.append(event)

    def check(self, now: float) -> list[ZoneEvent]:
        """回傳已經可以下結論、而且「沒有刷卡」的進出事件；門處於常開免刷卡時不判定。"""
        ready = [e for e in self._pending if now - e.timestamp >= self.window_after]
        if not ready:
            return []
        swipes = self.source.swipes()
        if getattr(self.source, "is_unavailable", lambda: False)():
            # 刷卡來源暫時不可用時保留待判定事件重試，只丟棄超過最長保留期的過舊紀錄
            kept: list[ZoneEvent] = []
            dropped = 0
            for e in self._pending:
                if now - e.timestamp > self.window_after + self.max_retry_seconds:
                    dropped += 1
                else:
                    kept.append(e)
            self._pending = kept
            if dropped:
                log.warning("刷卡來源持續異常，%d 筆進出紀錄已逾重試上限無法判定", dropped)
            return []
        self._pending = [e for e in self._pending if e not in ready]
        if getattr(self.source, "is_door_unlocked", lambda: False)():
            return []

        # 若來源有查詢窗口上限（如門禁唯讀 API 查近 N 秒），且某筆重試事件的刷卡前窗已早於該窗口，
        # 則無法安全確認是否刷過卡，直接略過寫 log，避免門禁恢復後把舊進場誤報成闖空門
        coverage = getattr(self.source, "coverage_seconds", None)
        if coverage is not None:
            verifiable: list[ZoneEvent] = []
            skipped = 0
            for e in ready:
                if (now - (e.timestamp - self.window_before)) > coverage:
                    skipped += 1
                else:
                    verifiable.append(e)
            if skipped:
                log.warning("門禁恢復後有 %d 筆待重試進出已超出 API 回溯窗口（%.0fs），略過判定以免誤報", skipped, coverage)
            ready = verifiable
            if not ready:
                return []

        # 清理過舊的已消耗紀錄（含 max_retry_seconds），避免重試期間提前忘記已用刷卡
        expire_before = now - self.window_before - self.window_after - self.max_retry_seconds - 60.0
        for ts in [t for t in self._used_counts if t < expire_before]:
            del self._used_counts[ts]
        self._matches = [m for m in self._matches if m[0] >= expire_before]

        # 用可用計數支援「多人同秒刷卡」（不再被 set 吞掉第二張卡）
        avail: Counter[float] = Counter(swipes)
        for ts, used in self._used_counts.items():
            if ts in avail:
                avail[ts] = max(0, avail[ts] - used)

        ready.sort(key=lambda e: e.timestamp)
        matched: set[int] = set()

        # 第一輪：優先配對「進出前刷卡」（最接近進出時間），避免未刷卡先走者搶走後方合法刷卡者的紀錄
        for idx, e in enumerate(ready):
            pre = [s for s, cnt in avail.items() if cnt > 0 and e.timestamp - self.window_before <= s <= e.timestamp]
            if pre:
                best = max(pre)
                avail[best] -= 1
                self._used_counts[best] += 1
                self._matches.append((best, e.timestamp))
                matched.add(idx)

        # 第二輪：跟著刷卡的人一起走
        for idx, e in enumerate(ready):
            if any(s <= e.timestamp and abs(e.timestamp - t) <= self.follow_seconds for s, t in self._matches):
                matched.add(idx)

        # 第三輪：尚未配對者再檢查「進出後補刷」窗口（最接近進出時間）
        intrusions: list[ZoneEvent] = []
        for idx, e in enumerate(ready):
            if idx in matched:
                continue
            post = [s for s, cnt in avail.items() if cnt > 0 and e.timestamp < s <= e.timestamp + self.window_after]
            if post:
                best = min(post)
                avail[best] -= 1
                self._used_counts[best] += 1
                self._matches.append((best, e.timestamp))
            else:
                e.intrusion = True
                intrusions.append(e)
        return intrusions
