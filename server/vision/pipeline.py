"""分析主流程：把所有模組串起來，在背景執行緒持續跑。

每一張畫面的處理步驟：
  1. 偵測：姿態 + 追蹤（每張），手機／搖桿（每 N 張）
  2. 編號：track_id → 每日流水號；跨日就歸零
  3. 多模態：時間到就丟一張到背景請求
  4. 特徵 → 行為規則 → 計時器 → 觸發／重複提醒／結束
  5. 進出計數、闖空門
  6. 畫出標註畫面給網頁即時串流
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pathlib import Path

from config import SERVER_DIR, Config

from . import behaviors
from .alerts import TelegramNotifier, behavior_message
from .behaviors import Action, BehaviorTimer, FeatureExtractor, TimerEvent
from .detect import Detector
from .events import EventStore
from .faces import FaceIdentifier
from .sources import FrameSource, create_source
from .track import DailyNumberer
from .types import Box, Frame, Person, format_duration
from .vlm import VlmDescriber
from .zones import EntranceCounter, IntrusionDetector, create_swipe_source

log = logging.getLogger(__name__)

DB_REFRESH_SECONDS = 10  # 進行中事件每隔多久把持續秒數寫回資料庫

# 標註顏色（BGR）
COLOR_NORMAL = (80, 200, 80)
COLOR_ALERT = (40, 40, 230)
COLOR_ZONE = (255, 180, 0)


class Pipeline:
    def __init__(self, cfg: Config, store: EventStore, detector: Detector | None = None,
                 source: FrameSource | None = None):
        self.cfg = cfg
        self.store = store
        self.detector = detector or Detector(cfg.get("models"))
        self._injected_source = source  # 測試可直接塞來源；否則依設定檔建立
        self.source: FrameSource | None = None

        self.numberer = DailyNumberer(cfg.get("analysis.track_lost_seconds", 3), cfg.get("timezone"))
        self.features = FeatureExtractor(cfg.get("rules"))
        self.timer = BehaviorTimer(cfg.get("analysis.grace_seconds", 3), cfg.get("alerts.repeat_minutes", 5) * 60)
        self.vlm = VlmDescriber(cfg.get("vlm"), Config.secret("VLM_API_KEY"))
        self.faces = FaceIdentifier()
        self.counter = EntranceCounter(cfg.get("zones.entrance"))
        # 重新啟動後接續今天的進出數，畫面上的場域人數才不會歸零
        today = self.store.zone_counts(self._midnight())
        self.counter.count_in, self.counter.count_out = today["in"], today["out"]
        self.intrusion = IntrusionDetector(
            create_swipe_source(cfg.get("zones.swipe_source"), cfg.data_dir().parent),
            cfg.get("zones.swipe_window_before_seconds", 60),
            cfg.get("zones.swipe_window_after_seconds", 15),
        )
        self.notifier = self._make_notifier()
        self._apply_light_config()

        # 執行狀態
        self._thread: threading.Thread | None = None
        self._running = False
        self._frame_count = 0
        self._objects: list[Box] = []
        self._fps = 0.0
        self._last_ts: float | None = None
        self._intrusion_images: dict[int, np.ndarray] = {}  # 進場事件 id → 當下畫面（等闖空門判定）
        self.last_error: str | None = None

        # 給網頁的最新狀態
        self._state_lock = threading.Lock()
        self._jpeg_cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._people: list[dict] = []
        self._frame_size: tuple[int, int] | None = None

    # ---------- 設定 ----------
    def _make_notifier(self) -> TelegramNotifier:
        return TelegramNotifier(
            bool(self.cfg.get("alerts.telegram.enabled")),
            Config.secret("TELEGRAM_BOT_TOKEN"),
            Config.secret("TELEGRAM_CHAT_ID"),
        )

    def _apply_light_config(self) -> None:
        """可以不重啟就套用的設定：門檻、規則參數、多模態、入口區。"""
        self.thresholds = behaviors.thresholds_from_config(self.cfg.get("behaviors", {}))
        self.rules = self.cfg.get("rules", {})
        self.features.update_rules(self.rules)
        self.timer.grace = float(self.cfg.get("analysis.grace_seconds", 3))
        self.timer.repeat = float(self.cfg.get("alerts.repeat_minutes", 5)) * 60
        self.numberer.lost_seconds = float(self.cfg.get("analysis.track_lost_seconds", 3))
        self.vlm.update_config(self.cfg.get("vlm"))
        self.counter.set_polygon(self.cfg.get("zones.entrance") or [])
        self.object_every_n = max(1, int(self.cfg.get("models.object_every_n", 2)))

    def apply_config(self, old: dict, new: dict) -> None:
        """網頁存檔後呼叫。影像來源或模型改了就重啟分析執行緒，其他直接套用。"""
        self._apply_light_config()
        if old.get("alerts") != new.get("alerts"):
            self.notifier = self._make_notifier()
        if old.get("source") != new.get("source") or old.get("models") != new.get("models") \
                or old.get("analysis", {}).get("fps") != new.get("analysis", {}).get("fps"):
            if old.get("models") != new.get("models"):
                self.detector = Detector(new.get("models"))
            self.restart()

    # ---------- 執行緒控制 ----------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None
        for ev in self.timer.end_all():
            self._handle_timer_event(ev, None, ev.episode.last_active)

    def restart(self) -> None:
        log.info("重新啟動分析")
        self.stop()
        self.detector.reset_tracking()
        self.start()

    def _loop(self) -> None:
        try:
            source_cfg = self.cfg.get("source")
            # 影片的相對路徑以 server/ 為基準，不管從哪個目錄啟動都一樣
            if source_cfg.get("type") == "video" and not Path(source_cfg["path"]).is_absolute():
                source_cfg["path"] = str(SERVER_DIR / source_cfg["path"])
            self.source = self._injected_source or create_source(source_cfg, self.cfg.get("analysis.fps", 5))
            self.source.start()
            self.last_error = None
        except Exception as exc:
            self.last_error = f"影像來源啟動失敗：{exc}"
            log.error(self.last_error)
            self._running = False
            return
        try:
            while self._running:
                frame = self.source.read(timeout=5)
                if frame is None:
                    if self.source.finished:
                        log.info("影像來源已結束")
                        break
                    continue
                try:
                    self.process(frame)
                except Exception as exc:  # 單張出錯不要讓整個系統停掉
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    log.exception("處理畫面失敗")
        finally:
            self.source.stop()
            self._running = False

    @property
    def running(self) -> bool:
        return self._running

    # ---------- 單張處理（測試會直接呼叫） ----------
    def process(self, frame: Frame) -> list[TimerEvent]:
        now = frame.timestamp
        h, w = frame.image.shape[:2]
        self._update_fps(now)

        # 1) 偵測
        people = self.detector.detect_people(frame)
        if self._frame_count % self.object_every_n == 0:
            self._objects = self.detector.detect_objects(frame)
        self._frame_count += 1

        # 2) 每日編號
        day_reset, gone = self.numberer.assign(people, now)
        if day_reset:
            log.info("跨日，編號歸零")
            for ev in self.timer.end_all():
                self._handle_timer_event(ev, None, now)
            self.vlm.reset()
            self.counter.reset()
            self.features.forget()
        self.faces.identify(frame.image, people)

        # 3) 特徵（含本地候選與最近一次多模態結果）
        feats = {}
        for p in people:
            r = self.vlm.get(p.number, now)
            feats[p.number] = self.features.compute(
                p, self._objects, now, r.activity if r else None, r.timestamp if r else None)

        # 4) 多模態（背景執行）：定時送；有人出現候選且還沒有夠新的確認時，立刻送
        refresh = self.cfg.get("vlm.confirm_refresh_seconds", 20)
        urgent = any(f.needs_vlm_confirm and (f.vlm_age is None or f.vlm_age > refresh) for f in feats.values())
        self.vlm.maybe_submit(frame.image, people, now, urgent=urgent)

        # 5) 行為判定與計時
        results: dict[int, dict[str, tuple[bool, float]]] = {}
        for p in people:
            results[p.number] = behaviors.evaluate_all(feats[p.number], self.rules)
        timer_events = self.timer.step(now, results, self.thresholds)

        ongoing = self.timer.ongoing(now)
        for p in people:
            p.behaviors = ongoing.get(p.number, {})
        annotated = self.render(frame.image, people)
        by_number = {p.number: p for p in people}
        for ev in timer_events:
            self._handle_timer_event(ev, annotated, now, by_number.get(ev.episode.number))
        self._refresh_ongoing(now)

        # 6) 進出計數與闖空門
        self._handle_zones(people, gone, (w, h), now, annotated)
        self.features.forget({g.number for g in gone})

        # 7) 發布給網頁
        self._publish(annotated, people, (w, h))
        return timer_events

    def _update_fps(self, now: float) -> None:
        if self._last_ts is not None and now > self._last_ts:
            inst = 1.0 / (now - self._last_ts)
            self._fps = inst if self._fps == 0 else self._fps * 0.8 + inst * 0.2  # 指數平滑
        self._last_ts = now

    # ---------- 事件處理 ----------
    def _describe(self, number: int, now: float) -> str | None:
        r = self.vlm.get(number, now)
        return r.detail if r and r.detail else None

    def _handle_timer_event(self, ev: TimerEvent, image: np.ndarray | None, now: float,
                            person: Person | None = None) -> None:
        ep = ev.episode
        name = behaviors.NAMES.get(ep.code, ep.code)
        label = person.label if person else f"#{ep.number}"
        description = self._describe(ep.number, now)

        if ev.action == Action.TRIGGER:
            snapshot = self.store.save_snapshot(image, now, f"{ep.code}_{ep.number}") if image is not None else None
            ep.event_id = self.store.open_behavior(
                start=ep.start, person_no=ep.number, person_name=person.name if person else None,
                behavior=ep.code, duration=ev.duration, confidence=ep.confidence,
                description=description, snapshot=snapshot,
            )
            ep.extra["db_refreshed"] = now
            if image is not None:
                self.notifier.send_photo(image, behavior_message(label, name, description, ev.duration))

        elif ev.action == Action.REPEAT:
            if ep.event_id is not None:
                self.store.update_behavior(ep.event_id, duration=ev.duration, confidence=ep.confidence,
                                           description=description, alert_sent=True)
            if image is not None:
                self.notifier.send_photo(image, behavior_message(label, name, description, ev.duration))

        elif ev.action == Action.END:
            # 行為結束只寫紀錄，不通知（規格 2.5）
            if ep.event_id is not None:
                self.store.update_behavior(ep.event_id, duration=ev.duration, confidence=ep.confidence,
                                           end=ep.last_active)
            log.info("%s %s 結束，共 %s", label, name, format_duration(ev.duration))

    def _refresh_ongoing(self, now: float) -> None:
        """進行中且已警報的事件，定期把持續秒數寫回資料庫，網頁事件列表才看得到最新長度。"""
        for ep in list(self.timer._episodes.values()):
            if ep.event_id is None:
                continue
            if now - ep.extra.get("db_refreshed", 0) >= DB_REFRESH_SECONDS:
                ep.extra["db_refreshed"] = now
                self.store.update_behavior(ep.event_id, duration=ep.duration(), confidence=ep.confidence)

    def _handle_zones(self, people, gone, size, now, annotated) -> None:
        names = {p.number: p.name for p in people}
        for ze in self.counter.update(people, gone, size, now):
            row_id = self.store.add_zone_event(ts=ze.timestamp, person_no=ze.number,
                                               person_name=names.get(ze.number), direction=ze.direction)
            log.info("%s #%s", "進場" if ze.direction == "in" else "離場", ze.number)
            if ze.direction == "in":
                ze.row_id = row_id  # type: ignore[attr-defined]
                self.intrusion.add_entry(ze)
                self._intrusion_images[row_id] = annotated

        checked = self.intrusion.check(now)
        # 已經判定完（不管有沒有闖空門）的畫面都可以丟掉
        pending_ids = {getattr(e, "row_id", None) for e in self.intrusion._pending}
        for ze in checked:
            row_id = getattr(ze, "row_id", None)
            image = self._intrusion_images.get(row_id)
            snapshot = self.store.save_snapshot(image, ze.timestamp, f"intrusion_{ze.number}") if image is not None else None
            if row_id is not None:
                self.store.mark_intrusion(row_id, snapshot)
            if self.cfg.get("zones.intrusion_alert") and image is not None:
                self.notifier.send_photo(image, f"#{ze.number} 進場，但沒有對應的刷卡紀錄")
        self._intrusion_images = {k: v for k, v in self._intrusion_images.items() if k in pending_ids}

    # ---------- 畫面標註與發布 ----------
    def render(self, image: np.ndarray, people: list[Person]) -> np.ndarray:
        """畫出入口區、每個人的框、編號、行為與累計秒數。

        OpenCV 的 putText 不支援中文，所以畫面上用行為代號（B1 12s），中文名稱交給網頁顯示。
        """
        out = image.copy()
        h, w = out.shape[:2]
        if self.counter.enabled:
            pts = np.array([[int(x * w), int(y * h)] for x, y in self.counter.polygon], np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], COLOR_ZONE)
            out = cv2.addWeighted(overlay, 0.2, out, 0.8, 0)
            cv2.polylines(out, [pts], True, COLOR_ZONE, 2)

        for p in people:
            x1, y1, x2, y2 = (int(v) for v in p.xyxy)
            alerting = any(sec >= self.thresholds.get(code, float("inf")) for code, sec in p.behaviors.items())
            color = COLOR_ALERT if alerting else COLOR_NORMAL
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            lines = [p.label] + [f"{c} {int(s)}s" for c, s in sorted(p.behaviors.items())]
            for i, text in enumerate(lines):
                y = y1 - 8 - (len(lines) - 1 - i) * 22
                if y < 16:  # 太靠上就改畫在框內
                    y = y1 + 20 + i * 22
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(out, (x1, y - th - 4), (x1 + tw + 6, y + 4), color, -1)
                cv2.putText(out, text, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        info = f"{self._fps:.1f} fps  people {len(people)}"
        if self.counter.enabled:
            info += f"  in {self.counter.count_in} out {self.counter.count_out}  room {self.counter.occupancy}"
        cv2.putText(out, info, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, info, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return out

    def _publish(self, annotated: np.ndarray, people: list[Person], size: tuple[int, int]) -> None:
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._state_lock:
            self._people = [
                {
                    "number": p.number,
                    "label": p.label,
                    "name": p.name,
                    "box": [round(v, 1) for v in p.xyxy],
                    "behaviors": {c: round(s, 1) for c, s in p.behaviors.items()},
                }
                for p in people
            ]
            self._frame_size = size
        if ok:
            with self._jpeg_cond:
                self._jpeg = jpg.tobytes()
                self._jpeg_seq += 1
                self._jpeg_cond.notify_all()

    # ---------- 給 API 用 ----------
    def wait_jpeg(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        """等下一張標註畫面（MJPEG 串流用）。"""
        with self._jpeg_cond:
            if self._jpeg_seq == last_seq:
                self._jpeg_cond.wait(timeout)
            return self._jpeg_seq, self._jpeg

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_cond:
            return self._jpeg

    def _midnight(self) -> datetime:
        tz = ZoneInfo(self.cfg.get("timezone", "Asia/Taipei"))
        return datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)

    def state(self) -> dict:
        midnight = self._midnight()
        with self._state_lock:
            people = list(self._people)
            size = self._frame_size
        source = self.source
        return {
            "running": self._running,
            "fps": round(self._fps, 2),
            "frame_size": size,
            "people": people,
            "behavior_names": behaviors.NAMES,
            "thresholds": self.thresholds,
            "counts_today": (counts := self.store.zone_counts(midnight)),
            "occupancy": counts["in"] - counts["out"],  # 場域人數，計錯時可能是負數
            "zone_enabled": self.counter.enabled,
            "vlm_enabled": self.vlm.enabled,
            "telegram_enabled": self.notifier.enabled,
            "source_type": self.cfg.get("source.type"),
            "source_connected": getattr(source, "connected", None),
            "error": self.last_error,
        }
