"""分析主流程：把所有模組串起來，在背景執行緒持續跑。

每一張畫面的處理步驟：
  0. 暗光：平均亮度低於 min_brightness 時把畫面提亮，只偵測人與計算進出，停用摸魚計時、人臉、手勢與 VLM；
     低於 MIN_COUNT_BRIGHTNESS 時提亮後只剩雜訊，暫停偵測
  1. 偵測：姿態 + 追蹤（每張），物件偵測僅在有設定模型時跑
  2. 編號：track_id → 每日流水號；跨日就歸零
  2.5 人臉歸人：認出來的人，畫面、事件與群組警報改用名字或代號
  3. 姿勢變化保護：已由 VLM 標記為非白名單的人，一旦大幅移動或站起立刻中斷計時
  4. 多模態：有人的時候定時送出（白名單排除法：讀書／用電腦、走動、看不清放過）
  5. 行為判定與計時 → 觸發時優先用 VLM 確認當下的證據圖發群組警報
  6. 進出計數與闖空門 → 進場持續收集 4 秒影格，無刷卡時挑 2 張時間錯開且最不糊的圖群發
  7. 畫出標註畫面給網頁即時串流
"""

from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from config import SERVER_DIR, Config

from . import behaviors
from .alerts import TelegramNotifier, behavior_message
from .alerts.telegram_bot import TelegramBot
from .alerts.telegram_store import TelegramStore
from .behaviors import Action, BehaviorTimer, FeatureExtractor, TimerEvent
from .detect import Detector
from .events import EventStore
from .faces import FaceIdentifier
from .faces.store import FaceStore
from .gesture import VOTE_CHECKS, GestureRecognizer, GestureTrigger, draw_hand_skeletons, draw_pose_skeleton
from .health import HealthMonitor
from .schedule import is_monitoring_time
from .sources import FrameSource, create_source
from .track import DailyNumberer
from .types import Box, Frame, Person, format_duration
from .vlm import ACTIVITY_LABELS, EMPTY, WHITELIST_ACTIVITIES, VlmDescriber
from .zones import DoorSensor, EntranceCounter, EntryFrameBuffer, IntrusionDetector, create_swipe_source
from .zones.direction import DirectionReporter
from .zones.passages import Passage, PassageEvent, PassageRecorder

log = logging.getLogger(__name__)

MIN_COUNT_BRIGHTNESS = 14.0   # 低於此亮度，提亮後雜訊太多，無法判斷門與人
BOOST_BRIGHTNESS = 100.0      # 暗光時把畫面提亮到這個平均亮度
LIGHTS_OFF_SECONDS = 3.0      # 畫面變得太暗前幾秒內門邊有人，留一筆待確認的開門紀錄

CONFIRM_WAIT_SECONDS = 0.3  # 確認中指時，最多等多久拿下一張畫面
DB_REFRESH_SECONDS = 10  # 進行中事件每隔多久把持續秒數寫回資料庫

# 標註顏色（BGR）
COLOR_NORMAL = (80, 200, 80)
COLOR_ALERT = (40, 40, 230)
COLOR_EMPTY = (150, 150, 150)
COLOR_ZONE = (255, 180, 0)

VLM_EVIDENCE_CODES = frozenset({"B0", "B1", "B3", "B5", "B6"})


def _overlay_label(p: Person) -> str:
    """OpenCV 畫不出中文：名字不是英數字時，畫面上改顯示 #編號 和代號。"""
    mark = "?" if p.uncertain else ""
    if p.name and p.name.isascii():
        return f"#{p.number} {p.name}{mark}"
    if p.face_id is not None:
        return f"#{p.number} P{p.face_id:03d}{mark}"
    return p.label


def _frame_brightness(image: np.ndarray) -> float:
    """快速計算畫面平均亮度（0~255），跳點取樣降低 CPU 開銷。"""
    sample = image[::4, ::4]
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    return float(gray.mean())


class Pipeline:
    def __init__(self, cfg: Config, store: EventStore, detector: Detector | None = None,
                 source: FrameSource | None = None):
        self.cfg = cfg
        self.store = store
        self.detector = detector or Detector(cfg.get("models"))
        self._injected_source = source  # 測試可直接塞來源；否則依設定檔建立
        self.source: FrameSource | None = None

        self.numberer = DailyNumberer(cfg.get("analysis.track_lost_seconds", 10), cfg.get("timezone"))
        self.features = FeatureExtractor(cfg.get("rules"))
        self.timer = BehaviorTimer(
            cfg.get("analysis.grace_seconds", 5),
            cfg.get("alerts.repeat_minutes", 5) * 60,
            float(cfg.get("alerts.cooldown_seconds", 60) or 0),
            float(cfg.get("alerts.stage2_seconds", 60) or 0),
        )
        self.vlm = VlmDescriber(cfg.get("vlm"), Config.secret("VLM_API_KEY"))
        self.face_store = FaceStore(store, cfg.get("faces.max_samples", 30))
        self.faces = FaceIdentifier(cfg.get("faces"), self.face_store, on_identified=self._on_face_identified,
                                    focus=lambda people, now: self.gesture.focus(people, now))
        self.gesture = GestureRecognizer(cfg.get("gesture"))
        self.counter = EntranceCounter(cfg.get("zones.entrance"))
        self.door_sensor = DoorSensor()
        self.passages = PassageRecorder()
        self.directions = DirectionReporter()
        # 重新啟動後接續今天的進出數；場域人數由資料庫計算，跨日也延續
        today = self.store.zone_counts(self._midnight())
        self.counter.count_in, self.counter.count_out = today["in"], today["out"]
        self.store.init_occupancy(self._midnight())
        self._occupancy = self.store.occupancy()
        self.intrusion = self._make_intrusion_detector()
        self._entry_frames = EntryFrameBuffer(
            capture_seconds=float(cfg.get("zones.intrusion_capture_seconds", 4.0)),
        )
        self.telegram = TelegramStore(store, Config.secret("TELEGRAM_CHAT_ID"))
        self.notifier = self._make_notifier()
        self.telegram_bot = TelegramBot(Config.secret("TELEGRAM_BOT_TOKEN"), self.telegram, self.face_store.names,
                                        enabled=lambda: bool(self.cfg.get("alerts.telegram.enabled")))
        self._apply_light_config()

        # 執行狀態
        self._thread: threading.Thread | None = None
        self._running = False
        self._stopped_intentionally = False
        self._started_mono = time.monotonic()
        self._last_frame_mono: float | None = None
        self._consecutive_errors = 0
        self._frame_count = 0
        self._objects: list[Box] = []
        self._fps = 0.0
        self._last_ts: float | None = None
        self._vlm_anchors: dict[int, tuple[float, tuple[float, float], float, float]] = {}
        self._vlm_recheck_pending: set[int] = set()
        self._vlm_newcomer_sent: set[int] = set()
        self._prev_motion_gray: np.ndarray | None = None
        self._last_person_ts: float | None = None
        self._last_detect_ts: float = float("-inf")
        self._last_idle_publish_ts: float = float("-inf")
        self._idle_active = False
        self._monitoring_active = True
        self._schedule_reason: str | None = None  # break / off_hours / dark / too_dark
        self._near_door_ts = float("-inf")  # 最近一次門邊有人的時間
        self._last_cleanup_day: str | None = None
        self._cleanup_lock = threading.Lock()
        self.last_error: str | None = None
        self.health = HealthMonitor(self, cfg.get("health"), on_maintenance=self._run_retention_cleanup)

        # 給網頁的最新狀態
        self._state_lock = threading.Lock()
        self._jpeg_cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._people: list[dict] = []
        self._frame_size: tuple[int, int] | None = None
        self._last_gesture_state: dict = {}

    # ---------- 設定 ----------
    def _make_notifier(self) -> TelegramNotifier:
        return TelegramNotifier(
            bool(self.cfg.get("alerts.telegram.enabled")),
            Config.secret("TELEGRAM_BOT_TOKEN"),
            self.telegram,
            admin_chat_id=Config.secret("TELEGRAM_ADMIN_CHAT_ID"),
        )

    def _make_intrusion_detector(self) -> IntrusionDetector:
        swipe_source = create_swipe_source(
            self.cfg.get("zones.swipe_source"),
            self.cfg.data_dir().parent,
            door_cfg=self.cfg.get("door_api"),
            door_username=Config.secret("DOOR_MONITOR_USERNAME"),
            door_secret=Config.secret("DOOR_MONITOR_SECRET"),
        )
        return IntrusionDetector(
            swipe_source,
            float(self.cfg.get("zones.swipe_window_before_seconds", 60)),
            float(self.cfg.get("zones.swipe_window_after_seconds", 10)),
        )

    def _apply_light_config(self) -> None:
        """可以不重啟就套用的設定：門檻、規則參數、多模態、入口區。"""
        self.thresholds = behaviors.thresholds_from_config(self.cfg.get("behaviors", {}))
        self.rules = dict(self.cfg.get("rules", {}) or {})
        # 統一以 vlm.result_ttl_seconds 作為 VLM 有效秒數單一來源
        vlm_ttl = self.cfg.get("vlm.result_ttl_seconds")
        if vlm_ttl is not None:
            self.rules["vlm_confirm_ttl_seconds"] = float(vlm_ttl)
        self.features.update_rules(self.rules)
        self.timer.grace = float(self.cfg.get("analysis.grace_seconds", 5))
        self.timer.repeat = float(self.cfg.get("alerts.repeat_minutes", 5)) * 60
        self.timer.cooldown = float(self.cfg.get("alerts.cooldown_seconds", 60) or 0)
        self.timer.stage2 = float(self.cfg.get("alerts.stage2_seconds", 60) or 0)
        self.numberer.lost_seconds = float(self.cfg.get("analysis.track_lost_seconds", 10))
        self.min_brightness = float(self.cfg.get("analysis.min_brightness", 0) or 0)
        self.idle_fps = float(self.cfg.get("analysis.idle_fps", 1.0) or 0)
        self.idle_after_seconds = float(self.cfg.get("analysis.idle_after_seconds", 5.0) or 0)
        self.motion_threshold = float(self.cfg.get("analysis.motion_threshold", 0.008) or 0.008)
        self.vlm.update_config(self.cfg.get("vlm"))
        self.counter.set_polygon(self.cfg.get("zones.entrance") or [])
        # 離場要等追蹤跟丟才會寫入，開門紀錄等得比它久一點
        self.passages.settle_seconds = self.numberer.lost_seconds + EntranceCounter.EXIT_AFTER_OPEN + 3.0
        self.faces.update_config(self.cfg.get("faces"))
        self.gesture.update_config(self.cfg.get("gesture"))
        self.object_every_n = max(1, int(self.cfg.get("models.object_every_n", 2)))
        self._entry_frames.capture_seconds = float(self.cfg.get("zones.intrusion_capture_seconds", 4.0))
        self.intrusion.window_before = float(self.cfg.get("zones.swipe_window_before_seconds", 60))
        self.intrusion.window_after = float(self.cfg.get("zones.swipe_window_after_seconds", 10))
        if hasattr(self, "health"):
            self.health.update_config(self.cfg.get("health"))

    def apply_config(self, old: dict, new: dict) -> None:
        """網頁存檔後呼叫。影像來源或模型改了就重啟分析執行緒，其他直接套用。"""
        self._apply_light_config()
        if old.get("retention") != new.get("retention"):
            with self._cleanup_lock:
                self._last_cleanup_day = None
        if old.get("alerts") != new.get("alerts"):
            self.notifier = self._make_notifier()
        if (old.get("zones", {}).get("swipe_source") != new.get("zones", {}).get("swipe_source")
                or old.get("door_api") != new.get("door_api")):
            self.intrusion.source = self._make_intrusion_detector().source
        if old.get("source") != new.get("source") or old.get("models") != new.get("models") \
                or old.get("analysis", {}).get("fps") != new.get("analysis", {}).get("fps"):
            if old.get("models") != new.get("models"):
                self.detector = Detector(new.get("models"))
            self.restart()

    # ---------- 執行緒控制 ----------
    def start(self) -> None:
        if self._running:
            return
        self._stopped_intentionally = False
        self._started_mono = time.monotonic()
        self._last_frame_mono = None
        self._consecutive_errors = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()
        self.health.start()
        threading.Thread(target=self._run_retention_cleanup, name="cleanup", daemon=True).start()

    def _run_retention_cleanup(self) -> None:
        """每天最多自動執行一次過期截圖與事件清理（加鎖避免啟動與定期維護同時重入）。"""
        with self._cleanup_lock:
            today = datetime.now(ZoneInfo(self.cfg.get("timezone", "Asia/Taipei"))).strftime("%Y-%m-%d")
            if self._last_cleanup_day == today:
                return
            ret = self.cfg.get("retention") or {}
            snap_days = ret.get("snapshot_days")
            ev_days = ret.get("event_days")
            photo_days = self.cfg.get("zones.passage_photo_days", 7)
            if not snap_days and not ev_days and not photo_days:
                self._last_cleanup_day = today
                return
            try:
                self.store.cleanup(snapshot_days=snap_days, event_days=ev_days, passage_photo_days=photo_days)
                self._last_cleanup_day = today
            except Exception:
                log.exception("自動清理過期資料失敗")

    def _on_day_reset(self, now: float) -> None:
        """跨日 0 點歸零（場域人數除外）：暗光模式與正常模式共用，避免關燈跨日時漏做歸零。"""
        log.info("跨日，編號歸零")
        for ev in self.timer.end_all():
            self._handle_timer_event(ev, None, now)
        self.vlm.reset()
        self.counter.reset()
        self.features.forget()
        self.faces.reset()
        self.gesture.reset()
        self.timer.reset_history()
        self._vlm_anchors.clear()
        self._vlm_recheck_pending.clear()
        self._vlm_newcomer_sent.clear()

    def stop(self) -> None:
        self._stopped_intentionally = True
        self.health.stop()
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None
        for ev in self.timer.end_all():
            self._handle_timer_event(ev, None, ev.episode.last_active)
        for p in self.passages.flush():
            self._save_passage(p)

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
                    self._last_frame_mono = time.monotonic()
                    self.process(frame)
                    self._consecutive_errors = 0
                except Exception as exc:  # 單張出錯不要讓整個系統停掉
                    self._consecutive_errors += 1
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

        # 0) 暗光：還看得見就提亮後照常計算進出；太暗則暫停偵測，仍處理跨日歸零、事件收尾與追蹤離場
        brightness = _frame_brightness(frame.image) if self.min_brightness > 0 else 255.0
        dark = brightness < self.min_brightness
        if dark and brightness < MIN_COUNT_BRIGHTNESS:
            if self._schedule_reason != "too_dark":
                self._schedule_reason = "too_dark"
                if self.counter.enabled and now - self._near_door_ts <= LIGHTS_OFF_SECONDS:
                    log.info("畫面變暗時門邊有人，列為待確認")
                    self.passages.flag(now)
            day_reset, gone = self.numberer.assign([], now)
            if day_reset:
                self._on_day_reset(now)
            timer_events = self.timer.step(now, {}, self.thresholds)
            for ev in timer_events:
                self._handle_timer_event(ev, None, now)
            self._handle_zones([], gone, (w, h), now, frame.image, {})
            if gone:
                gone_nums = {g.number for g in gone}
                self.features.forget(gone_nums)
                self.faces.forget(gone_nums)
                self.gesture.forget(gone_nums)
                for n in gone_nums:
                    self._vlm_anchors.pop(n, None)
                    self._vlm_recheck_pending.discard(n)
                    self._vlm_newcomer_sent.discard(n)
            self.gesture.reset()
            self._idle_active = False
            self._prev_motion_gray = None
            min_pub_gap = 1.0 / max(self.idle_fps, 0.5) if self.idle_fps > 0 else 0.0
            if now - self._last_idle_publish_ts >= min_pub_gap:
                self._last_idle_publish_ts = now
                annotated = self.render(frame.image, [], dark=True)
                self._publish(annotated, [], (w, h), now)
            return timer_events

        if dark:
            boosted = cv2.convertScaleAbs(frame.image, alpha=BOOST_BRIGHTNESS / brightness)
            frame = Frame(image=boosted, timestamp=now)

        # 0.5) 無人靜止降頻省 CPU：空畫面且無待結算追蹤／事件時，沒動靜就降到 idle_fps，入口區有動靜當幀立刻喚醒
        moved = self._has_motion(frame.image)
        if self._last_person_ts is None:
            self._last_person_ts = now
        can_idle = (
            self.idle_fps > 0
            and not moved
            and (now - self._last_person_ts >= self.idle_after_seconds)
            and not self.numberer.active_numbers
            and not self.timer.has_active_episodes
        )
        if can_idle and (now - self._last_detect_ts < 1.0 / self.idle_fps):
            self.gesture.reset()
            self._idle_active = True
            self._handle_zones([], [], (w, h), now, frame.image, {})
            if now - self._last_idle_publish_ts >= 1.0 / max(self.idle_fps, 0.5):
                self._last_idle_publish_ts = now
                annotated = self.render(frame.image, [], idle=True)
                self._publish(annotated, [], (w, h), now)
            return []

        self._idle_active = False
        self._last_detect_ts = now

        # 1) 偵測
        people = self.detector.detect_people(frame)
        detected_boxes = getattr(self.detector, "detected_boxes", ())
        if people:
            self._last_person_ts = now
        if self._frame_count % self.object_every_n == 0:
            self._objects = self.detector.detect_objects(frame)
        self._frame_count += 1

        # 2) 每日編號
        day_reset, gone = self.numberer.assign(people, now)
        if day_reset:
            self._on_day_reset(now)

        # 2.5) 人臉歸人：認出來的人，畫面和事件改用名字或代號（24 小時運行，讓非監控時段的進出與闖空門也能認人）
        if not dark:
            self.faces.identify(frame.image, people, now)

        # 2.6) 手部骨架與中指開門手勢（24 小時運行；僅對已辨識且已輸入姓名者觸發）
        if dark:
            self.gesture.reset()
        else:
            triggers = self.gesture.update(frame.image, people, now) or self._confirm_gesture(people, now)
            for trigger in triggers:
                self._open_by_gesture(trigger)

        # 2.8) 排程與休息時段：非監控時段／休息時段停用摸魚計時與 VLM，進出與闖空門維持 24 小時
        monitoring_now, schedule_reason = is_monitoring_time(
            now, self.cfg.get("schedule"), self.cfg.get("timezone", "Asia/Taipei")
        )
        if dark:
            monitoring_now, schedule_reason = False, "dark"
        by_number = {p.number: p for p in people}
        if not monitoring_now:
            ended: list[TimerEvent] = []
            if self._monitoring_active:
                log.info("進入%s，暫停摸魚警報與多模態分析",
                         {"break": "休息時段", "dark": "暗光"}.get(schedule_reason, "非監控時段"))
                for ev in self.timer.end_all():
                    self._handle_timer_event(ev, None, now)
                    ended.append(ev)
                self.timer.reset_history()
                self.vlm.reset()
                self._vlm_anchors.clear()
                self._vlm_recheck_pending.clear()
                self._vlm_newcomer_sent.clear()
            self._monitoring_active = False
            self._schedule_reason = schedule_reason
            for p in people:
                p.behaviors = {}
            annotated = self.render(frame.image, people, now=now, schedule_reason=schedule_reason)
            self._handle_zones(people, gone, (w, h), now, frame.image, by_number, detected_boxes)
            gone_nums = {g.number for g in gone}
            self.features.forget(gone_nums)
            self.faces.forget(gone_nums)
            self.gesture.forget(gone_nums)
            for n in gone_nums:
                self._vlm_anchors.pop(n, None)
                self._vlm_recheck_pending.discard(n)
                self._vlm_newcomer_sent.discard(n)
            self._publish(annotated, people, (w, h), now)
            return ended

        self._monitoring_active = True
        self._schedule_reason = None

        # 3) 特徵 + 姿勢變化保護（人一旦站起或大移動，立刻撤銷舊的 VLM 摸魚標籤）
        feats = {}
        unconfirmed: set[int] = set()  # 第一次判定摸魚，等下一次確認
        empty: set[int] = set()        # 框裡沒有人
        for p in people:
            r = self.vlm.get(p.number, now)
            if r is not None and r.activity not in WHITELIST_ACTIVITIES:
                if self._posture_broke(p, r.timestamp):
                    inv = getattr(self.vlm, "invalidate", None)
                    if inv:
                        try:
                            inv(p.number, now)
                        except TypeError:
                            inv(p.number)
                    self._vlm_anchors.pop(p.number, None)
                    self._vlm_recheck_pending.add(p.number)
                    r = None
            else:
                self._vlm_anchors.pop(p.number, None)

            if r is not None and not r.confirmed:
                unconfirmed.add(p.number)
            if r is not None and r.activity == EMPTY:
                empty.add(p.number)
            activity = (r.activity if r.confirmed else "other") if r else None
            feats[p.number] = self.features.compute(p, self._objects, now, activity, r.timestamp if r else None)

        # 4) 多模態雙速輪詢（背景執行）：平時每 interval_seconds；姿勢剛變動、新人首輪、摸魚中或當幀可疑姿態提早送出
        interval = float(self.cfg.get("vlm.interval_seconds", 12))
        raw_refresh = float(self.cfg.get("vlm.confirm_refresh_seconds", 6))
        refresh = min(raw_refresh, max(1.0, interval - 1.0))

        def _is_urgent_feat(num: int, f) -> bool:
            if f.vlm_age is None:
                # 每個新編號只走一次急件快速通道，避免模型持續漏回半身人時永遠每 4 秒狂打 API
                return num not in self._vlm_newcomer_sent
            if num in unconfirmed:
                return True  # 由 confirm_min_gap_seconds 節流
            if f.vlm_age <= refresh:
                return False
            if f.vlm_activity is not None and f.vlm_activity not in WHITELIST_ACTIVITIES:
                return True
            suspicious_now = (
                f.phone_candidate
                or f.lying_candidate
                or (f.head_drop is not None and f.head_drop >= 0.0)
            )
            return suspicious_now

        urgent = bool(self._vlm_recheck_pending) or any(_is_urgent_feat(n, f) for n, f in feats.items())
        if self.vlm.maybe_submit(frame.image, people, now, urgent=urgent):
            self._vlm_recheck_pending.clear()
            for p in people:
                if p.number is not None:
                    self._vlm_newcomer_sent.add(p.number)

        # 5) 行為判定與計時（同一人優先以人臉 id 共用冷卻與第二階段累計）
        results: dict[int, dict[str, tuple[bool, float]]] = {}
        identities: dict[int, str] = {}
        # 只對認出臉的人計時與警報（有沒有命名都算）；人臉功能停用時不限制
        require_face = bool(self.cfg.get("alerts.require_face", True)) and bool(self.cfg.get("faces.enabled"))
        for p in people:
            if p.number in empty or (require_face and p.face_id is None):
                results[p.number] = {}
            else:
                results[p.number] = behaviors.evaluate_all(feats[p.number], self.rules)
            identities[p.number] = f"face:{p.face_id}" if p.face_id is not None else f"no:{p.number}"
        timer_events = self.timer.step(now, results, self.thresholds, identities=identities)

        ongoing = self.timer.ongoing(now)
        for p in people:
            p.behaviors = ongoing.get(p.number, {})
        annotated = self.render(frame.image, people, now=now)
        for ev in timer_events:
            self._handle_timer_event(ev, annotated, now, by_number.get(ev.episode.number))
        self._refresh_ongoing(now)

        # 6) 進出計數與闖空門（用原始清晰畫面收集雙截圖）
        self._handle_zones(people, gone, (w, h), now, frame.image, by_number, detected_boxes)
        gone_nums = {g.number for g in gone}
        self.features.forget(gone_nums)
        self.faces.forget(gone_nums)
        self.gesture.forget(gone_nums)
        for n in gone_nums:
            self._vlm_anchors.pop(n, None)
            self._vlm_recheck_pending.discard(n)
            self._vlm_newcomer_sent.discard(n)

        # 7) 發布給網頁
        self._publish(annotated, people, (w, h), now)
        return timer_events

    def _has_motion(self, image: np.ndarray) -> bool:
        """極輕量動靜偵測（160x120 灰階差分，< 0.5ms）；入口區採更高靈敏度避免漏偵測剛進門的人。"""
        small = cv2.resize(image, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        prev = self._prev_motion_gray
        self._prev_motion_gray = gray
        if prev is None or prev.shape != gray.shape:
            return True
        diff = cv2.absdiff(gray, prev)
        changed = diff >= 18
        if float(changed.mean()) >= self.motion_threshold:
            return True
        if self.counter.enabled:
            xs = [pt[0] for pt in self.counter.polygon]
            ys = [pt[1] for pt in self.counter.polygon]
            x1 = max(0, int(min(xs) * 160))
            x2 = min(160, max(x1 + 1, int(math.ceil(max(xs) * 160))))
            y1 = max(0, int(min(ys) * 120))
            y2 = min(120, max(y1 + 1, int(math.ceil(max(ys) * 120))))
            roi = changed[y1:y2, x1:x2]
            if roi.size > 0 and float(roi.mean()) >= self.motion_threshold * 0.5:
                return True
        return False

    def _posture_broke(self, p: Person, vlm_ts: float) -> bool:
        """檢查這個人從 VLM 判斷當下到現在，有沒有站起來或大幅移位。"""
        x1, y1, x2, y2 = p.xyxy
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        cx, cy = p.center
        anchor = self._vlm_anchors.get(p.number)
        if anchor is None or anchor[0] != vlm_ts:
            self._vlm_anchors[p.number] = (vlm_ts, (cx, cy), bw, bh)
            return False
        _, (ax, ay), aw, ah = anchor
        diag = max(math.hypot(aw, ah), 1.0)
        shift = math.hypot(cx - ax, cy - ay) / diag
        height_change = abs(bh / max(ah, 1.0) - 1.0)
        shift_limit = float(self.rules.get("posture_shift_ratio", 0.35))
        height_limit = float(self.rules.get("posture_height_change_ratio", 0.30))
        return shift > shift_limit or height_change > height_limit

    def _update_fps(self, now: float) -> None:
        if self._last_ts is not None and now > self._last_ts:
            inst = 1.0 / (now - self._last_ts)
            self._fps = inst if self._fps == 0 else self._fps * 0.8 + inst * 0.2  # 指數平滑
        self._last_ts = now

    # ---------- 事件處理 ----------
    def _describe(self, number: int, now: float) -> str | None:
        r = self.vlm.get(number, now)
        return r.detail if r and r.detail else None

    def _evidence_image(self, code: str, number: int, fallback: np.ndarray | None, now: float) -> np.ndarray | None:
        """VLM 驅動的事件優先用 VLM 確認當下的畫面當證據圖，避免延遲拍到已經起身離開的人。"""
        if code in VLM_EVIDENCE_CODES:
            r = self.vlm.get(number, now)
            if r is not None and getattr(r, "image", None) is not None:
                return r.image
        return fallback

    def _handle_timer_event(self, ev: TimerEvent, image: np.ndarray | None, now: float,
                            person: Person | None = None) -> None:
        ep = ev.episode
        vlm_res = self.vlm.get(ep.number, now)
        name = (
            ACTIVITY_LABELS.get(vlm_res.activity, "摸魚")
            if ep.code == "B0" and vlm_res is not None
            else behaviors.NAMES.get(ep.code, ep.code)
        )
        # 確定是誰就用名字或代號並標人；不確定時只用編號、不標人
        label = person.label if person else f"#{ep.number}"
        mention = self.telegram.mention(person.sure_face_id, label) if person else None
        tag = (label, mention) if mention else None
        description = vlm_res.detail if vlm_res and vlm_res.detail else None
        evidence = self._evidence_image(ep.code, ep.number, image, now)

        if ev.action == Action.TRIGGER:
            snapshot = self.store.save_snapshot(evidence, now, f"{ep.code}_{ep.number}") if evidence is not None else None
            ep.event_id = self.store.open_behavior(
                start=ep.start, person_no=ep.number, person_name=person.sure_name if person else None,
                face_person_id=person.sure_face_id if person else None, behavior=ep.code, duration=ev.duration, confidence=ep.confidence,
                description=description, snapshot=snapshot,
            )
            ep.extra["db_refreshed"] = now
            if evidence is not None:
                msg_dur = ev.total_duration if ev.total_duration is not None else ev.duration
                self.notifier.send_photo(
                    evidence,
                    behavior_message(label, name, description, msg_dur, cumulative=ev.cumulative),
                    tag=tag,
                )

        elif ev.action == Action.REPEAT:
            if ep.event_id is not None:
                self.store.update_behavior(ep.event_id, duration=ev.duration, confidence=ep.confidence,
                                           description=description, alert_sent=True)
            else:
                # 延續自冷卻期後進入第二階段：補開一筆資料庫紀錄與截圖（起點與時長為本次真實連續時段）
                snapshot = self.store.save_snapshot(evidence, now, f"{ep.code}_{ep.number}") if evidence is not None else None
                ep.event_id = self.store.open_behavior(
                    start=ep.start, person_no=ep.number, person_name=person.sure_name if person else None,
                    face_person_id=person.sure_face_id if person else None, behavior=ep.code, duration=ev.duration,
                    confidence=ep.confidence, description=description, snapshot=snapshot,
                )
                ep.extra["db_refreshed"] = now
            if evidence is not None:
                msg_dur = ev.total_duration if ev.total_duration is not None else ev.duration
                self.notifier.send_photo(
                    evidence,
                    behavior_message(label, name, description, msg_dur, cumulative=ev.cumulative),
                    tag=tag,
                )

        elif ev.action == Action.END:
            # 行為結束只寫紀錄，不通知（規格 2.5）
            if ep.event_id is not None:
                self.store.update_behavior(ep.event_id, duration=ev.duration, confidence=ep.confidence,
                                           end=ep.last_active)
            log.info("%s %s 結束，共 %s", label, name, format_duration(ev.duration))

    def _refresh_ongoing(self, now: float) -> None:
        """進行中且已警報的事件，定期把持續秒數寫回資料庫，網頁事件列表才看得到最新長度。"""
        for ep in self.timer.active_episodes:
            if ep.event_id is None:
                continue
            if now - ep.extra.get("db_refreshed", 0) >= DB_REFRESH_SECONDS:
                ep.extra["db_refreshed"] = now
                self.store.update_behavior(ep.event_id, duration=ep.duration(), confidence=ep.confidence)

    def _on_face_identified(self, number: int, face_id: int, name: str | None) -> None:
        """某個編號認出是誰：今天這個編號已經寫進資料庫的事件補上名字。"""
        self.store.link_face(number, self._midnight(), face_id, name or f"P{face_id:03d}")

    def _confirm_gesture(self, people: list[Person], now: float) -> list[GestureTrigger]:
        """剛認到第一次中指時，直接拿最新畫面再看手，不等下一輪完整分析。"""
        person = self.gesture.awaiting_confirm(people, now)
        if person is None or self.source is None:
            return []
        for _ in range(VOTE_CHECKS - 1):
            newer = self.source.peek_newer(now, timeout=CONFIRM_WAIT_SECONDS)
            if newer is None:
                break
            now = newer.timestamp
            triggers = self.gesture.recheck(newer.image, person, people, now)
            if triggers:
                return triggers
        return []

    def _open_by_gesture(self, trigger: GestureTrigger) -> None:
        """gesture.unlock_door 開啟時請門禁開門；只接受認出臉且已命名的人。"""
        if not self.cfg.get("gesture.unlock_door", False):
            return
        client = getattr(self.intrusion.source, "client", None)
        if not trigger.named or client is None or not client.configured:
            log.warning("手勢未開門：%s", "沒有剛確認過臉的已命名人員" if not trigger.named else "尚未接上門禁系統")
            self.gesture.set_unlock(trigger, "failed")
            return
        self.gesture.set_unlock(trigger, "pending")

        def run() -> None:
            try:
                client.unlock(f"手勢開門：{trigger.person_name}")
            except Exception as exc:
                log.warning("手勢開門失敗：%s", exc)
                self.gesture.set_unlock(trigger, "failed")
            else:
                waited = f"，第一次認到後 {time.time() - trigger.first_seen:.1f} 秒" if trigger.first_seen else ""
                log.info("手勢已開門：%s%s", trigger.person_name, waited)
                self.gesture.set_unlock(trigger, "opened")

        threading.Thread(target=run, name="gesture-unlock", daemon=True).start()

    def _handle_zones(self, people, gone, size, now, raw_image, by_number, extra_boxes=()) -> None:
        # 持續為還在緩衝窗內的進場事件收集清晰候選圖
        self._entry_frames.observe(now, raw_image, by_number)

        names = {p.number: (p.sure_name, p.sure_face_id) for p in people}
        for g in gone:
            names.setdefault(g.number, self.faces.name_of(g.number)[::-1])
        door_open = self.counter.enabled and self.door_sensor.update(
            raw_image, people, self.counter.polygon, now, extra_boxes)
        passage_events: list[PassageEvent] = []
        if any(self.counter.near_door(p.xyxy, size) for p in people):
            self._near_door_ts = now
        for ze in self.counter.update(people, gone, size, now, door_open):
            name, face_id = names.get(ze.number, (None, None))
            row_id = self.store.add_zone_event(ts=ze.timestamp, person_no=ze.number, person_name=name,
                                               face_person_id=face_id, direction=ze.direction)
            passage_events.append(PassageEvent(row_id, ze.direction, ze.timestamp))
            self._occupancy = self.store.occupancy()
            log.info("%s #%s，場域人數 %d", "進場" if ze.direction == "in" else "離場", ze.number, self._occupancy)
            ze.row_id = row_id  # type: ignore[attr-defined]
            ze.person_name = name
            # 沒接上刷卡來源時無從核對離場，只檢查進場
            if ze.direction == "in" or self.intrusion.source.connected:
                self.intrusion.add_entry(ze)
            if ze.direction == "in":
                p = by_number.get(ze.number)
                self._entry_frames.start(row_id, ze.number, ze.timestamp, raw_image,
                                         box=p.xyxy if p else None, has_face=p is not None and p.face_id is not None)

        if self.counter.enabled:
            for done in self.passages.update(now, door_open, raw_image, passage_events):
                self._save_passage(done)

        # 若待檢查的人在離場前才剛認出臉，補記姓名避免離場忘記追蹤後退回 #編號
        for pending_ze in self.intrusion.pending_entries:
            _, cur_name = self.faces.name_of(pending_ze.number)
            if cur_name:
                pending_ze.person_name = cur_name

        checked = self.intrusion.check(now)
        pending_ids = {getattr(e, "row_id", None) for e in self.intrusion.pending_entries}
        min_gap = float(self.cfg.get("zones.intrusion_min_gap_seconds", 1.0))
        for ze in checked:
            row_id = getattr(ze, "row_id", None)
            pair = self._entry_frames.pop_best_pair(row_id, min_gap_seconds=min_gap) if row_id is not None else []
            snapshot = self.store.save_snapshot(pair[0], ze.timestamp, f"intrusion_{ze.number}") if pair else None
            if len(pair) >= 2:
                self.store.save_snapshot(pair[1], ze.timestamp, f"intrusion_{ze.number}_2")
            if row_id is not None:
                self.store.mark_intrusion(row_id, snapshot, verified=self.intrusion.source.connected)
            if self.cfg.get("zones.intrusion_alert") and pair and ze.direction == "in":
                _, cur_name = self.faces.name_of(ze.number)
                who_label = cur_name or ze.person_name or f"#{ze.number}"
                self.notifier.send_photos(pair, f"{who_label} 進場，但沒有對應的刷卡紀錄")
        self._entry_frames.prune({pid for pid in pending_ids if pid is not None})

    def _save_passage(self, p: Passage) -> None:
        self.store.add_passage(
            opened_at=p.opened_at, closed_at=p.closed_at or p.last_open,
            events=[(e.row_id, e.direction) for e in p.events],
            photos=[(s.timestamp, s.jpeg) for s in self.passages.pick_shots(p)],
        )
        log.info("開門 %.0f 秒，進 %d 出 %d", p.last_open - p.opened_at, p.count("in"), p.count("out"))
        self.directions.submit(getattr(self.intrusion.source, "client", None), p,
                               bool(self.cfg.get("door_api.report_direction", False)))

    # ---------- 畫面標註與發布 ----------
    def render(
        self,
        image: np.ndarray,
        people: list[Person],
        dark: bool = False,
        now: float | None = None,
        idle: bool = False,
        schedule_reason: str | None = None,
    ) -> np.ndarray:
        """畫出入口區、每個人的框、編號、行為與累計秒數。"""
        out = image.copy()
        h, w = out.shape[:2]
        if self.counter.enabled:
            pts = np.array([[int(x * w), int(y * h)] for x, y in self.counter.polygon], np.int32)
            # 只對入口多邊形外接矩形 ROI 做半透明混合，避免每幀拷貝整張大圖
            rx1 = max(0, int(pts[:, 0].min()))
            ry1 = max(0, int(pts[:, 1].min()))
            rx2 = min(w, int(pts[:, 0].max()) + 1)
            ry2 = min(h, int(pts[:, 1].max()) + 1)
            if rx2 > rx1 and ry2 > ry1:
                roi = out[ry1:ry2, rx1:rx2]
                overlay = roi.copy()
                cv2.fillPoly(overlay, [pts - np.array([[rx1, ry1]], np.int32)], COLOR_ZONE)
                out[ry1:ry2, rx1:rx2] = cv2.addWeighted(overlay, 0.2, roi, 0.8, 0)
            cv2.polylines(out, [pts], True, COLOR_ZONE, 2)

        if self.gesture.show_skeleton:
            draw_pose_skeleton(out, people)
            draw_hand_skeletons(out, self.gesture.hands)

        for p in people:
            x1, y1, x2, y2 = (int(v) for v in p.xyxy)
            alerting = any(sec >= self.thresholds.get(code, float("inf")) for code, sec in p.behaviors.items())
            gst = self.gesture.status_of(p.number) if p.number is not None else None
            r = self.vlm.get(p.number, now) if now is not None else None
            if gst and gst.status == "door_open":
                color = (60, 220, 100)
            elif r is not None and r.activity == EMPTY:
                color = COLOR_EMPTY
            else:
                color = COLOR_ALERT if alerting else COLOR_NORMAL
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if (gst and gst.status == "door_open") else 2)
            vlm_tag = None
            if r is not None:
                vlm_tag = "IDLE" if r.activity == "idle_at_computer" else r.activity.upper()
            lines = [_overlay_label(p)] + [
                f"{(vlm_tag or 'SLACK') if c == 'B0' else c} {int(s)}s"
                for c, s in sorted(p.behaviors.items())
            ]
            if r is not None and r.activity == EMPTY:
                lines.append("EMPTY")
            if gst and gst.status == "door_open":
                lines.append("DOOR OPEN")
            elif gst and gst.status == "holding":
                lines.append(f"MIDDLE {gst.hold_seconds:.1f}s")
            elif gst and gst.status == "unnamed":
                lines.append("MIDDLE (NO NAME)")
            elif gst and gst.status == "unverified":
                lines.append("MIDDLE (LOOK AT CAMERA)")
            for i, text in enumerate(lines):
                y = y1 - 8 - (len(lines) - 1 - i) * 22
                if y < 16:  # 太靠上就改畫在框內
                    y = y1 + 20 + i * 22
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(out, (x1, y - th - 4), (x1 + tw + 6, y + 4), color, -1)
                cv2.putText(out, text, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if now is not None and self.gesture.enabled:
            gstate = self.gesture.door_open_state(now)
            if gstate["door_open"]:
                who_ascii = gstate["door_open_by"] if (gstate["door_open_by"] or "").isascii() else "NAMED USER"
                title = {None: "GESTURE", "pending": "UNLOCKING", "failed": "UNLOCK FAILED"}.get(gstate["unlock"], "DOOR OPEN")
                banner = f"{title} - {who_ascii} ({gstate['door_open_remaining_s']:.0f}s)"
                (tw, th), baseline = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                bx1, by1 = 12, 12
                bx2, by2 = min(w - 12, bx1 + tw + 24), by1 + th + baseline + 18
                cv2.rectangle(out, (bx1, by1), (bx2, by2), (45, 175, 70), -1)
                cv2.putText(out, banner, (bx1 + 12, by2 - baseline - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        info = f"{self._fps:.1f} fps  people {len(people)}"
        if dark:
            info += "  [DARK PAUSED]"
        elif schedule_reason == "dark":
            info += "  [DARK]"
        elif schedule_reason == "break":
            info += "  [BREAK]"
        elif schedule_reason == "off_hours":
            info += "  [OFF-HOURS]"
        elif idle:
            info += "  [IDLE]"
        if self.counter.enabled:
            info += f"  in {self.counter.count_in} out {self.counter.count_out}  room {self._occupancy}"
            if self.door_sensor.is_open:
                info += "  door open"
        (tw, th), baseline = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        pad = 6
        bx1, by1 = 8, max(0, h - th - baseline - pad * 2 - 6)
        bx2, by2 = min(w, bx1 + tw + pad * 2), h - 6
        roi = out[by1:by2, bx1:bx2]
        if roi.size > 0:
            out[by1:by2, bx1:bx2] = cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0)
        cv2.putText(out, info, (bx1 + pad, by2 - baseline - pad + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def _publish(self, annotated: np.ndarray, people: list[Person], size: tuple[int, int], now: float) -> None:
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._state_lock:
            self._people = []
            for p in people:
                r = self.vlm.get(p.number, now)
                gst = self.gesture.status_of(p.number) if p.number is not None else None
                self._people.append({
                    "number": p.number,
                    "label": f"{p.name}？" if p.uncertain and p.name else p.label,
                    "uncertain": p.uncertain,
                    "name": p.name,
                    "named": p.named,
                    "face_id": p.face_id,
                    "box": [round(v, 1) for v in p.xyxy],
                    "behaviors": {c: round(s, 1) for c, s in p.behaviors.items()},
                    "activity": ACTIVITY_LABELS.get(r.activity) if r else None,
                    "activity_detail": r.detail if r and r.detail else None,
                    "empty": r is not None and r.activity == EMPTY,
                    "gesture": gst.gesture if gst else None,
                    "gesture_hold_s": round(gst.hold_seconds, 1) if gst else 0.0,
                    "gesture_status": gst.status if gst else None,
                })
            self._frame_size = size
            graw = self.gesture.door_open_state(now)
            self._last_gesture_state = {
                **graw,
                "door_open_at": datetime.fromtimestamp(graw["door_open_at"], tz=timezone.utc).isoformat()
                if graw["door_open_at"] else None,
                "recent": [
                    {
                        "at": datetime.fromtimestamp(item["timestamp"], tz=timezone.utc).isoformat(),
                        "person_no": item["person_no"],
                        "person_name": item["person_name"],
                        "face_id": item["face_id"],
                        "unlock": item["unlock"],
                    }
                    for item in graw["recent"]
                ],
            }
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

    def correct_occupancy(self, count: int, note: str | None = None) -> dict:
        item = self.store.correct_occupancy(count, ts=time.time(), note=note)
        self._occupancy = self.store.occupancy()
        log.info("手動修正場域人數：%d → %d", item["before"], item["count"])
        return item

    def undo_occupancy(self, base_id: int) -> dict | None:
        item = self.store.undo_occupancy(base_id, ts=time.time())
        if item is not None:
            self._occupancy = self.store.occupancy()
            log.info("復原場域人數修正 %d，目前 %d", base_id, self._occupancy)
        return item

    def review_passage(self, passage_id: int, count_in: int | None, count_out: int | None) -> dict | None:
        item = self.store.review_passage(passage_id, count_in, count_out, ts=time.time())
        if item is not None:
            self._occupancy = self.store.occupancy()
            log.info("確認開門紀錄 %d：進 %s 出 %s，場域人數 %d", passage_id, count_in, count_out, self._occupancy)
        return item

    def _midnight(self) -> datetime:
        tz = ZoneInfo(self.cfg.get("timezone", "Asia/Taipei"))
        return datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)

    def state(self) -> dict:
        midnight = self._midnight()
        with self._state_lock:
            people = list(self._people)
            size = self._frame_size
            gesture_state = dict(self._last_gesture_state) if self._last_gesture_state else {
                "door_open": False,
                "door_open_by": None,
                "door_open_at": None,
                "door_open_remaining_s": 0.0,
                "hands_detected": 0,
                "middle_finger_detected": False,
                "recent": [],
            }
            gesture_state["enabled"] = self.gesture.enabled
            gesture_state["show_skeleton"] = self.gesture.show_skeleton
            gesture_state["require_named_face"] = bool(self.cfg.get("gesture.require_named_face", True))
            gesture_state["unlock_door"] = bool(self.cfg.get("gesture.unlock_door", False))
        source = self.source
        return {
            "running": self._running,
            "fps": round(self._fps, 2),
            "frame_size": size,
            "people": people,
            "behavior_names": behaviors.NAMES,
            "thresholds": self.thresholds,
            "counts_today": self.store.zone_counts(midnight),
            "occupancy": self.store.occupancy(),  # 場域人數，漏算時可能是負數
            "pending_passages": self.store.pending_passages(),
            "zone_enabled": self.counter.enabled,
            "vlm_enabled": self.vlm.enabled,
            "telegram_enabled": self.notifier.enabled,
            "gesture": gesture_state,
            "source_type": self.cfg.get("source.type"),
            "source_connected": getattr(source, "connected", None),
            "error": self.last_error,
            "health": self.health.snapshot(),
            "monitoring_active": self._monitoring_active and self._schedule_reason is None,
            "schedule_reason": self._schedule_reason,
        }
