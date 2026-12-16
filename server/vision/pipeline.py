"""分析主流程：把所有模組串起來，在背景執行緒持續跑。

每一張畫面的處理步驟：
  0. 暗光保護：畫面平均亮度低於 min_brightness 時暫停偵測，避免關燈後雜訊亂抓人與假臉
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
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from config import SERVER_DIR, Config

from . import behaviors
from .alerts import TelegramNotifier, behavior_message
from .behaviors import Action, BehaviorTimer, FeatureExtractor, TimerEvent
from .detect import Detector
from .events import EventStore
from .faces import FaceIdentifier
from .faces.store import FaceStore
from .sources import FrameSource, create_source
from .track import DailyNumberer
from .types import Box, Frame, Person, format_duration
from .vlm import ACTIVITY_LABELS, WHITELIST_ACTIVITIES, VlmDescriber
from .zones import EntranceCounter, EntryFrameBuffer, IntrusionDetector, create_swipe_source

log = logging.getLogger(__name__)

DB_REFRESH_SECONDS = 10  # 進行中事件每隔多久把持續秒數寫回資料庫

# 標註顏色（BGR）
COLOR_NORMAL = (80, 200, 80)
COLOR_ALERT = (40, 40, 230)
COLOR_ZONE = (255, 180, 0)

VLM_EVIDENCE_CODES = frozenset({"B0", "B1", "B3", "B5", "B6"})


def _overlay_label(p: Person) -> str:
    """OpenCV 畫不出中文：名字不是英數字時，畫面上改顯示 #編號 和代號。"""
    if p.name and p.name.isascii():
        return f"#{p.number} {p.name}"
    if p.face_id is not None:
        return f"#{p.number} P{p.face_id:03d}"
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
        self.faces = FaceIdentifier(cfg.get("faces"), self.face_store, on_identified=self._on_face_identified)
        self.counter = EntranceCounter(cfg.get("zones.entrance"))
        # 重新啟動後接續今天的進出數，畫面上的場域人數才不會歸零
        today = self.store.zone_counts(self._midnight())
        self.counter.count_in, self.counter.count_out = today["in"], today["out"]
        self.intrusion = self._make_intrusion_detector()
        self._entry_frames = EntryFrameBuffer(
            capture_seconds=float(cfg.get("zones.intrusion_capture_seconds", 4.0)),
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
        self._vlm_anchors: dict[int, tuple[float, tuple[float, float], float, float]] = {}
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

    def _make_intrusion_detector(self) -> IntrusionDetector:
        swipe_source = create_swipe_source(
            self.cfg.get("zones.swipe_source"),
            self.cfg.data_dir().parent,
            door_cfg=self.cfg.get("door_api"),
            door_username=Config.secret("DOOR_ADMIN_USERNAME"),
            door_password=Config.secret("DOOR_ADMIN_PASSWORD"),
            door_readonly_token=Config.secret("DOOR_READONLY_TOKEN"),
        )
        return IntrusionDetector(
            swipe_source,
            float(self.cfg.get("zones.swipe_window_before_seconds", 60)),
            float(self.cfg.get("zones.swipe_window_after_seconds", 10)),
        )

    def _apply_light_config(self) -> None:
        """可以不重啟就套用的設定：門檻、規則參數、多模態、入口區。"""
        self.thresholds = behaviors.thresholds_from_config(self.cfg.get("behaviors", {}))
        self.rules = self.cfg.get("rules", {})
        self.features.update_rules(self.rules)
        self.timer.grace = float(self.cfg.get("analysis.grace_seconds", 5))
        self.timer.repeat = float(self.cfg.get("alerts.repeat_minutes", 5)) * 60
        self.timer.cooldown = float(self.cfg.get("alerts.cooldown_seconds", 60) or 0)
        self.timer.stage2 = float(self.cfg.get("alerts.stage2_seconds", 60) or 0)
        self.numberer.lost_seconds = float(self.cfg.get("analysis.track_lost_seconds", 10))
        self.min_brightness = float(self.cfg.get("analysis.min_brightness", 0) or 0)
        self.vlm.update_config(self.cfg.get("vlm"))
        self.counter.set_polygon(self.cfg.get("zones.entrance") or [])
        self.faces.update_config(self.cfg.get("faces"))
        self.object_every_n = max(1, int(self.cfg.get("models.object_every_n", 2)))
        self._entry_frames.capture_seconds = float(self.cfg.get("zones.intrusion_capture_seconds", 4.0))
        self.intrusion.window_before = float(self.cfg.get("zones.swipe_window_before_seconds", 60))
        self.intrusion.window_after = float(self.cfg.get("zones.swipe_window_after_seconds", 10))

    def apply_config(self, old: dict, new: dict) -> None:
        """網頁存檔後呼叫。影像來源或模型改了就重啟分析執行緒，其他直接套用。"""
        self._apply_light_config()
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

        # 0) 暗光保護：關燈後畫面極暗，跳過偵測與人臉建檔避免椅子雜物變幽靈人臉
        if self.min_brightness > 0 and _frame_brightness(frame.image) < self.min_brightness:
            annotated = self.render(frame.image, [], dark=True)
            self._publish(annotated, [], (w, h), now)
            return []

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
            self.faces.reset()
            self.timer.reset_history()
            self._vlm_anchors.clear()

        # 2.5) 人臉歸人：認出來的人，畫面和事件改用名字或代號
        self.faces.identify(frame.image, people, now)

        # 3) 特徵 + 姿勢變化保護（人一旦站起或大移動，立刻撤銷舊的 VLM 摸魚標籤）
        feats = {}
        posture_broken = False
        for p in people:
            r = self.vlm.get(p.number, now)
            if r is not None and r.activity not in WHITELIST_ACTIVITIES:
                if self._posture_broke(p, r.timestamp):
                    inv = getattr(self.vlm, "invalidate", None)
                    if inv:
                        inv(p.number)
                    self._vlm_anchors.pop(p.number, None)
                    r = None
                    posture_broken = True
            else:
                self._vlm_anchors.pop(p.number, None)

            feats[p.number] = self.features.compute(
                p, self._objects, now, r.activity if r else None, r.timestamp if r else None)

        # 4) 多模態（背景執行）：有人的時候定時送；出現候選或姿勢剛改變時提早送
        refresh = self.cfg.get("vlm.confirm_refresh_seconds", 10)
        urgent = posture_broken or any(
            f.needs_vlm_confirm and (f.vlm_age is None or f.vlm_age > refresh) for f in feats.values()
        )
        self.vlm.maybe_submit(frame.image, people, now, urgent=urgent)

        # 5) 行為判定與計時（同一人優先以人臉 id 共用冷卻與第二階段累計）
        results: dict[int, dict[str, tuple[bool, float]]] = {}
        identities: dict[int, str] = {}
        for p in people:
            results[p.number] = behaviors.evaluate_all(feats[p.number], self.rules)
            identities[p.number] = f"face:{p.face_id}" if p.face_id is not None else f"no:{p.number}"
        timer_events = self.timer.step(now, results, self.thresholds, identities=identities)

        ongoing = self.timer.ongoing(now)
        for p in people:
            p.behaviors = ongoing.get(p.number, {})
        annotated = self.render(frame.image, people, now=now)
        by_number = {p.number: p for p in people}
        for ev in timer_events:
            self._handle_timer_event(ev, annotated, now, by_number.get(ev.episode.number))
        self._refresh_ongoing(now)

        # 6) 進出計數與闖空門（用原始清晰畫面收集雙截圖）
        self._handle_zones(people, gone, (w, h), now, frame.image, by_number)
        gone_nums = {g.number for g in gone}
        self.features.forget(gone_nums)
        self.faces.forget(gone_nums)
        for n in gone_nums:
            self._vlm_anchors.pop(n, None)

        # 7) 發布給網頁
        self._publish(annotated, people, (w, h), now)
        return timer_events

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
        # 有命名用名字，沒命名用編號（含代號）
        label = (person.name or person.label) if person else f"#{ep.number}"
        description = vlm_res.detail if vlm_res and vlm_res.detail else None
        evidence = self._evidence_image(ep.code, ep.number, image, now)

        if ev.action == Action.TRIGGER:
            snapshot = self.store.save_snapshot(evidence, now, f"{ep.code}_{ep.number}") if evidence is not None else None
            ep.event_id = self.store.open_behavior(
                start=ep.start, person_no=ep.number, person_name=person.name if person else None,
                face_person_id=person.face_id if person else None, behavior=ep.code, duration=ev.duration, confidence=ep.confidence,
                description=description, snapshot=snapshot,
            )
            ep.extra["db_refreshed"] = now
            if evidence is not None:
                self.notifier.send_photo(evidence, behavior_message(label, name, description, ev.duration))

        elif ev.action == Action.REPEAT:
            if ep.event_id is not None:
                self.store.update_behavior(ep.event_id, duration=ev.duration, confidence=ep.confidence,
                                           description=description, alert_sent=True)
            else:
                # 延續自冷卻期後進入第二階段：補開一筆資料庫紀錄與截圖
                snapshot = self.store.save_snapshot(evidence, now, f"{ep.code}_{ep.number}") if evidence is not None else None
                ep.event_id = self.store.open_behavior(
                    start=ep.start, person_no=ep.number, person_name=person.name if person else None,
                    face_person_id=person.face_id if person else None, behavior=ep.code, duration=ev.duration,
                    confidence=ep.confidence, description=description, snapshot=snapshot,
                )
                ep.extra["db_refreshed"] = now
            if evidence is not None:
                self.notifier.send_photo(evidence, behavior_message(label, name, description, ev.duration))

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

    def _on_face_identified(self, number: int, face_id: int, name: str | None) -> None:
        """某個編號認出是誰：今天這個編號已經寫進資料庫的事件補上名字。"""
        self.store.link_face(number, self._midnight(), face_id, name or f"P{face_id:03d}")

    def _handle_zones(self, people, gone, size, now, raw_image, by_number) -> None:
        # 持續為還在緩衝窗內的進場事件收集清晰候選圖
        self._entry_frames.observe(now, raw_image, by_number)

        names = {p.number: (p.name, p.face_id) for p in people}
        for g in gone:
            names.setdefault(g.number, self.faces.name_of(g.number)[::-1])
        for ze in self.counter.update(people, gone, size, now):
            name, face_id = names.get(ze.number, (None, None))
            row_id = self.store.add_zone_event(ts=ze.timestamp, person_no=ze.number, person_name=name,
                                               face_person_id=face_id, direction=ze.direction)
            log.info("%s #%s", "進場" if ze.direction == "in" else "離場", ze.number)
            if ze.direction == "in":
                ze.row_id = row_id  # type: ignore[attr-defined]
                self.intrusion.add_entry(ze)
                p = by_number.get(ze.number)
                self._entry_frames.start(row_id, ze.number, ze.timestamp, raw_image,
                                         box=p.xyxy if p else None, has_face=face_id is not None)

        checked = self.intrusion.check(now)
        pending_ids = {getattr(e, "row_id", None) for e in self.intrusion._pending}
        min_gap = float(self.cfg.get("zones.intrusion_min_gap_seconds", 1.0))
        for ze in checked:
            row_id = getattr(ze, "row_id", None)
            pair = self._entry_frames.pop_best_pair(row_id, min_gap_seconds=min_gap) if row_id is not None else []
            snapshot = self.store.save_snapshot(pair[0], ze.timestamp, f"intrusion_{ze.number}") if pair else None
            if len(pair) >= 2:
                self.store.save_snapshot(pair[1], ze.timestamp, f"intrusion_{ze.number}_2")
            if row_id is not None:
                self.store.mark_intrusion(row_id, snapshot)
            if self.cfg.get("zones.intrusion_alert") and pair:
                _, cur_name = self.faces.name_of(ze.number)
                who_label = cur_name or f"#{ze.number}"
                self.notifier.send_photos(pair, f"{who_label} 進場，但沒有對應的刷卡紀錄")
        self._entry_frames.prune({pid for pid in pending_ids if pid is not None})

    # ---------- 畫面標註與發布 ----------
    def render(self, image: np.ndarray, people: list[Person], dark: bool = False, now: float | None = None) -> np.ndarray:
        """畫出入口區、每個人的框、編號、行為與累計秒數。"""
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
            vlm_tag = None
            if now is not None:
                r = self.vlm.get(p.number, now)
                if r is not None:
                    vlm_tag = "IDLE" if r.activity == "idle_at_computer" else r.activity.upper()
            lines = [_overlay_label(p)] + [
                f"{(vlm_tag or 'SLACK') if c == 'B0' else c} {int(s)}s"
                for c, s in sorted(p.behaviors.items())
            ]
            for i, text in enumerate(lines):
                y = y1 - 8 - (len(lines) - 1 - i) * 22
                if y < 16:  # 太靠上就改畫在框內
                    y = y1 + 20 + i * 22
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(out, (x1, y - th - 4), (x1 + tw + 6, y + 4), color, -1)
                cv2.putText(out, text, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        info = f"{self._fps:.1f} fps  people {len(people)}"
        if dark:
            info += "  [DARK PAUSED]"
        if self.counter.enabled:
            info += f"  in {self.counter.count_in} out {self.counter.count_out}  room {self.counter.occupancy}"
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
                self._people.append({
                    "number": p.number,
                    "label": p.label,
                    "name": p.name,
                    "face_id": p.face_id,
                    "box": [round(v, 1) for v in p.xyxy],
                    "behaviors": {c: round(s, 1) for c, s in p.behaviors.items()},
                    "activity": ACTIVITY_LABELS.get(r.activity) if r else None,
                    "activity_detail": r.detail if r and r.detail else None,
                })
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
