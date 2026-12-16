"""系統自檢與異常／恢復通知（HA）。

獨立背景巡檢執行緒，不依賴分析主迴圈，定期檢查：
- source：即時串流超過 stream_stall_seconds 無新幀或斷線
- pipeline：分析主迴圈非預期中止或連續處理例外
- vlm：多模態 API 連續失敗或連續空解析
- door_api：門禁唯讀 API 連續查詢失敗（低頻主動探活）
- disk：資料目錄剩餘磁碟空間過低

狀態機具備啟動寬限、去抖動、防洗版重發（remind_minutes）與異常排除後的恢復通知。
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .types import format_duration

log = logging.getLogger(__name__)


@dataclass
class _CompState:
    failing: bool = False
    alerted: bool = False
    failed_since: float | None = None
    last_alert: float = 0.0
    detail: str = ""


class HealthMonitor:
    def __init__(
        self,
        pipeline: Any,
        cfg: dict | None = None,
        *,
        on_maintenance: Callable[[], None] | None = None,
    ):
        self.pipeline = pipeline
        self.cfg = cfg or {}
        self.on_maintenance = on_maintenance
        self._states: dict[str, _CompState] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_mono = time.monotonic()
        self._last_door_probe = 0.0
        self._last_maintenance = 0.0

    def update_config(self, cfg: dict | None) -> None:
        self.cfg = cfg or {}

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled", True))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._started_mono = time.monotonic()
        # 每次啟動建立獨立的 stop Event，避免重啟時舊執行緒被 clear() 復活造成雙巡檢
        stop_ev = threading.Event()
        self._stop = stop_ev
        self._thread = threading.Thread(target=self._loop, args=(stop_ev,), name="health", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def _loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            try:
                interval = max(5.0, float(self.cfg.get("check_interval_seconds", 15)))
            except (TypeError, ValueError):
                interval = 15.0
            if stop_ev.wait(interval):
                break
            try:
                self.check_once()
            except Exception:
                log.exception("健康檢查執行異常")
            if self.on_maintenance and not stop_ev.is_set():
                now = time.monotonic()
                if now - self._last_maintenance >= 3600.0:
                    self._last_maintenance = now
                    try:
                        self.on_maintenance()
                    except Exception:
                        log.exception("背景維護工作異常")

    def check_once(self, now_mono: float | None = None) -> dict[str, dict[str, Any]]:
        """執行一次健康檢查並視狀態變化發送異常／恢復通知（可由測試直接呼叫）。"""
        now = time.monotonic() if now_mono is None else now_mono
        grace = float(self.cfg.get("startup_grace_seconds", 45))
        in_grace = (now - self._started_mono) < grace
        remind_sec = max(60.0, float(self.cfg.get("remind_minutes", 60)) * 60.0)

        results = self._collect(now)
        alerts_to_send: list[str] = []

        with self._lock:
            for name, (ok, detail, safe_detail) in results.items():
                st = self._states.setdefault(name, _CompState())
                if ok:
                    if st.alerted:
                        downtime = format_duration(max(0.0, now - (st.failed_since or now)))
                        alerts_to_send.append(f"[系統恢復] {name} 已恢復正常（中斷約 {downtime}）")
                    st.failing = False
                    st.alerted = False
                    st.failed_since = None
                    st.detail = ""
                else:
                    st.detail = detail
                    if not st.failing:
                        st.failing = True
                        st.failed_since = now
                    if in_grace or not self.enabled or name == "telegram":
                        continue
                    if not st.alerted:
                        st.alerted = True
                        st.last_alert = now
                        alerts_to_send.append(f"[系統異常] {name}：{safe_detail}")
                    elif now - st.last_alert >= remind_sec:
                        st.last_alert = now
                        downtime = format_duration(max(0.0, now - (st.failed_since or now)))
                        alerts_to_send.append(f"[系統持續異常] {name}（已持續 {downtime}）：{safe_detail}")

        for msg in alerts_to_send:
            log.warning("%s", msg)
            notifier = getattr(self.pipeline, "notifier", None)
            if notifier is not None and hasattr(notifier, "send_text"):
                notifier.send_text(msg, admin=True)

        return self.snapshot()

    def _collect(self, now: float) -> dict[str, tuple[bool, str, str]]:
        """回傳 {元件名: (是否正常, 完整內部細節, 可安全外送的無內網位址摘要)}。"""
        p = self.pipeline
        out: dict[str, tuple[bool, str, str]] = {}

        # 1) Pipeline 主迴圈
        stopped_ok = bool(getattr(p, "_stopped_intentionally", False))
        src = getattr(p, "source", None)
        src_finished = bool(getattr(src, "finished", False))
        consec_err = int(getattr(p, "_consecutive_errors", 0))
        if not stopped_ok and not src_finished and not getattr(p, "running", False):
            err = getattr(p, "last_error", None) or "分析執行緒未運行"
            out["pipeline"] = (False, err, "分析主迴圈已中止，請查看伺服器紀錄")
        elif consec_err >= 5:
            out["pipeline"] = (
                False,
                f"連續 {consec_err} 張畫面處理失敗：{getattr(p, 'last_error', '')}",
                f"分析主迴圈連續 {consec_err} 張畫面處理失敗",
            )
        else:
            out["pipeline"] = (True, "", "")

        # 2) 影像來源（僅對即時串流／webcam 檢查停格）
        src_type = p.cfg.get("source.type", "")
        if src_type in ("mjpeg", "webcam") and getattr(p, "running", False):
            stall_limit = float(self.cfg.get("stream_stall_seconds", 60))
            last_frame = getattr(p, "_last_frame_mono", None)
            ref = last_frame if last_frame is not None else getattr(p, "_started_mono", now)
            age = now - ref
            if age >= stall_limit:
                msg = f"{src_type} 串流已 {int(age)} 秒無新畫面"
                out["source"] = (False, msg, msg)
            else:
                out["source"] = (True, "", "")
        else:
            out["source"] = (True, "", "")

        # 3) VLM 多模態
        vlm = getattr(p, "vlm", None)
        if vlm is not None and getattr(vlm, "enabled", False):
            v_fail = int(getattr(vlm, "consecutive_failures", 0))
            v_empty = int(getattr(vlm, "consecutive_empty", 0))
            if v_fail >= 3:
                code = getattr(vlm, "last_error_code", None) or "請求異常"
                out["vlm"] = (
                    False,
                    f"多模態 API 連續失敗 {v_fail} 次：{getattr(vlm, 'last_error', '')}",
                    f"多模態 API 連續失敗 {v_fail} 次（{code}）",
                )
            elif v_empty >= 5:
                msg = f"多模態 API 連續 {v_empty} 次回傳無法解析的內容"
                out["vlm"] = (False, msg, msg)
            else:
                out["vlm"] = (True, "", "")
        else:
            out["vlm"] = (True, "", "")

        # 4) 門禁唯讀 API（有啟用時每 60 秒低頻探活）
        swipe_src = getattr(getattr(p, "intrusion", None), "source", None)
        if swipe_src is not None and hasattr(swipe_src, "probe"):
            if now - self._last_door_probe >= 60.0:
                self._last_door_probe = now
                try:
                    swipe_src.probe()
                except Exception:
                    pass
            d_fail = int(getattr(swipe_src, "consecutive_failures", 0))
            if d_fail >= 3:
                code = getattr(swipe_src, "last_error_code", None) or "連線異常"
                out["door_api"] = (
                    False,
                    f"門禁 API 連續失敗 {d_fail} 次：{getattr(swipe_src, 'last_error', '')}",
                    f"門禁 API 連續失敗 {d_fail} 次（{code}）",
                )
            else:
                out["door_api"] = (True, "", "")
        else:
            out["door_api"] = (True, "", "")

        # 5) 磁碟空間（停用時明確回 ok，避免殘留舊的 failing 狀態）
        min_gb = float(self.cfg.get("min_disk_free_gb", 1.0) or 0)
        if min_gb > 0:
            try:
                data_dir = Path(p.cfg.data_dir())
                target = data_dir if data_dir.exists() else data_dir.parent
                free_gb = shutil.disk_usage(target).free / (1024 ** 3)
                if free_gb < min_gb:
                    msg = f"資料磁碟剩餘空間僅 {free_gb:.2f} GB（低於 {min_gb:.1f} GB）"
                    out["disk"] = (False, msg, msg)
                else:
                    out["disk"] = (True, "", "")
            except OSError as exc:
                out["disk"] = (False, f"無法檢查磁碟空間：{exc}", "無法檢查資料磁碟空間")
        else:
            out["disk"] = (True, "", "")

        # 6) Telegram（不靠 Telegram 自報，供需登入的 /api/state 顯示）
        notifier = getattr(p, "notifier", None)
        if notifier is not None and getattr(notifier, "enabled", False):
            t_fail = int(getattr(notifier, "consecutive_failures", 0))
            if t_fail >= 3:
                msg = f"Telegram 連續發送失敗 {t_fail} 次（{getattr(notifier, 'last_error', '')}）"
                out["telegram"] = (False, msg, msg)
            else:
                out["telegram"] = (True, "", "")
        else:
            out["telegram"] = (True, "", "")

        return out

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                name: {"status": "failing" if st.failing else "ok", "detail": st.detail}
                for name, st in self._states.items()
            }

    def public_summary(self) -> dict[str, Any]:
        """給未登入 /api/health 用的最小摘要（不暴露元件清單、網址或錯誤細節）。"""
        snap = self.snapshot()
        degraded = any(info["status"] != "ok" for info in snap.values())
        return {
            "ok": True,
            "degraded": degraded,
            "pipeline_running": bool(getattr(self.pipeline, "running", False)),
        }
