"""Telegram 警報（規格 2.5）。

- 單張圖：Bot API sendPhoto
- 多張圖（例如闖空門抽 2 張清晰截圖）：Bot API sendMediaGroup 一次傳成相簿
- 送到所有已啟用的群組；沒開照片的群組改送文字
送出放在背景執行緒，網路慢或 Telegram 掛掉都不會卡住分析。
金鑰從 .env 讀 TELEGRAM_BOT_TOKEN；TELEGRAM_CHAT_ID 是第一個啟用的群組。
"""

from __future__ import annotations

import html
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from ..types import format_duration
from .telegram_store import TelegramStore

log = logging.getLogger(__name__)

API_MESSAGE = "https://api.telegram.org/bot{token}/sendMessage"
API_PHOTO = "https://api.telegram.org/bot{token}/sendPhoto"
API_MEDIA_GROUP = "https://api.telegram.org/bot{token}/sendMediaGroup"

_PUNCT_RE = re.compile(r"[，。、！？；：,.!?;:\s]+")


def _short_action(description: str | None, fallback: str) -> str:
    """清理動作文字：移除全形/半形標點與「正在」前綴；若模型仍回長句則改用簡短類別詞。"""
    clean_fallback = _PUNCT_RE.sub("", fallback) or "摸魚"
    if not description:
        return clean_fallback
    text = _PUNCT_RE.sub("", description)
    for prefix in ("正在", "似乎正在", "疑似在", "似乎在", "一直在", "持續"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if not text or len(text) > 10:
        return clean_fallback
    return text


def behavior_message(
    label: str,
    behavior_name: str,
    description: str | None,
    duration: float,
    *,
    cumulative: bool = False,
) -> str:
    """組簡短警報文字（不含全形逗號與句號），例如「劉怡欣叫小明不要再滑手機 已12秒」或「累計已1分鐘」。"""
    what = _short_action(description, behavior_name)
    prefix = "累計已" if cumulative else "已"
    return f"劉怡欣叫{label}不要再{what} {prefix}{format_duration(duration).replace(' ', '')}"


class TelegramNotifier:
    def __init__(
        self,
        enabled: bool,
        token: str | None,
        store: TelegramStore,
        admin_chat_id: str | None = None,
    ):
        self.enabled = enabled and bool(token)
        if enabled and not self.enabled:
            log.warning("Telegram 已啟用，但 .env 缺少 TELEGRAM_BOT_TOKEN，不會送出")
        self.token = token
        self.store = store
        # 系統異常通知只送給獨立設定的 TELEGRAM_ADMIN_CHAT_ID，避免把系統告警送到一般學生群組
        self.admin_chat_id = (admin_chat_id or "").strip() or None
        self._warned_no_admin = False
        self._stat_lock = threading.Lock()
        self.consecutive_failures = 0
        self.last_error: str | None = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="telegram")

    def send_text(self, text: str, *, admin: bool = False) -> None:
        """非同步送出純文字訊息（admin=True 需明確設定 TELEGRAM_ADMIN_CHAT_ID，未設則僅寫 log）。"""
        log.info("文字通知：%s", text)
        if not self.enabled:
            return
        if admin:
            if not self.admin_chat_id:
                if not self._warned_no_admin:
                    log.warning("未設定 TELEGRAM_ADMIN_CHAT_ID，系統異常通知僅寫入紀錄，不送往一般群組")
                    self._warned_no_admin = True
                return
            self._pool.submit(self._post_text, self.admin_chat_id, html.escape(text))
            return
        for group in self.store.groups(enabled_only=True):
            self._pool.submit(self._post_text, group["chat_id"], html.escape(text))

    def send_photo(self, image: np.ndarray, caption: str, *, tag: tuple[str, str] | None = None) -> None:
        """非同步送出單張截圖；未啟用時只寫 log。tag 為 (文字中的稱呼, 換成的 HTML)。"""
        self.send_photos([image], caption, tag=tag)

    def send_photos(self, images: list[np.ndarray], caption: str, *, tag: tuple[str, str] | None = None) -> None:
        """非同步送出截圖到所有已啟用的群組，多張時成組相簿。"""
        if not images:
            return
        log.info("警報（%d 張圖）：%s", len(images), caption)
        if not self.enabled:
            return
        text = html.escape(caption)
        if tag:
            label, mention = tag
            text = text.replace(f"叫{html.escape(label)}不要", f"叫 {mention} 不要", 1)
        jpgs: list[bytes] = []
        for img in images[:10]:
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                jpgs.append(jpg.tobytes())
        for group in self.store.groups(enabled_only=True):
            if not group["photos"] or not jpgs:
                self._pool.submit(self._post_text, group["chat_id"], text)
            elif len(jpgs) == 1:
                self._pool.submit(self._post_single, group["chat_id"], jpgs[0], text)
            else:
                self._pool.submit(self._post_group, group["chat_id"], jpgs, text)

    def _record_result(self, ok: bool, err: str | None = None) -> None:
        with self._stat_lock:
            if ok:
                self.consecutive_failures = 0
                self.last_error = None
            else:
                self.consecutive_failures += 1
                self.last_error = err

    def _post(self, url: str, chat_id: int | str, data: dict, files: dict | None = None, *, retry: bool = True) -> None:
        try:
            resp = requests.post(url.format(token=self.token), data={"chat_id": chat_id, **data}, files=files, timeout=30)
        except requests.RequestException as exc:
            self._record_result(False, type(exc).__name__)
            log.warning("Telegram 送出失敗：%s", type(exc).__name__)
            return
        if resp.ok:
            self._record_result(True)
            return
        try:
            new_id = resp.json().get("parameters", {}).get("migrate_to_chat_id")
        except (ValueError, AttributeError):
            new_id = None
        if new_id and retry:  # 群組升級成超級群組，換新 id 重送
            self.store.migrate(int(chat_id), new_id)
            self._post(url, new_id, data, files, retry=False)
            return
        if resp.status_code == 403 and "group" in resp.text and chat_id != self.admin_chat_id:  # bot 已被移出群組
            self.store.mark_left(int(chat_id))
        self._record_result(False, f"HTTP {resp.status_code}")
        log.warning("Telegram 回應錯誤 %s：%s", resp.status_code, resp.text[:200])

    def _post_text(self, chat_id: int | str, text: str) -> None:
        self._post(API_MESSAGE, chat_id, {"text": text[:4096], "parse_mode": "HTML"})

    def _post_single(self, chat_id: int, jpg: bytes, caption: str) -> None:
        self._post(API_PHOTO, chat_id, {"caption": caption, "parse_mode": "HTML"},
                   {"photo": ("alert.jpg", jpg, "image/jpeg")})

    def _post_group(self, chat_id: int, jpgs: list[bytes], caption: str) -> None:
        media = []
        files = {}
        for i, jpg in enumerate(jpgs):
            item: dict[str, str] = {"type": "photo", "media": f"attach://photo{i}"}
            if i == 0:
                item.update(caption=caption, parse_mode="HTML")
            media.append(item)
            files[f"photo{i}"] = (f"alert_{i + 1}.jpg", jpg, "image/jpeg")
        self._post(API_MEDIA_GROUP, chat_id, {"media": json.dumps(media, ensure_ascii=False)}, files)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
