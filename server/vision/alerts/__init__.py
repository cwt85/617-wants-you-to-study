"""Telegram 警報（規格 2.5）。

- 單張圖：Bot API sendPhoto
- 多張圖（例如闖空門抽 2 張清晰截圖）：Bot API sendMediaGroup 一次傳成相簿
送出放在背景執行緒，網路慢或 Telegram 掛掉都不會卡住分析。
金鑰從 .env 讀：TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID。
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from ..types import format_duration

log = logging.getLogger(__name__)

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


def behavior_message(label: str, behavior_name: str, description: str | None, duration: float) -> str:
    """組簡短警報文字（不含全形逗號與句號），例如「劉怡欣叫小明不要再滑手機 已 12 秒」。"""
    what = _short_action(description, behavior_name)
    return f"劉怡欣叫{label}不要再{what} 已{format_duration(duration).replace(' ', '')}"


class TelegramNotifier:
    def __init__(self, enabled: bool, token: str | None, chat_id: str | None):
        self.enabled = enabled and bool(token) and bool(chat_id)
        if enabled and not self.enabled:
            log.warning("Telegram 已啟用，但 .env 缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，不會送出")
        self.token = token
        self.chat_id = chat_id
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="telegram")

    def send_photo(self, image: np.ndarray, caption: str) -> None:
        """非同步送出單張截圖；未啟用時只寫 log。"""
        log.info("警報：%s", caption)
        if not self.enabled:
            return
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        self._pool.submit(self._post_single, jpg.tobytes(), caption)

    def send_photos(self, images: list[np.ndarray], caption: str) -> None:
        """非同步送出多張截圖（成組相簿）；只有 1 張時自動退回 send_photo。"""
        if not images:
            return
        if len(images) == 1:
            self.send_photo(images[0], caption)
            return
        log.info("警報（%d 張圖）：%s", len(images), caption)
        if not self.enabled:
            return
        jpgs: list[bytes] = []
        for img in images[:10]:
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                jpgs.append(jpg.tobytes())
        if not jpgs:
            return
        if len(jpgs) == 1:
            self._pool.submit(self._post_single, jpgs[0], caption)
        else:
            self._pool.submit(self._post_group, jpgs, caption)

    def _post_single(self, jpg: bytes, caption: str) -> None:
        try:
            resp = requests.post(
                API_PHOTO.format(token=self.token),
                data={"chat_id": self.chat_id, "caption": caption[:1024]},
                files={"photo": ("alert.jpg", jpg, "image/jpeg")},
                timeout=30,
            )
            if not resp.ok:
                log.warning("Telegram 回應錯誤 %s：%s", resp.status_code, resp.text[:200])
        except requests.RequestException as exc:
            log.warning("Telegram 送出失敗：%s", type(exc).__name__)

    def _post_group(self, jpgs: list[bytes], caption: str) -> None:
        media = []
        files = {}
        for i, jpg in enumerate(jpgs):
            key = f"photo{i}"
            item: dict[str, str] = {"type": "photo", "media": f"attach://{key}"}
            if i == 0:
                item["caption"] = caption[:1024]
            media.append(item)
            files[key] = (f"alert_{i + 1}.jpg", jpg, "image/jpeg")
        try:
            resp = requests.post(
                API_MEDIA_GROUP.format(token=self.token),
                data={"chat_id": self.chat_id, "media": json.dumps(media, ensure_ascii=False)},
                files=files,
                timeout=30,
            )
            if not resp.ok:
                log.warning("Telegram 相簿回應錯誤 %s：%s", resp.status_code, resp.text[:200])
        except requests.RequestException as exc:
            log.warning("Telegram 相簿送出失敗：%s", type(exc).__name__)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
