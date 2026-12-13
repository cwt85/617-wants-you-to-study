"""Telegram 警報（規格 2.5）。

用 Bot API 的 sendPhoto 送「截圖 + 說明文字」。
送出放在背景執行緒，網路慢或 Telegram 掛掉都不會卡住分析。
金鑰從 .env 讀：TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID。
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from ..types import format_duration

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/sendPhoto"


def behavior_message(label: str, behavior_name: str, description: str | None, duration: float) -> str:
    """組警報文字，例如「#3 靠在椅背上用手機看影片，已 3 分鐘」。

    有多模態描述就用描述（規格範例），沒有就用行為名稱。
    """
    what = description or behavior_name
    return f"{label} {what}，已 {format_duration(duration)}"


class TelegramNotifier:
    def __init__(self, enabled: bool, token: str | None, chat_id: str | None):
        self.enabled = enabled and bool(token) and bool(chat_id)
        if enabled and not self.enabled:
            log.warning("Telegram 已啟用，但 .env 缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，不會送出")
        self.token = token
        self.chat_id = chat_id
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="telegram")

    def send_photo(self, image: np.ndarray, caption: str) -> None:
        """非同步送出；未啟用時只寫 log（方便開發時看到警報內容）。"""
        log.info("警報：%s", caption)
        if not self.enabled:
            return
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        self._pool.submit(self._post, jpg.tobytes(), caption)

    def _post(self, jpg: bytes, caption: str) -> None:
        try:
            resp = requests.post(
                API.format(token=self.token),
                data={"chat_id": self.chat_id, "caption": caption[:1024]},  # Telegram caption 上限 1024 字
                files={"photo": ("alert.jpg", jpg, "image/jpeg")},
                timeout=30,
            )
            if not resp.ok:
                log.warning("Telegram 回應錯誤 %s：%s", resp.status_code, resp.text[:200])
        except requests.RequestException as exc:
            # 錯誤訊息可能含網址（裡面有 token），只記錄類型
            log.warning("Telegram 送出失敗：%s", type(exc).__name__)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
