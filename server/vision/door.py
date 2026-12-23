"""門禁 HTTP API 用戶端（規格 3.3）。

以門禁的監視系統帳號（.env 的 DOOR_MONITOR_USERNAME 與 DOOR_MONITOR_SECRET）換取短效 token，
查詢最近的開鎖時間與門是否常開。這個帳號查不到姓名、學號與卡號。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)

TOKEN_RENEW_MARGIN = 60.0   # 提早這麼多秒換 token，避免剛好過期
LOGIN_RETRY_SECONDS = 60.0  # 換 token 失敗後隔這麼久再試，避免撞到門禁的登入次數限制


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class DoorClient:
    """不可同時由多個執行緒呼叫，由 DoorApiSwipeSource 負責排隊。"""

    def __init__(self, base_url: str, username: str | None = None, secret: str | None = None, timeout: float = 5):
        self.base_url = base_url.strip().rstrip("/")
        self.username = (username or "").strip()
        self._secret = (secret or "").strip()
        self.timeout = timeout
        self._token: str | None = None
        self._token_until = 0.0
        self._login_after = 0.0
        self._login_error = ""

    @property
    def configured(self) -> bool:
        valid_url = bool(self.base_url and not self.base_url.startswith("http://<"))
        return valid_url and bool(self.username and self._secret)

    def _login(self) -> str:
        now = time.monotonic()
        if now < self._login_after:
            raise RuntimeError(self._login_error)
        self._token = None
        self._login_after = now + LOGIN_RETRY_SECONDS
        self._login_error = "門禁登入失敗：連線異常"
        resp = requests.post(
            f"{self.base_url}/auth/token",
            data={"username": self.username, "password": self._secret},
            timeout=self.timeout,
            allow_redirects=False,
        )
        if resp.status_code != 200:
            self._login_error = f"門禁登入失敗：HTTP {resp.status_code}"
            raise RuntimeError(self._login_error)
        payload = resp.json()
        self._token = payload["access_token"]
        self._token_until = now + float(payload.get("expires_in", 3600)) - TOKEN_RENEW_MARGIN
        self._login_after = 0.0
        return self._token

    def recent_unlock_status(self, seconds: int = 120) -> tuple[bool, list[float]]:
        """回傳門是否常開，以及最近 seconds 秒內刷卡與遠端開鎖的 Unix 時間。"""
        for attempt in range(2):
            token = self._token if time.monotonic() < self._token_until else None
            resp = requests.get(
                f"{self.base_url}/api/door/recent-unlocks",
                params={"seconds": seconds},
                headers={"Authorization": f"Bearer {token or self._login()}"},
                timeout=self.timeout,
                allow_redirects=False,
            )
            if resp.status_code != 401 or attempt:
                break
            self._token = None  # token 提早失效，例如門禁更換金鑰
        if resp.status_code != 200:
            raise RuntimeError(f"查詢門禁開鎖時間失敗：HTTP {resp.status_code}")
        payload = resp.json()
        times = (_parse_ts(row.get("at")) for row in payload["unlocks"])
        return bool(payload["door_unlocked"]), sorted(t for t in times if t is not None)
