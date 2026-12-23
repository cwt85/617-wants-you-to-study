"""門禁 HTTP API 用戶端（規格 3.3）。

以門禁的監視系統帳號（.env 的 DOOR_MONITOR_USERNAME 與 DOOR_MONITOR_SECRET）換取短效 token，
查詢最近的開鎖時間與門是否常開，回報鏡頭看到的進出方向，門禁允許時也能遠端開門。這個帳號查不到姓名、學號與卡號。
"""

from __future__ import annotations

import logging
import threading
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
    def __init__(self, base_url: str, username: str | None = None, secret: str | None = None, timeout: float = 5):
        self.base_url = base_url.strip().rstrip("/")
        self.username = (username or "").strip()
        self._secret = (secret or "").strip()
        self.timeout = timeout
        self._token: str | None = None
        self._token_until = 0.0
        self._login_after = 0.0
        self._login_error = ""
        self._login_lock = threading.Lock()  # 查詢與開門可能在不同執行緒

    @property
    def configured(self) -> bool:
        valid_url = bool(self.base_url and not self.base_url.startswith("http://<"))
        return valid_url and bool(self.username and self._secret)

    def _get_token(self) -> str:
        with self._login_lock:
            if self._token and time.monotonic() < self._token_until:
                return self._token
            return self._login()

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

    def _request(self, method, path: str, **kwargs) -> requests.Response:
        for attempt in range(2):
            token = self._get_token()
            resp = method(
                f"{self.base_url}{path}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=self.timeout,
                allow_redirects=False,
                **kwargs,
            )
            if resp.status_code != 401 or attempt:
                break
            with self._login_lock:
                if self._token == token:
                    self._token = None  # token 提早失效，例如門禁更換金鑰
        return resp

    def unlock(self, reason: str = "") -> None:
        """請門禁遠端開門；門禁沒有接受時拋出 RuntimeError。"""
        resp = self._request(requests.post, "/api/door/unlock", data={"reason": reason[:100]})
        if resp.status_code == 403:
            raise RuntimeError("門禁沒有開放這個帳號開門：HTTP 403")
        if resp.status_code != 200:
            raise RuntimeError(f"門禁開門失敗：HTTP {resp.status_code}")

    def recent_unlock_status(self, seconds: int = 120) -> tuple[bool, list[float]]:
        """回傳門是否常開，以及最近 seconds 秒內刷卡與遠端開鎖的 Unix 時間。"""
        payload = self._recent_unlocks(seconds)
        times = (_parse_ts(row.get("at")) for row in payload["unlocks"])
        return bool(payload["door_unlocked"]), sorted(t for t in times if t is not None)

    def recent_swipes(self, seconds: int = 120) -> list[tuple[int, float]]:
        """最近 seconds 秒內刷卡的紀錄編號與 Unix 時間，不含遠端開鎖。"""
        rows = ((row.get("id"), _parse_ts(row.get("at"))) for row in self._recent_unlocks(seconds)["unlocks"])
        return [(i, t) for i, t in rows if i is not None and t is not None]

    def report_direction(self, swipe_id: int, direction: str) -> None:
        """回報一筆刷卡的實際方向（entry 或 exit），門禁會重算同一人之後的推斷。"""
        resp = self._request(requests.put, f"/api/door/unlocks/{swipe_id}/direction", data={"direction": direction})
        if resp.status_code != 200:
            raise RuntimeError(f"門禁沒有接受方向：HTTP {resp.status_code}")

    def _recent_unlocks(self, seconds: int) -> dict:
        resp = self._request(requests.get, "/api/door/recent-unlocks", params={"seconds": seconds})
        if resp.status_code != 200:
            raise RuntimeError(f"查詢門禁開鎖時間失敗：HTTP {resp.status_code}")
        return resp.json()
