"""門禁 HTTP API 用戶端（規格 3.3）。

提供兩種模式：
1. 唯讀刷卡查詢（推薦，不需要管理員密碼）：
   使用 .env 的 DOOR_READONLY_TOKEN，以 Authorization: Bearer 呼叫
   GET /api/door/recent-unlocks?seconds=120，取得 door_unlocked（是否常開）與開門時間戳。
2. 管理員模式（僅供選配或後續自動開門）：
   POST /login 取得 admin_token cookie，呼叫 /admin/logs、/admin/door/events 或 /admin/door/unlock。
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)

TOKEN_TTL = 8 * 3600 - 300  # 提早 5 分鐘重新登入，避免剛好過期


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
    def __init__(
        self,
        base_url: str,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 10,
        readonly_token: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.readonly_token = (readonly_token or "").strip() or None
        self.timeout = timeout
        self._session = requests.Session()
        self._logged_in_at = 0.0
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        valid_url = bool(self.base_url and not self.base_url.startswith("http://<"))
        has_auth = bool(self.readonly_token or (self.username and self.password))
        return valid_url and has_auth

    def _login(self) -> None:
        if not self.username or not self.password:
            raise RuntimeError(".env 缺少 DOOR_ADMIN_USERNAME 或 DOOR_ADMIN_PASSWORD")
        self._session.cookies.clear()
        resp = self._session.post(
            f"{self.base_url}/login",
            data={"username": self.username, "password": self.password},
            timeout=self.timeout,
            allow_redirects=False,  # 登入成功常回 302，cookie 在這個回應裡
        )
        if "admin_token" not in self._session.cookies:
            raise RuntimeError(f"門禁登入失敗（HTTP {resp.status_code}）")
        self._logged_in_at = time.time()

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        with self._lock:
            for attempt in range(2):
                if attempt == 1 or time.time() - self._logged_in_at > TOKEN_TTL:
                    self._login()
                resp = self._session.request(method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs)
                if resp.status_code in (401, 403):
                    self._logged_in_at = 0.0
                    continue
                return resp
            return resp  # type: ignore[possibly-undefined]

    def recent_unlock_status(self, seconds: int = 120) -> tuple[bool, list[float]]:
        """唯讀查詢門禁是否處於常開模式，以及最近開門／刷卡的 Unix 時間戳。

        優先走獨立唯讀端點 GET /api/door/recent-unlocks（使用 DOOR_READONLY_TOKEN）；
        若未設定唯讀 token 且有管理員帳密，則退回舊版 /admin/logs 與 /admin/door/events。
        """
        if self.readonly_token:
            resp = requests.get(
                f"{self.base_url}/api/door/recent-unlocks",
                params={"seconds": seconds},
                headers={"Authorization": f"Bearer {self.readonly_token}"},
                timeout=self.timeout,
            )
            if not resp.ok:
                log.warning("查詢門禁唯讀開門介面失敗：HTTP %s", resp.status_code)
                return False, []
            payload = resp.json()
            door_unlocked = bool(payload.get("door_unlocked", False))
            timestamps = [
                ts
                for row in payload.get("unlocks", [])
                if (ts := _parse_ts(row.get("at"))) is not None
            ]
            return door_unlocked, sorted(timestamps)

        return False, self.recent_swipes()

    def recent_swipes(self, limit: int = 50) -> list[float]:
        """管理員介面相容：查詢最近刷卡（/admin/logs）與遠端開門（/admin/door/events）時間。"""
        timestamps: list[float] = []

        resp = self._request("GET", "/admin/logs", params={"limit": limit})
        if resp.ok:
            for row in resp.json():
                if row.get("action") in ("entry", "unlock", None):
                    ts = _parse_ts(row.get("timestamp"))
                    if ts is not None:
                        timestamps.append(ts)
        else:
            log.warning("查詢門禁刷卡紀錄失敗：HTTP %s", resp.status_code)

        ev_resp = self._request("GET", "/admin/door/events", params={"limit": min(limit, 30)})
        if ev_resp.ok:
            for row in ev_resp.json():
                if row.get("action") == "remote_unlock" and row.get("result") == "accepted":
                    ts = _parse_ts(row.get("created_at"))
                    if ts is not None:
                        timestamps.append(ts)

        return sorted(timestamps)

    def unlock(self) -> bool:
        """開門；成功回傳 True。cookie 失效（401/403）時重新登入再試一次。"""
        resp = self._request("POST", "/admin/door/unlock")
        if resp.ok:
            log.info("已呼叫門禁開門")
            return True
        log.warning("門禁開門失敗：HTTP %s", resp.status_code)
        return False
