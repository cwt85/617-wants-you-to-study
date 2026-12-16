"""門禁 HTTP API 用戶端（規格 3.3）。

流程：POST /login（表單 username、password）拿到 admin_token cookie：
- 查詢刷卡與遠端開門紀錄：GET /admin/logs、GET /admin/door/events（唯讀，給闖空門比對用）
- 遠端開門：POST /admin/door/unlock（給後續階段自動開門用）

cookie 有效 8 小時，過期（或被拒絕）就重新登入。
帳密從 .env 讀：DOOR_ADMIN_USERNAME、DOOR_ADMIN_PASSWORD。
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
    def __init__(self, base_url: str, username: str | None, password: str | None, timeout: float = 10):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = timeout
        self._session = requests.Session()
        self._logged_in_at = 0.0
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self.base_url and not self.base_url.startswith("http://<") and self.username and self.password)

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

    def recent_swipes(self, limit: int = 50) -> list[float]:
        """唯讀查詢最近刷卡（/admin/logs）與遠端開門（/admin/door/events）的 Unix 時間清單。"""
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
