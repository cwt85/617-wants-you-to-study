"""門禁 HTTP API 用戶端（規格 3.3）。

流程：POST /login（表單 username、password）拿到 admin_token cookie，
再 POST /admin/door/unlock 開門。cookie 有效 8 小時，過期（或被拒絕）就重新登入。
帳密從 .env 讀：DOOR_ADMIN_USERNAME、DOOR_ADMIN_PASSWORD。

第一版只提供 API 呼叫能力（網頁有手動開門按鈕）；「成員靠近門口自動開門」屬於後續階段。
"""

from __future__ import annotations

import logging
import threading
import time

import requests

log = logging.getLogger(__name__)

TOKEN_TTL = 8 * 3600 - 300  # 提早 5 分鐘重新登入，避免剛好過期


class DoorClient:
    def __init__(self, base_url: str, username: str | None, password: str | None, timeout: float = 10):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = timeout
        self._session = requests.Session()
        self._logged_in_at = 0.0
        self._lock = threading.Lock()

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

    def unlock(self) -> bool:
        """開門；成功回傳 True。cookie 失效（401/403）時重新登入再試一次。"""
        with self._lock:
            for attempt in range(2):
                if attempt == 1 or time.time() - self._logged_in_at > TOKEN_TTL:
                    self._login()
                resp = self._session.post(f"{self.base_url}/admin/door/unlock", timeout=self.timeout)
                if resp.status_code in (401, 403):
                    self._logged_in_at = 0.0
                    continue
                if resp.ok:
                    log.info("已呼叫門禁開門")
                    return True
                log.warning("門禁開門失敗：HTTP %s", resp.status_code)
                return False
            return False
