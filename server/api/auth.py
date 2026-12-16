"""網頁登入：單一密碼（.env 的 WEB_PASSWORD），登入後發簽章過的 cookie。

- cookie 內容是「簽發時間.簽章」，簽章金鑰由密碼推導，改密碼後舊的登入全部失效。
- 除了登入相關端點與前端靜態檔，其餘 /api/* 與 API 文件都要登入。
- 同一個來源 IP 在 10 分鐘內輸錯 10 次，暫停登入 10 分鐘。
"""

from __future__ import annotations

import hashlib
import hmac
import threading
import time

from fastapi import Request
from fastapi.responses import JSONResponse

COOKIE = "moli_session"
SESSION_TTL = 30 * 24 * 3600
FAIL_WINDOW = 600
FAIL_LIMIT = 10

PUBLIC_API = {"/api/login", "/api/logout", "/api/session", "/api/health"}
PROTECTED_PREFIXES = ("/api/", "/docs", "/redoc", "/openapi.json")


class Auth:
    def __init__(self, password: str):
        if not password:
            raise RuntimeError(".env 缺少 WEB_PASSWORD，網頁需要登入密碼")
        self._password = password
        self._key = hashlib.sha256(f"moli-session:{password}".encode()).digest()
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    # ---------- cookie ----------
    def issue(self, now: float | None = None) -> str:
        issued = str(int(now if now is not None else time.time()))
        return f"{issued}.{self._sign(issued)}"

    def verify(self, token: str | None, now: float | None = None) -> bool:
        if not token or "." not in token:
            return False
        issued, sig = token.split(".", 1)
        if not issued.isdigit() or not hmac.compare_digest(sig, self._sign(issued)):
            return False
        now = now if now is not None else time.time()
        return 0 <= now - int(issued) < SESSION_TTL

    def _sign(self, issued: str) -> str:
        return hmac.new(self._key, issued.encode(), hashlib.sha256).hexdigest()

    # ---------- 密碼與錯誤次數 ----------
    def locked(self, ip: str, now: float | None = None) -> bool:
        now = now if now is not None else time.time()
        with self._lock:
            recent = [t for t in self._fails.get(ip, []) if now - t < FAIL_WINDOW]
            self._fails[ip] = recent
            return len(recent) >= FAIL_LIMIT

    def check_password(self, ip: str, password: str, now: float | None = None) -> bool:
        if hmac.compare_digest(password.encode(), self._password.encode()):
            with self._lock:
                self._fails.pop(ip, None)
            return True
        with self._lock:
            self._fails.setdefault(ip, []).append(now if now is not None else time.time())
        return False

    # ---------- middleware ----------
    def is_authenticated(self, request: Request) -> bool:
        return self.verify(request.cookies.get(COOKIE))

    async def middleware(self, request: Request, call_next):
        path = request.url.path
        if path.startswith(PROTECTED_PREFIXES) and path not in PUBLIC_API and not self.is_authenticated(request):
            return JSONResponse({"detail": "請先登入"}, status_code=401)
        return await call_next(request)
