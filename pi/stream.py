#!/usr/bin/env python3
"""樹莓派端：把 CSI 鏡頭輸出成 MJPEG 串流。

只用 Python 標準函式庫 + 系統內建的 rpicam-vid，不需要安裝任何套件。

    GET /stream.mjpg   MJPEG 串流（multipart/x-mixed-replace）
    GET /snapshot.jpg  單張 JPEG
    GET /health        狀態（JSON）

原理：
- rpicam-vid --codec mjpeg -o - 會把一張張 JPEG 直接寫到 stdout。
- 我們從 stdout 讀位元組，靠 JPEG 開頭 FF D8、結尾 FF D9 切出每一張，只保留最新一張。
- 每個連進來的 HTTP 用戶端各自一條執行緒，有新的一張就送出去。
- 鏡頭「有人看才開」：沒有用戶端超過 idle 秒就關掉 rpicam-vid，
  因為這台 Pi 與門禁共用，記憶體與 CPU 都很有限。

用法：
    python3 stream.py --host <tailscale-ip> --port 8081
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("pi-stream")

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"
BOUNDARY = "frame"


class Camera:
    """管理 rpicam-vid 子行程，並保存最新一張 JPEG。"""

    def __init__(self, command: list[str], idle_seconds: float = 10.0):
        self.command = command
        self.idle_seconds = idle_seconds
        self._cond = threading.Condition()
        self._frame: bytes | None = None
        self._seq = 0
        self._clients = 0
        self._last_wanted = 0.0
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.restarts = 0
        threading.Thread(target=self._supervisor, daemon=True, name="supervisor").start()

    # ---------- 用戶端登記：有人在看才開鏡頭 ----------
    def acquire(self) -> None:
        with self._lock:
            self._clients += 1
            self._last_wanted = time.time()
        self._ensure_running()

    def release(self) -> None:
        with self._lock:
            self._clients -= 1
            self._last_wanted = time.time()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_running(self) -> None:
        with self._lock:
            if self.running:
                return
            log.info("啟動鏡頭：%s", shlex.join(self.command))
            self._proc = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
            threading.Thread(target=self._reader, args=(self._proc,), daemon=True, name="reader").start()

    def _stop(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                log.info("沒有用戶端，關閉鏡頭")
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
            self._frame = None

    def _supervisor(self) -> None:
        """每秒檢查：沒人看太久就關；有人看但行程掛了就重開（鏡頭排線鬆了之類）。"""
        while True:
            time.sleep(1)
            with self._lock:
                idle = self._clients <= 0 and time.time() - self._last_wanted > self.idle_seconds
                dead = self._proc is not None and self._proc.poll() is not None
                wanted = self._clients > 0
            if idle and self._proc is not None:
                self._stop()
            elif dead and wanted:
                self.restarts += 1
                log.warning("rpicam-vid 結束了，3 秒後重啟")
                time.sleep(3)
                with self._lock:
                    self._proc = None
                self._ensure_running()

    def _reader(self, proc: subprocess.Popen) -> None:
        """從 stdout 切出 JPEG。"""
        buf = bytearray()
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                start = buf.find(SOI)
                if start < 0:
                    del buf[:-1]
                    break
                end = buf.find(EOI, start + 2)
                if end < 0:
                    del buf[:start]
                    break
                frame = bytes(buf[start : end + 2])
                del buf[: end + 2]
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._cond.notify_all()
            if len(buf) > 4 * 1024 * 1024:  # 防呆：資料異常時別把記憶體吃光
                buf.clear()

    def wait_frame(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        """等比 last_seq 新的一張；逾時回傳目前那張（可能是 None）。"""
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._frame


def make_handler(camera: Camera):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pi-stream/1.0"

        def log_message(self, fmt, *args):  # 改用 logging，systemd journal 看得到
            log.info("%s %s", self.address_string(), fmt % args)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/stream.mjpg":
                self._stream()
            elif path == "/snapshot.jpg":
                self._snapshot()
            elif path == "/health":
                body = json.dumps({"camera_running": camera.running, "restarts": camera.restarts}).encode()
                self._send(200, "application/json", body)
            else:
                self._send(404, "text/plain; charset=utf-8", "not found".encode())

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _snapshot(self) -> None:
            camera.acquire()
            try:
                deadline = time.time() + 8  # 鏡頭剛開需要一兩秒暖機
                seq, frame = 0, None
                while frame is None and time.time() < deadline:
                    seq, frame = camera.wait_frame(seq, timeout=1)
            finally:
                camera.release()
            if frame is None:
                self._send(503, "text/plain; charset=utf-8", "camera not ready".encode())
            else:
                self._send(200, "image/jpeg", frame)

        def _stream(self) -> None:
            camera.acquire()
            try:
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = 0
                while True:
                    seq, frame = camera.wait_frame(seq, timeout=5)
                    if frame is None:
                        continue
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n".encode()
                    )
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except ConnectionError:  # BrokenPipe／Reset／Aborted 都是它的子類別
                pass  # 用戶端斷線是正常的
            finally:
                camera.release()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="MJPEG 串流伺服器（rpicam-vid）")
    parser.add_argument("--host", required=True, help="綁定位址（Tailscale IP）")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--width", type=int, default=1296)
    parser.add_argument("--height", type=int, default=972)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--quality", type=int, default=80, help="JPEG 品質 1~100")
    parser.add_argument("--idle", type=float, default=10, help="沒有用戶端幾秒後關閉鏡頭")
    parser.add_argument("--command", help="自訂擷取指令（必須把 MJPEG 寫到 stdout），測試用")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command:
        command = shlex.split(args.command)
    else:
        command = [
            "rpicam-vid", "-t", "0", "-n",          # 不限時間、不開預覽視窗
            "--codec", "mjpeg", "-o", "-",          # MJPEG 寫到 stdout
            "--flush",                              # 每張立刻送出，否則結尾會留在緩衝區等下一張
            "--width", str(args.width), "--height", str(args.height),
            "--framerate", str(args.fps), "-q", str(args.quality),
        ]
    camera = Camera(command, idle_seconds=args.idle)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(camera))
    server.daemon_threads = True
    log.info("串流伺服器啟動於 %s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
