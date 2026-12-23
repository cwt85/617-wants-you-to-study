"""樹莓派 MJPEG 串流來源（GET /stream.mjpg）。

MJPEG 串流 = 一張接一張的 JPEG，用 multipart/x-mixed-replace 包起來。
這裡不解析 multipart 標頭，而是直接在位元組流裡找 JPEG 的開頭（FF D8）與結尾（FF D9），
這樣對 boundary 格式不挑剔，也比較好處理斷線。
斷線時每 reconnect_seconds 秒重連一次（規格 3.3）。
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np
import requests
from urllib3.exceptions import HTTPError

from .base import LatestFrameSource
from ..types import Frame

log = logging.getLogger(__name__)

SOI = b"\xff\xd8"  # JPEG Start Of Image
EOI = b"\xff\xd9"  # JPEG End Of Image
MAX_BUFFER = 8 * 1024 * 1024  # 緩衝區上限，防止收到壞資料時記憶體無限成長


def extract_jpegs(buffer: bytearray) -> list[bytes]:
    """從緩衝區切出所有完整的 JPEG，並把用掉的位元組從 buffer 移除。"""
    frames: list[bytes] = []
    while True:
        start = buffer.find(SOI)
        if start < 0:
            # 沒有開頭標記：只留最後 1 個位元組（可能是被切一半的 FF）
            del buffer[:-1]
            break
        end = buffer.find(EOI, start + 2)
        if end < 0:
            del buffer[:start]  # 丟掉開頭標記之前的雜訊，等更多資料
            break
        frames.append(bytes(buffer[start : end + 2]))
        del buffer[: end + 2]
    return frames


class MjpegSource(LatestFrameSource):
    def __init__(self, url: str, target_fps: float = 5.0, reconnect_seconds: float = 5.0):
        super().__init__(target_fps)
        self.url = url
        self.reconnect_seconds = reconnect_seconds
        self.connected = False
        self._latest_jpg: bytes | None = None
        self._latest_jpg_ts: float = 0.0

    def _publish_jpg(self, jpg: bytes) -> None:
        with self._cond:
            self._latest_jpg = jpg
            self._latest_jpg_ts = time.time()
            self._seq += 1
            self._cond.notify_all()

    def read(self, timeout: float = 5.0) -> Frame | None:
        """延遲解碼：背景只存最新原始 JPEG bytes，主迴圈真的取用時才做 cv2.imdecode，省掉被丟棄幀的解碼 CPU。"""
        wait = self._last_read_ts + self.interval - time.time()
        if wait > 0:
            time.sleep(wait)
        deadline = time.time() + timeout
        while True:
            with self._cond:
                while self._running and self._seq == self._read_seq:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                if self._latest_jpg is None or self._seq == self._read_seq:
                    return None
                self._read_seq = self._seq
                jpg = self._latest_jpg
                ts = self._latest_jpg_ts
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self._last_read_ts = time.time()
                return Frame(image=image, timestamp=ts)
            if time.time() >= deadline:
                return None

    def peek_newer(self, ts: float, timeout: float = 0.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: not self._running or self._latest_jpg_ts > ts, timeout)
            if self._latest_jpg is None or self._latest_jpg_ts <= ts:
                return None
            jpg, jpg_ts = self._latest_jpg, self._latest_jpg_ts
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return None if image is None else Frame(image=image, timestamp=jpg_ts)

    def _grab_loop(self) -> None:
        while self._running:
            try:
                with requests.get(self.url, stream=True, timeout=(5, 10)) as resp:
                    resp.raise_for_status()
                    self.connected = True
                    log.info("已連上串流")
                    buffer = bytearray()
                    # read1 有多少拿多少；iter_content 會等湊滿一塊，每張的結尾要等下一張才拿得到
                    while chunk := resp.raw.read1(65536):
                        if not self._running:
                            return
                        buffer.extend(chunk)
                        frames = extract_jpegs(buffer)
                        if frames:
                            self._publish_jpg(frames[-1])
                        if len(buffer) > MAX_BUFFER:
                            buffer.clear()
            except (requests.RequestException, HTTPError, OSError) as exc:
                log.warning("串流連線失敗：%s", exc)
            self.connected = False
            if self._running:
                time.sleep(self.reconnect_seconds)
