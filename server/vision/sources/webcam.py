"""本機 webcam 來源（開發用）。"""

from __future__ import annotations

import logging
import time

import cv2

from .base import LatestFrameSource

log = logging.getLogger(__name__)


class WebcamSource(LatestFrameSource):
    def __init__(self, device: int = 0, target_fps: float = 5.0):
        super().__init__(target_fps)
        self.device = int(device)

    def _grab_loop(self) -> None:
        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            log.error("無法開啟 webcam %s", self.device)
            self._running = False
            return
        try:
            while self._running:
                ok, image = cap.read()  # 持續讀取，避免驅動程式緩衝區堆積舊畫面
                if not ok:
                    time.sleep(0.1)
                    continue
                self._publish(image)
        finally:
            cap.release()
