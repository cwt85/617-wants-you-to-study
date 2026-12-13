"""本機影片檔來源（開發與驗收測試用）。

時間以「影片內的時間」為準：timestamp = 開始播放的時刻 + 影片播放位置。
- realtime=True：照原速播放；處理太慢就往前跳，等同即時來源會丟畫面。
- realtime=False：不睡覺盡快跑，每張都按 target_fps 取樣，結果與機器快慢無關，
  適合拿測試影片驗證門檻。
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from ..types import Frame
from .base import FrameSource


class VideoFileSource(FrameSource):
    def __init__(self, path: str | Path, target_fps: float = 5.0, loop: bool = True, realtime: bool = True):
        super().__init__(target_fps)
        self.path = str(path)
        self.loop = loop
        self.realtime = realtime
        self._cap: cv2.VideoCapture | None = None
        self._video_fps = 30.0
        self._frame_idx = -1          # 目前 cap 解到第幾張（-1 = 還沒開始）
        self._next_sample_t = 0.0     # 下一張要取樣的影片時間（秒）
        self._base_wall = 0.0         # 影片時間 0 對應的真實時間
        self._loop_offset = 0.0       # 循環播放時累計的影片長度，讓 timestamp 持續遞增
        self._done = False

    def start(self) -> None:
        if not Path(self.path).exists():
            raise FileNotFoundError(f"找不到影片檔：{self.path}")
        self._open()
        self._base_wall = time.time()

    def _open(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"無法開啟影片檔：{self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._video_fps = fps if fps and fps > 1 else 30.0
        self._frame_idx = -1
        self._next_sample_t = 0.0

    @property
    def finished(self) -> bool:
        return self._done

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self, timeout: float = 5.0) -> Frame | None:
        if self._done or self._cap is None:
            return None

        if self.realtime:
            # 照真實時間決定要播到哪：至少到下一個取樣點，處理太慢就跳到「現在」
            now_t = time.time() - self._base_wall - self._loop_offset
            if now_t < self._next_sample_t:
                time.sleep(self._next_sample_t - now_t)
                now_t = self._next_sample_t
            target_t = max(self._next_sample_t, now_t)
        else:
            target_t = self._next_sample_t

        target_idx = int(round(target_t * self._video_fps))

        # 用 grab() 快速跳過不需要的畫面（不解碼），只對目標那張 retrieve()
        while self._frame_idx < target_idx:
            if not self._cap.grab():
                return self._handle_end(timeout)
            self._frame_idx += 1
        ok, image = self._cap.retrieve()
        if not ok:
            return self._handle_end(timeout)

        video_t = self._frame_idx / self._video_fps
        self._next_sample_t = video_t + self.interval
        return Frame(image=image, timestamp=self._base_wall + self._loop_offset + video_t)

    def _handle_end(self, timeout: float) -> Frame | None:
        """影片播完：循環就從頭開始，否則標記結束。"""
        if not self.loop:
            self._done = True
            return None
        self._loop_offset += max(self._frame_idx, 0) / self._video_fps + self.interval
        self._open()
        return self.read(timeout)
