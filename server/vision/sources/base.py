"""影像來源的共用介面。

所有來源（影片檔、webcam、Pi 串流）都實作 FrameSource，
分析主程式只呼叫 read()，不需要知道畫面從哪裡來，所以開發時不需要 Pi。

取樣規則（第一原理：「累計時間照實際經過的時間算」）：
- 每張 Frame 都帶 timestamp，行為計時只看 timestamp 差，不看處理了幾張。
- 處理太慢時，即時來源直接拿「最新」一張（中間的丟掉），所以分析張數會自動降低，
  但時間不會漏算。
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod

from ..types import Frame


class FrameSource(ABC):
    def __init__(self, target_fps: float = 5.0):
        self.target_fps = max(0.1, float(target_fps))

    @property
    def interval(self) -> float:
        """兩張分析畫面之間的最短間隔（秒）。"""
        return 1.0 / self.target_fps

    def start(self) -> None:  # noqa: B027 - 子類別需要時才覆寫
        """開始取像（開檔、開背景執行緒等）。"""

    @abstractmethod
    def read(self, timeout: float = 5.0) -> Frame | None:
        """取得下一張要分析的畫面；逾時或來源結束回傳 None。"""

    def peek_newer(self, ts: float, timeout: float = 0.0) -> Frame | None:
        """取得比 ts 更新的最新一張，不影響 read() 的進度；不支援或逾時回傳 None。"""
        return None

    def stop(self) -> None:  # noqa: B027
        """釋放資源。"""

    @property
    def finished(self) -> bool:
        """來源是否已經永久結束（例如影片播完且不循環）。"""
        return False


class LatestFrameSource(FrameSource):
    """即時來源的共用骨架：背景執行緒不停抓畫面，只保留最新一張。

    子類別只要實作 _grab_loop()，抓到畫面就呼叫 self._publish(image)。
    """

    def __init__(self, target_fps: float = 5.0):
        super().__init__(target_fps)
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._seq = 0          # 每發布一張 +1，用來判斷有沒有新畫面
        self._read_seq = 0     # read() 上次回傳的那張的序號
        self._last_read_ts = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, name=type(self).__name__, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3)

    def _publish(self, image) -> None:
        with self._cond:
            self._latest = Frame(image=image, timestamp=time.time())
            self._seq += 1
            self._cond.notify_all()

    @abstractmethod
    def _grab_loop(self) -> None: ...

    def peek_newer(self, ts: float, timeout: float = 0.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: not self._running or (self._latest and self._latest.timestamp > ts), timeout)
            return self._latest if self._latest and self._latest.timestamp > ts else None

    def read(self, timeout: float = 5.0) -> Frame | None:
        # 1) 控制分析頻率：距離上一張不足 interval 就先等
        wait = self._last_read_ts + self.interval - time.time()
        if wait > 0:
            time.sleep(wait)
        # 2) 等到有「比上次更新」的畫面
        deadline = time.time() + timeout
        with self._cond:
            while self._running and self._seq == self._read_seq:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._latest is None or self._seq == self._read_seq:
                return None
            self._read_seq = self._seq
            self._last_read_ts = time.time()
            return self._latest
