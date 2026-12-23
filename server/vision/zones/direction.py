"""把鏡頭看到的進出方向回報給門禁。

門禁只有一台讀卡機，方向是照上一次刷卡交替猜的，漏刷一次後會一路相反。
每次開門結案後，把這次開門用到的刷卡回報成鏡頭看到的方向；有人進也有人出時分不清是誰，不回報。
"""

from __future__ import annotations

import logging
import threading
import time

from .passages import Passage

log = logging.getLogger(__name__)

LABELS = {"in": ("entry", "進入"), "out": ("exit", "離開")}


class DirectionReporter:
    SWIPE_BEFORE_OPEN = 10.0   # 刷卡到推開門的時間上限
    CLOCK_TOLERANCE = 1.0      # 門禁與本機的時鐘誤差
    LOOKBACK_SECONDS = 600     # 門禁只開放改最近 10 分鐘的刷卡
    ATTEMPTS = 3
    RETRY_SECONDS = 20.0

    def __init__(self) -> None:
        self._claimed_until = float("-inf")  # 這個時間以前的刷卡屬於先前的開門

    def window(self, p: Passage) -> tuple[str, float, float] | None:
        """這次開門的方向與所屬刷卡的時間範圍；方向不明確時回傳 None。每筆開門依序呼叫一次。"""
        last = max((e.timestamp for e in p.events), default=p.closed_at or p.last_open)
        start = max(p.opened_at - self.SWIPE_BEFORE_OPEN, self._claimed_until)
        self._claimed_until = max(self._claimed_until, last)
        directions = {e.direction for e in p.events}
        if len(directions) != 1 or p.flagged:
            return None
        return directions.pop(), start, last + self.CLOCK_TOLERANCE

    def submit(self, client, p: Passage, enabled: bool) -> None:
        """在背景回報，不擋住影像分析；enabled 為 False 時只把判定寫進記錄。"""
        found = self.window(p)
        if found is None or client is None or not client.configured:
            return
        threading.Thread(target=self._run, args=(client, enabled, *found), name="door-direction", daemon=True).start()

    def _run(self, client, enabled: bool, direction: str, start: float, end: float) -> None:
        value, label = LABELS[direction]
        done: set[int] = set()
        for attempt in range(self.ATTEMPTS):
            if attempt:
                time.sleep(self.RETRY_SECONDS)
            try:
                swipes = [i for i, at in client.recent_swipes(self.LOOKBACK_SECONDS) if start < at <= end]
                for swipe_id in swipes:
                    if swipe_id in done:
                        continue
                    if enabled:
                        client.report_direction(swipe_id, value)
                    done.add(swipe_id)
                    log.info("刷卡 %d 鏡頭判定為%s（%s）", swipe_id, label, "已回報門禁" if enabled else "未開啟回報")
                return
            except Exception as exc:
                log.warning("回報進出方向失敗（第 %d 次）：%s", attempt + 1, exc)
