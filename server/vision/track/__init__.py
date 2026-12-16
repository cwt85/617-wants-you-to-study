"""人員追蹤：把追蹤器的 track_id 轉成「每日流水號」。

為什麼不直接用 track_id？
- 追蹤器跟丟一下再找回來時，常常會給一個新的 track_id，同一個人就變成兩個人。
- 規格要求：跟丟 3 秒內找回 → 沿用原編號；每天 0 點（Asia/Taipei）歸零從 #1 開始。

做法：
- 維護 track_id → 編號 的對照表。
- 出現沒見過的 track_id 時，先看有沒有「剛消失不到 N 秒」的編號，位置又夠近，
  有就認定是同一個人，接回原編號；沒有才發新號。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..types import Person, local_date


@dataclass
class _NumberState:
    number: int
    last_seen: float
    center: tuple[float, float]
    diag: float  # 框的對角線長度，用來判斷「夠近」的尺度（近大遠小）


@dataclass
class Disappeared:
    """消失超過容忍時間的人（給進出計數判斷離場用）。"""

    number: int
    center: tuple[float, float]
    last_seen: float


class DailyNumberer:
    def __init__(self, lost_seconds: float = 3.0, tz_name: str = "Asia/Taipei", rematch_ratio: float = 1.5):
        self.lost_seconds = lost_seconds
        self.tz_name = tz_name
        self.rematch_ratio = rematch_ratio  # 找回時允許的移動距離 = 框對角線 × 這個倍數
        self._date: str | None = None
        self._next = 1
        self._tid_to_num: dict[int, int] = {}
        self._states: dict[int, _NumberState] = {}  # 編號 → 狀態

    def assign(self, people: list[Person], now: float) -> tuple[bool, list[Disappeared]]:
        """幫每個 Person 填上 number。

        回傳 (是否剛跨日歸零, 本次確認消失的人)。
        """
        day_reset = self._check_new_day(now)

        seen_numbers: set[int] = set()
        seen_tids: set[int] = set()
        new_people: list[Person] = []
        # 1) 已知的 track_id 直接沿用編號（同幀重複 track_id 視為獨立新人，避免覆寫對照表）
        for p in people:
            num = self._tid_to_num.get(p.track_id) if p.track_id not in seen_tids else None
            if num is not None and num in self._states and num not in seen_numbers:
                p.number = num
                seen_numbers.add(num)
                seen_tids.add(p.track_id)
            else:
                new_people.append(p)

        # 2) 新的 track_id：用全域最小距離一對一配對剛消失的編號，避免多人交錯時先到先搶號
        if new_people:
            candidates: list[tuple[float, int, int]] = []
            for idx, p in enumerate(new_people):
                for num, st in self._states.items():
                    if num in seen_numbers or now - st.last_seen > self.lost_seconds:
                        continue
                    if st.last_seen >= now:  # 同一張畫面裡還看得到的人，不可能是他
                        continue
                    dist = math.dist(p.center, st.center)
                    if dist <= st.diag * self.rematch_ratio:
                        candidates.append((dist, idx, num))
            candidates.sort(key=lambda item: item[0])
            matched_idx: set[int] = set()
            for _, idx, num in candidates:
                if idx in matched_idx or num in seen_numbers:
                    continue
                p = new_people[idx]
                p.number = num
                if p.track_id not in seen_tids:
                    self._tid_to_num[p.track_id] = num
                    seen_tids.add(p.track_id)
                seen_numbers.add(num)
                matched_idx.add(idx)

            for idx, p in enumerate(new_people):
                if idx in matched_idx:
                    continue
                num = self._next
                self._next += 1
                p.number = num
                if p.track_id not in seen_tids:
                    self._tid_to_num[p.track_id] = num
                    seen_tids.add(p.track_id)
                seen_numbers.add(num)

        # 3) 更新狀態
        for p in people:
            x1, y1, x2, y2 = p.xyxy
            self._states[p.number] = _NumberState(
                number=p.number, last_seen=now, center=p.center, diag=math.hypot(x2 - x1, y2 - y1)
            )

        # 4) 清掉消失太久的編號
        gone: list[Disappeared] = []
        for num, st in list(self._states.items()):
            if now - st.last_seen > self.lost_seconds:
                gone.append(Disappeared(number=num, center=st.center, last_seen=st.last_seen))
                del self._states[num]
        if gone:
            gone_nums = {g.number for g in gone}
            self._tid_to_num = {t: n for t, n in self._tid_to_num.items() if n not in gone_nums}
        return day_reset, gone

    def _rematch(self, p: Person, now: float, taken: set[int]) -> int | None:
        best, best_dist = None, float("inf")
        for num, st in self._states.items():
            if num in taken or now - st.last_seen > self.lost_seconds:
                continue
            if st.last_seen >= now:  # 同一張畫面裡還看得到的人，不可能是他
                continue
            dist = math.dist(p.center, st.center)
            if dist <= st.diag * self.rematch_ratio and dist < best_dist:
                best, best_dist = num, dist
        return best

    def _check_new_day(self, now: float) -> bool:
        today = local_date(now, self.tz_name)
        if self._date is None:
            self._date = today
            return False
        if today != self._date:
            self._date = today
            self._next = 1
            self._tid_to_num.clear()
            self._states.clear()
            return True
        return False

    @property
    def active_numbers(self) -> list[int]:
        return sorted(self._states)
