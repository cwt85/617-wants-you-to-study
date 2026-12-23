"""各模組之間傳遞的資料型別。

座標一律是「像素座標」，原點在左上角，x 向右、y 向下。
時間一律是 Unix timestamp（秒，float），只有存資料庫／顯示時才轉成日期。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

# COCO 17 點骨架的索引，姿態模型輸出的關鍵點就是照這個順序
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16


@dataclass
class Frame:
    """一張影像。timestamp 是這張畫面「拍攝當下」的時間，用來算行為持續秒數。"""

    image: np.ndarray  # BGR，shape = (高, 寬, 3)
    timestamp: float


@dataclass
class Box:
    """物件偵測框（手機、搖桿等）。"""

    xyxy: tuple[float, float, float, float]
    conf: float
    label: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class Person:
    """畫面中的一個人。"""

    track_id: int                      # 追蹤器給的原始編號（會因跟丟而變）
    xyxy: tuple[float, float, float, float]
    conf: float
    keypoints: np.ndarray              # shape = (17, 3)：x, y, 信心
    number: int | None = None          # 每日流水號（#1、#2...），由 track 模組指定
    name: str | None = None            # 人名或人臉代號（認出臉之後才有）
    face_id: int | None = None         # 人臉代號在資料庫的 id
    named: bool = False                # 是否已設定自訂姓名（非系統自動代號 P001）
    face_verified: bool = False        # 剛剛才用臉確認過是 name 本人；交錯或跟丟後要重新確認
    uncertain: bool = False            # 交錯、換追蹤編號或短暫消失後還沒看到臉，name 可能不是本人
    behaviors: dict[str, float] = field(default_factory=dict)  # 目前成立的行為 → 已持續秒數

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def label(self) -> str:
        """警報與紀錄用的名稱：確定是誰才用名字，否則用 #編號。"""
        if self.name and not self.uncertain:
            return self.name
        return f"#{self.number}" if self.number is not None else f"t{self.track_id}"

    @property
    def sure_name(self) -> str | None:
        return None if self.uncertain else self.name

    @property
    def sure_face_id(self) -> int | None:
        return None if self.uncertain else self.face_id


# ---------- 時間工具 ----------

def to_utc(ts: float) -> datetime:
    """Unix timestamp → 帶時區的 UTC datetime（存資料庫用）。"""
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def local_date(ts: float, tz_name: str = "Asia/Taipei") -> str:
    """Unix timestamp → 指定時區的日期字串 YYYY-MM-DD（判斷是否跨日用）。"""
    return datetime.fromtimestamp(ts, tz=ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def format_duration(seconds: float) -> str:
    """秒數 → 給人看的文字，例如 3 分鐘、45 秒、1 小時 5 分鐘。"""
    s = int(seconds)
    if s < 60:
        return f"{s} 秒"
    if s < 3600:
        return f"{s // 60} 分鐘"
    return f"{s // 3600} 小時 {s % 3600 // 60} 分鐘"
