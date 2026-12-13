"""測試共用工具：產生合成骨架。

座標系：影像 y 向下。一個「坐正的人」大約長這樣（肩寬 60px）：
    頭 (100, 60)
    肩 (70, 100) (130, 100)
    髖 (75, 200) (125, 200)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 讓測試 import 得到 server/ 底下的模組

from vision.types import (  # noqa: E402
    L_ELBOW, L_EYE, L_HIP, L_SHOULDER, L_WRIST, NOSE,
    R_ELBOW, R_EYE, R_HIP, R_SHOULDER, R_WRIST, Person,
)


def make_keypoints(**points: tuple[float, float]) -> np.ndarray:
    """只填有給的點（信心 0.9），其他點信心 0（看不到）。"""
    idx = {
        "nose": NOSE, "l_eye": L_EYE, "r_eye": R_EYE,
        "l_shoulder": L_SHOULDER, "r_shoulder": R_SHOULDER,
        "l_elbow": L_ELBOW, "r_elbow": R_ELBOW,
        "l_wrist": L_WRIST, "r_wrist": R_WRIST,
        "l_hip": L_HIP, "r_hip": R_HIP,
    }
    kp = np.zeros((17, 3), np.float32)
    for name, (x, y) in points.items():
        kp[idx[name]] = (x, y, 0.9)
    return kp


def upright(dx: float = 0, dy: float = 0, **override) -> np.ndarray:
    """坐正、雙手放在桌上（離胸口很遠）。"""
    pts = dict(
        nose=(100, 60), l_shoulder=(70, 100), r_shoulder=(130, 100),
        l_hip=(75, 200), r_hip=(125, 200), l_wrist=(20, 250), r_wrist=(180, 250),
    )
    pts.update(override)
    return make_keypoints(**{k: (x + dx, y + dy) for k, (x, y) in pts.items()})


def phone_pose(dx: float = 0, dy: float = 0) -> np.ndarray:
    """低頭（鼻子接近肩線）、雙手在胸前。"""
    return upright(dx, dy, nose=(100, 98), l_wrist=(90, 150), r_wrist=(110, 150))


def sleep_pose(dx: float = 0, dy: float = 0) -> np.ndarray:
    """頭低於肩膀（趴在桌上）。"""
    return upright(dx, dy, nose=(100, 130), l_wrist=(60, 140), r_wrist=(140, 140))


def lying_pose(dx: float = 0, dy: float = 0) -> np.ndarray:
    """軀幹水平：肩在左、髖在右。"""
    return make_keypoints(
        nose=(40 + dx, 100 + dy), l_shoulder=(80 + dx, 80 + dy), r_shoulder=(80 + dx, 120 + dy),
        l_hip=(200 + dx, 85 + dy), r_hip=(200 + dx, 115 + dy),
    )


def person(kp: np.ndarray, track_id: int = 1, number: int | None = 1, box=(0, 40, 200, 260)) -> Person:
    return Person(track_id=track_id, xyxy=tuple(float(v) for v in box), conf=0.9, keypoints=kp, number=number)


@pytest.fixture
def rules() -> dict:
    import yaml

    from config import EXAMPLE_PATH

    return yaml.safe_load(EXAMPLE_PATH.read_text(encoding="utf-8"))["rules"]
