"""行為判定：B0（VLM 白名單排除）與 B1 至 B6 各一檔，輸入每人特徵、回傳 (是否成立, 信心)。"""

from __future__ import annotations

from . import b0_slacking, b1_phone, b2_sleep, b3_lying, b4_gamepad, b5_idle_at_computer, b6_computer_game
from .features import FeatureExtractor, PersonFeatures, compute_static
from .timer import Action, BehaviorTimer, Episode, TimerEvent

# 所有行為規則；要新增行為就加一個檔案並放進這個清單
RULES = [b0_slacking, b1_phone, b2_sleep, b3_lying, b4_gamepad, b5_idle_at_computer, b6_computer_game]
NAMES = {r.CODE: r.NAME for r in RULES}

__all__ = [
    "RULES", "NAMES", "evaluate_all", "thresholds_from_config",
    "FeatureExtractor", "PersonFeatures", "compute_static",
    "Action", "BehaviorTimer", "Episode", "TimerEvent",
]


def evaluate_all(f: PersonFeatures, rules_cfg: dict) -> dict[str, tuple[bool, float]]:
    """對一個人跑所有行為規則。"""
    return {r.CODE: r.evaluate(f, rules_cfg) for r in RULES}


def thresholds_from_config(behaviors_cfg: dict) -> dict[str, float]:
    """config 的 behaviors 區塊（B0_slacking: 12, B1_phone: 10 ...）→ {"B0": 12.0, ...}。值為 null 表示停用。"""
    out: dict[str, float] = {}
    for r in RULES:
        value = behaviors_cfg.get(r.THRESHOLD_KEY)
        if value is not None:
            out[r.CODE] = float(value)
    return out
