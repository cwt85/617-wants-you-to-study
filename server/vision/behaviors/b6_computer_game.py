"""B6 用電腦打遊戲：由多模態模型判斷（規格 2.2）。"""

from .features import PersonFeatures

CODE = "B6"
NAME = "用電腦打遊戲"
THRESHOLD_KEY = "B6_computer_game"
VLM_ACTIVITY = "computer_game"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    if f.vlm_activity == VLM_ACTIVITY:
        return True, 0.7
    return False, 0.0
