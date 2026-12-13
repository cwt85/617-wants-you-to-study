"""B4 拿搖桿：雙手間偵測到遊戲搖桿（YOLOE 開放詞彙偵測）。"""

from .features import PersonFeatures

CODE = "B4"
NAME = "拿搖桿"
THRESHOLD_KEY = "B4_gamepad"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    if f.gamepad_near_hands > 0:
        return True, f.gamepad_near_hands
    return False, 0.0
