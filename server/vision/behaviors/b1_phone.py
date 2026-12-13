"""B1 滑手機：低頭、雙手在胸前；手附近偵測到手機時提高信心。"""

from .features import PersonFeatures

CODE = "B1"
NAME = "滑手機"
THRESHOLD_KEY = "B1_phone"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    head_down = f.head_drop is not None and f.head_drop > rules.get("head_down_ratio", -0.15)
    phone = f.phone_near_hand > 0

    if head_down and f.hands_near_chest:
        # 姿態符合；有看到手機就把信心拉高
        return True, 0.9 if phone else 0.6
    if phone and (head_down or f.hands_near_chest):
        # 姿態只符合一半，但手上確實有手機
        return True, 0.7
    if phone and f.vlm_activity == "phone":
        # 俯拍看不清骨架時，靠手機框 + 多模態模型互相佐證
        return True, 0.6
    return False, 0.0
