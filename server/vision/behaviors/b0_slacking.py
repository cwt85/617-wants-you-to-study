"""B0 沒在讀書：多模態模型連續兩次判斷這個人在摸魚即成立；沒有人或看不出來都不算。

搭配主流程的「本地姿勢／位置變化保護」：
- VLM 判定某人在摸魚後，只要他還待在原本位置、姿勢沒有大幅改變（沒站起來走人），
  這條規則就會在兩次 VLM 之間持續成立，讓計時器與網頁讀條每秒平滑前進。
- 一旦站起來或大幅移動，主流程會立刻清掉舊的 VLM 結果，讀條馬上停止。
"""

from ..vlm import WHITELIST_ACTIVITIES
from .features import PersonFeatures

CODE = "B0"
NAME = "沒在讀書"
THRESHOLD_KEY = "B0_slacking"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    ttl = rules.get("vlm_confirm_ttl_seconds", 30)
    if f.vlm_activity is None or f.vlm_age is None or f.vlm_age > ttl:
        return False, 0.0
    if f.vlm_activity in WHITELIST_ACTIVITIES:
        return False, 0.0
    return True, 0.85
