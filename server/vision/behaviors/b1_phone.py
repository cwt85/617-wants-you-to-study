"""B1 滑手機：本地先看到候選，再由多模態模型確認。

候選（features.phone_candidate）：手邊偵測到手機，或雙手靠攏在胸口到大腿之間。
最近 candidate_window_seconds 內出現過候選，且多模態模型在 vlm_confirm_ttl_seconds 內
說這個人在滑手機（phone），才算成立。有候選時主程式會立刻送多模態確認，不等定時那一輪。
"""

from .features import PersonFeatures

CODE = "B1"
NAME = "滑手機"
THRESHOLD_KEY = "B1_phone"
VLM_ACTIVITY = "phone"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    confirmed = (
        f.vlm_activity == VLM_ACTIVITY
        and f.vlm_age is not None
        and f.vlm_age <= rules.get("vlm_confirm_ttl_seconds", 45)
    )
    if f.phone_candidate_recent and confirmed:
        return True, 0.9 if f.phone_near_hand > 0 else 0.75
    return False, 0.0
