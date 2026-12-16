"""B5 在電腦前但沒在用：由多模態模型判斷（規格 2.2）。"""

from .features import PersonFeatures

CODE = "B5"
NAME = "在電腦前但沒在用"
THRESHOLD_KEY = "B5_idle_at_computer"
VLM_ACTIVITY = "idle_at_computer"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    ttl = rules.get("vlm_confirm_ttl_seconds", 30)
    if f.vlm_activity == VLM_ACTIVITY and (f.vlm_age is None or f.vlm_age <= ttl):
        return True, 0.7
    return False, 0.0
