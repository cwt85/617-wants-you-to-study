"""B3 躺臥：本地先看到候選（軀幹角度超過 lying_torso_degrees），再由多模態模型確認。

最近 candidate_window_seconds 內出現過候選，且多模態模型在 vlm_confirm_ttl_seconds 內
說這個人躺著（lying），才算成立。
"""

from .features import PersonFeatures

CODE = "B3"
NAME = "躺臥"
THRESHOLD_KEY = "B3_lying"
VLM_ACTIVITY = "lying"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    confirmed = (
        f.vlm_activity == VLM_ACTIVITY
        and f.vlm_age is not None
        and f.vlm_age <= rules.get("vlm_confirm_ttl_seconds", 45)
    )
    if f.lying_candidate_recent and confirmed:
        return True, 0.9
    return False, 0.0
