"""B3 躺臥：軀幹接近水平（床、沙發、地上）。"""

from .features import PersonFeatures

CODE = "B3"
NAME = "躺臥"
THRESHOLD_KEY = "B3_lying"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    limit = rules.get("lying_torso_degrees", 60)
    if f.torso_angle is not None and f.torso_angle > limit:
        # 越接近 90 度（完全水平）越有把握
        conf = min(0.95, 0.6 + (f.torso_angle - limit) / 90)
        if f.vlm_activity == "lying":
            conf = 0.95
        return True, conf
    if f.torso_angle is None and f.vlm_activity == "lying":
        return True, 0.6
    return False, 0.0
