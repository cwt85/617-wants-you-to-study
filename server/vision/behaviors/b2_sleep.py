"""B2 趴睡：頭低於肩膀或貼在桌上，幾乎不動。"""

from .features import PersonFeatures

CODE = "B2"
NAME = "趴睡"
THRESHOLD_KEY = "B2_sleep"


def evaluate(f: PersonFeatures, rules: dict) -> tuple[bool, float]:
    # 必須「幾乎不動」；motion 為 None 代表觀察時間還不夠，先不判定
    if f.motion is None or f.motion >= rules.get("still_motion_ratio", 0.04):
        return False, 0.0
    # 已經躺平的交給 B3，避免同一個姿勢同時算兩種
    if f.torso_angle is not None and f.torso_angle > rules.get("lying_torso_degrees", 60):
        return False, 0.0
    # 頭的 y 座標在肩膀以下（影像 y 向下，所以 head_drop >= 0）
    if f.head_drop is not None and f.head_drop >= 0:
        conf = 0.9 if f.vlm_activity == "sleeping" else 0.7
        return True, conf
    # 俯拍趴在桌上時臉被手臂擋住，可能完全看不到頭；這時靠多模態模型
    if f.head_drop is None and f.vlm_activity == "sleeping":
        return True, 0.6
    return False, 0.0
