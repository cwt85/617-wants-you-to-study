"""把「骨架 + 物件框 + 多模態結果」整理成每個人的特徵數值。

行為規則（b1~b6）只看這裡算好的特徵，不直接碰原始關鍵點，好處是：
- 規則很短、好讀、好調。
- 測試可以直接造特徵或造合成骨架，不需要真的影像（規格：tests 用合成骨架資料）。

所有距離都除以「肩寬」或「框對角線」做正規化，因為人離鏡頭遠近不同，
像素距離沒有意義，比例才有意義。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..types import (
    L_EAR, L_EYE, L_HIP, L_SHOULDER, L_WRIST, NOSE,
    R_EAR, R_EYE, R_HIP, R_SHOULDER, R_WRIST,
    Box, Person,
)

KP_MIN_CONF = 0.3  # 關鍵點信心低於這個值就當作看不到


@dataclass
class PersonFeatures:
    head_drop: float | None = None          # (頭 y - 肩 y) / 肩寬；越大頭越低（影像 y 向下）
    hands_near_chest: bool = False          # 雙手腕都在胸口附近
    torso_angle: float | None = None        # 軀幹（肩中點→髖中點）與垂直線的夾角，度
    motion: float | None = None             # 最近幾秒的關鍵點平均位移 / 框對角線；None = 資料不夠
    phone_near_hand: float = 0.0            # 手邊有手機的信心（0 = 沒有）
    gamepad_near_hands: float = 0.0         # 雙手間有搖桿的信心
    vlm_activity: str | None = None         # 多模態模型最近一次給的行為類別
    vlm_age: float | None = None            # 那次結果距今幾秒
    phone_candidate: bool = False           # 這張畫面看起來可能在滑手機（手邊有手機，或雙手靠攏在身前）
    lying_candidate: bool = False           # 這張畫面看起來可能躺著（軀幹角度超過門檻）
    phone_candidate_recent: bool = False    # 最近 candidate_window_seconds 內出現過滑手機候選
    lying_candidate_recent: bool = False    # 最近 candidate_window_seconds 內出現過躺臥候選

    @property
    def needs_vlm_confirm(self) -> bool:
        """有本地候選，要請多模態確認。"""
        return self.phone_candidate_recent or self.lying_candidate_recent


def _visible(kp: np.ndarray, idx: int) -> bool:
    return kp[idx, 2] >= KP_MIN_CONF


def _mid(kp: np.ndarray, a: int, b: int) -> np.ndarray | None:
    """兩點中點；只看得到一點就用那一點；都看不到回傳 None。"""
    pts = [kp[i, :2] for i in (a, b) if _visible(kp, i)]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _head_point(kp: np.ndarray) -> np.ndarray | None:
    """頭的位置：優先用鼻子，看不到就用眼睛、耳朵的平均（俯拍常常看不到鼻子）。"""
    if _visible(kp, NOSE):
        return kp[NOSE, :2]
    pts = [kp[i, :2] for i in (L_EYE, R_EYE, L_EAR, R_EAR) if _visible(kp, i)]
    return np.mean(pts, axis=0) if pts else None


def _shoulder_width(p: Person) -> float:
    kp = p.keypoints
    if _visible(kp, L_SHOULDER) and _visible(kp, R_SHOULDER):
        w = float(np.linalg.norm(kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2]))
        if w > 1:
            return w
    # 側身時兩肩重疊，改用框寬估計
    x1, _, x2, _ = p.xyxy
    return max((x2 - x1) * 0.45, 1.0)


def _diag(p: Person) -> float:
    x1, y1, x2, y2 = p.xyxy
    return max(math.hypot(x2 - x1, y2 - y1), 1.0)


def compute_static(p: Person, objects: list[Box], rules: dict) -> PersonFeatures:
    """只靠單張畫面就能算的特徵。"""
    kp = p.keypoints
    f = PersonFeatures()
    sw = _shoulder_width(p)
    shoulder_mid = _mid(kp, L_SHOULDER, R_SHOULDER)
    hip_mid = _mid(kp, L_HIP, R_HIP)
    head = _head_point(kp)

    # 低頭程度
    if head is not None and shoulder_mid is not None:
        f.head_drop = float((head[1] - shoulder_mid[1]) / sw)

    # 軀幹角度：向量 (dx, dy) 與垂直向下 (0, 1) 的夾角
    if shoulder_mid is not None and hip_mid is not None:
        dx, dy = hip_mid - shoulder_mid
        if math.hypot(dx, dy) > 1:
            f.torso_angle = math.degrees(math.atan2(abs(dx), abs(dy)))

    # 雙手在胸前：胸口 = 肩中點與髖中點之間；看不到髖就往下推半個肩寬
    if shoulder_mid is not None and _visible(kp, L_WRIST) and _visible(kp, R_WRIST):
        chest = (shoulder_mid + hip_mid) / 2 if hip_mid is not None else shoulder_mid + np.array([0, sw * 0.5])
        limit = rules.get("hands_near_chest_ratio", 1.2) * sw
        f.hands_near_chest = all(np.linalg.norm(kp[w, :2] - chest) < limit for w in (L_WRIST, R_WRIST))

    # 躺臥候選
    f.lying_candidate = f.torso_angle is not None and f.torso_angle > rules.get("lying_torso_degrees", 70)

    # 滑手機的姿態候選：雙手靠攏、位在胸口到大腿之間。用軀幹長度當單位，側身時肩寬會失準
    if shoulder_mid is not None and hip_mid is not None and _visible(kp, L_WRIST) and _visible(kp, R_WRIST):
        torso = float(np.linalg.norm(hip_mid - shoulder_mid))
        if torso > 1:
            lw, rw = kp[L_WRIST, :2], kp[R_WRIST, :2]
            hands = (lw + rw) / 2
            chest = (shoulder_mid + hip_mid) / 2
            together = np.linalg.norm(lw - rw) < rules.get("phone_hands_together_ratio", 0.8) * torso
            in_front = np.linalg.norm(hands - chest) < rules.get("phone_hands_reach_ratio", 1.0) * torso
            f.phone_candidate = bool(together and in_front)

    # 手邊的物件
    wrists = [kp[w, :2] for w in (L_WRIST, R_WRIST) if _visible(kp, w)]
    near = rules.get("object_near_hand_ratio", 1.0) * sw
    for box in objects:
        c = np.array(box.center)
        if box.label == "phone":
            if wrists:
                hit = min(np.linalg.norm(c - w) for w in wrists) < near
            else:  # 看不到手腕時，退而求其次：手機在這個人框的上半部
                x1, y1, x2, y2 = p.xyxy
                hit = x1 <= c[0] <= x2 and y1 <= c[1] <= (y1 + y2) / 2
            if hit:
                f.phone_near_hand = max(f.phone_near_hand, box.conf)
                f.phone_candidate = True
        elif box.label == "gamepad" and wrists:
            # 「雙手間」：搖桿靠近兩手腕的中點，或靠近任一手腕
            anchor = np.mean(wrists, axis=0)
            dist = min([np.linalg.norm(c - anchor)] + [np.linalg.norm(c - w) for w in wrists])
            if dist < near:
                f.gamepad_near_hands = max(f.gamepad_near_hands, box.conf)
    return f


class FeatureExtractor:
    """計算需要「歷史」的特徵（幾乎不動），每個人保留最近幾秒的骨架。"""

    def __init__(self, rules: dict):
        self.rules = rules
        self._history: dict[int, deque[tuple[float, np.ndarray]]] = {}
        self._last_candidate: dict[tuple[int, str], float] = {}  # (編號, 種類) → 最後一次出現候選的時間

    def update_rules(self, rules: dict) -> None:
        self.rules = rules

    def compute(self, p: Person, objects: list[Box], now: float, vlm_activity: str | None = None,
                vlm_time: float | None = None) -> PersonFeatures:
        f = compute_static(p, objects, self.rules)
        f.vlm_activity = vlm_activity
        f.vlm_age = None if vlm_time is None else now - vlm_time
        f.motion = self._motion(p, now)
        f.phone_candidate_recent = self._recent(p.number, "phone", f.phone_candidate, now)
        f.lying_candidate_recent = self._recent(p.number, "lying", f.lying_candidate, now)
        return f

    def _recent(self, number: int, kind: str, hit: bool, now: float) -> bool:
        key = (number, kind)
        if hit:
            self._last_candidate[key] = now
        last = self._last_candidate.get(key)
        return last is not None and now - last <= self.rules.get("candidate_window_seconds", 10)

    def _motion(self, p: Person, now: float) -> float | None:
        window = self.rules.get("still_window_seconds", 5)
        hist = self._history.setdefault(p.number, deque())
        hist.append((now, p.keypoints.copy()))
        while hist and now - hist[0][0] > window:
            hist.popleft()
        if len(hist) < 2 or now - hist[0][0] < window * 0.6:
            return None  # 觀察時間不夠，不下結論
        # 每一張與目前這張比，取「最大位移」：這段時間內只要動過就不算靜止
        cur = p.keypoints
        diag = _diag(p)
        worst = 0.0
        for _, kp in hist:
            mask = (kp[:, 2] >= KP_MIN_CONF) & (cur[:, 2] >= KP_MIN_CONF)
            if mask.sum() < 3:
                continue
            disp = np.linalg.norm(kp[mask, :2] - cur[mask, :2], axis=1).mean() / diag
            worst = max(worst, float(disp))
        return worst

    def forget(self, numbers: set[int] | None = None) -> None:
        """清掉消失的人的歷史（numbers=None 全清）。"""
        if numbers is None:
            self._history.clear()
            self._last_candidate.clear()
        else:
            for n in numbers:
                self._history.pop(n, None)
            for key in [k for k in self._last_candidate if k[0] in numbers]:
                del self._last_candidate[key]
