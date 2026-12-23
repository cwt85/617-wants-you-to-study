"""手部骨架偵測與中指手勢辨識（OpenCV Zoo MediaPipe Palm + HandPose ONNX）。

純 OpenCV `cv2.dnn` + NumPy 實作，不需額外安裝 mediapipe 套件：
1. 依 YOLO26-pose 的手腕與手肘關鍵點切出各人員的手部 ROI（高解析度原圖，克服高處鏡頭手太小的問題）。
2. `palm_detection_mediapipe_2023feb.onnx` 偵測手掌框與 7 個手掌點。
3. `handpose_estimation_mediapipe_2023feb.onnx` 推估 21 個手部骨架關鍵點（轉換回原圖座標）。
4. 以「手腕為原點」的幾何規則判斷是否比出中指（中指伸直且食指／無名指／小指彎曲），具備旋轉不變性。
5. 僅當觸發者已辨識人臉且「已輸入自訂姓名」（非未命名代號 P001），最近 VOTE_CHECKS 次檢查有 VOTE_HITS 次認到才觸發開門狀態。
6. 平時每 interval_seconds 檢查一次；已命名的人舉起前臂時，每張畫面都檢查且只看他。
7. 認到第一次後，pipeline 直接拿最新畫面呼叫 recheck 確認，不必等下一輪完整分析。
"""

from __future__ import annotations

import logging
import math
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..types import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST, Person

log = logging.getLogger(__name__)

VOTE_CHECKS = 3             # 看最近幾次手部檢查
VOTE_HITS = 2               # 其中幾次認到中指就觸發，容許漏認一次
VOTE_TTL_SECONDS = 2.0      # 更早的檢查結果不算
RAISED_FOREARM_RATIO = 0.4  # 手腕比手肘高出前臂長度的這個比例，視為舉手
FOCUS_SECONDS = 3.0         # 舉手後優先處理多久；托腮等長時間舉手恢復一般頻率

MODEL_URLS = {
    "palm": "https://github.com/opencv/opencv_zoo/raw/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx",
    "hand": "https://github.com/opencv/opencv_zoo/raw/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
}

# MediaPipe 21 點手部骨架連線（索引 0=手腕，1-4=拇指，5-8=食指，9-12=中指，13-16=無名指，17-20=小指）
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

MIDDLE_FINGER_CONNECTIONS: frozenset[tuple[int, int]] = frozenset({
    (9, 10), (10, 11), (11, 12),
})

# COCO 17 點身體骨架連線
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


@dataclass
class DetectedHand:
    """偵測到的單隻手（原圖像素座標）。"""

    person_number: int
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray  # shape = (21, 3), (x, y, z) in full-frame pixel coords
    conf: float
    is_middle_finger: bool = False


@dataclass
class GestureTrigger:
    """一次符合條件（比中指 + 已辨識且已命名）的開門觸發事件。"""

    timestamp: float
    person_number: int
    person_name: str
    face_id: int | None
    named: bool = False
    first_seen: float | None = None  # 這次比中指第一次被認到的畫面時間


@dataclass
class PersonGestureStatus:
    """單一人員目前的手勢狀態（供網頁卡片與畫面標註用）。"""

    gesture: str | None = None        # "middle_finger" | None
    hold_seconds: float = 0.0
    status: str | None = None         # "holding" | "door_open" | "unnamed" | "unverified" | None


def _generate_palm_anchors() -> np.ndarray:
    """產生 BlazePalm 192x192 SSD 2016 個 anchor 中心點（與 OpenCV Zoo mp_palmdet 一致）。"""
    anchors: list[tuple[float, float]] = []
    for grid, repeats in ((24, 2), (12, 6)):
        for y in range(grid):
            cy = (y + 0.5) / grid
            for x in range(grid):
                cx = (x + 0.5) / grid
                for _ in range(repeats):
                    anchors.append((cx, cy))
    return np.array(anchors, dtype=np.float32)


class PalmDetector:
    """OpenCV Zoo MediaPipe Palm Detection (ONNX)。"""

    def __init__(self, model_path: str, score_threshold: float = 0.45, nms_threshold: float = 0.3):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.input_size = np.array([192, 192], dtype=np.int32)
        self.model = cv2.dnn.readNet(model_path)
        self._out_names = list(self.model.getUnconnectedOutLayersNames())
        self.anchors = _generate_palm_anchors()

    def detect(self, image: np.ndarray) -> np.ndarray:
        """回傳 (N, 19)：[x1, y1, x2, y2, 7 個關鍵點 (14), score]。"""
        h, w = image.shape[:2]
        if h == 0 or w == 0:
            return np.empty((0, 19), dtype=np.float32)

        pad_bias = np.array([0.0, 0.0], dtype=np.float32)
        ratio = min(self.input_size[0] / h, self.input_size[1] / w)
        if h != self.input_size[0] or w != self.input_size[1]:
            rw = max(1, int(w * ratio))
            rh = max(1, int(h * ratio))
            resized = cv2.resize(image, (rw, rh))
            pad_h = int(self.input_size[0]) - rh
            pad_w = int(self.input_size[1]) - rw
            left = pad_w // 2
            top = pad_h // 2
            right = pad_w - left
            bottom = pad_h - top
            pad_bias[0] = left
            pad_bias[1] = top
            inp = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        else:
            inp = image

        inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pad_bias_orig = (pad_bias / ratio).astype(np.int32)

        self.model.setInput(inp[np.newaxis, :, :, :])
        outputs = self.model.forward(self._out_names)

        # 依輸出形狀安全對應 regressors (1, 2016, 18) 與 scores (1, 2016, 1)
        regressors = None
        raw_scores = None
        for out in outputs:
            if out.ndim == 3 and out.shape[-1] == 18:
                regressors = out[0]
            elif out.ndim == 3 and out.shape[-1] == 1:
                raw_scores = out[0, :, 0]
        if regressors is None or raw_scores is None:
            return np.empty((0, 19), dtype=np.float32)

        scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores.astype(np.float64), -80.0, 80.0)))
        scale = float(max(w, h))

        cxy = regressors[:, :2] / self.input_size
        wh = regressors[:, 2:4] / self.input_size
        xy1 = (cxy - wh / 2.0 + self.anchors) * scale
        xy2 = (cxy + wh / 2.0 + self.anchors) * scale
        boxes = np.concatenate([xy1, xy2], axis=1)
        boxes -= np.array([pad_bias_orig[0], pad_bias_orig[1], pad_bias_orig[0], pad_bias_orig[1]], dtype=np.float32)

        # cv2.dnn.NMSBoxes 吃 (x, y, w, h) 或轉成 list；與 OpenCV Zoo 一致先計算寬高避免不同版本差異
        nms_boxes = np.column_stack([
            boxes[:, 0],
            boxes[:, 1],
            np.maximum(1.0, boxes[:, 2] - boxes[:, 0]),
            np.maximum(1.0, boxes[:, 3] - boxes[:, 1]),
        ]).tolist()
        keep = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.score_threshold, self.nms_threshold, top_k=500)
        if len(keep) == 0:
            return np.empty((0, 19), dtype=np.float32)
        keep_idx = np.asarray(keep).reshape(-1)

        sel_scores = scores[keep_idx]
        sel_boxes = boxes[keep_idx]
        sel_lm = regressors[keep_idx, 4:].reshape(-1, 7, 2) / self.input_size
        sel_lm = (sel_lm + self.anchors[keep_idx][:, None, :]) * scale - pad_bias_orig
        return np.c_[sel_boxes.reshape(-1, 4), sel_lm.reshape(-1, 14), sel_scores.reshape(-1, 1)].astype(np.float32)


class HandPoseEstimator:
    """OpenCV Zoo MediaPipe HandPose Estimation (ONNX)。"""

    def __init__(self, model_path: str, conf_threshold: float = 0.65):
        self.conf_threshold = conf_threshold
        self.input_size = np.array([224, 224], dtype=np.int32)
        self.model = cv2.dnn.readNet(model_path)
        self._out_names = list(self.model.getUnconnectedOutLayersNames())

    @staticmethod
    def _crop_and_pad(
        image: np.ndarray,
        palm_bbox: np.ndarray,
        for_rotation: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wh = palm_bbox[1] - palm_bbox[0]
        shift = np.array([0.0, 0.0] if for_rotation else [0.0, -0.4], dtype=np.float32) * wh
        bbox = palm_bbox + shift
        center = (bbox[0] + bbox[1]) / 2.0
        wh = bbox[1] - bbox[0]
        enlarge = 4.0 if for_rotation else 3.0
        half = wh * enlarge / 2.0
        bbox = np.array([center - half, center + half], dtype=np.int32)
        bbox[:, 0] = np.clip(bbox[:, 0], 0, image.shape[1])
        bbox[:, 1] = np.clip(bbox[:, 1], 0, image.shape[0])

        crop = image[bbox[0, 1]:bbox[1, 1], bbox[0, 0]:bbox[1, 0], :]
        if crop.size == 0:
            return np.zeros((2, 2, 3), dtype=image.dtype), bbox, bbox[0].copy()

        side_len = int(np.linalg.norm(crop.shape[:2])) if for_rotation else int(max(crop.shape[:2]))
        side_len = max(2, side_len)
        pad_h = max(0, side_len - crop.shape[0])
        pad_w = max(0, side_len - crop.shape[1])
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top
        padded = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        bias = bbox[0] - np.array([left, top], dtype=np.int32)
        return padded, bbox, bias

    def infer(self, image: np.ndarray, palm: np.ndarray) -> tuple[tuple[float, float, float, float], np.ndarray, float] | None:
        """回傳 (bbox_xyxy, landmarks_21x3, conf)，信心不足回傳 None。"""
        palm_bbox = palm[0:4].reshape(2, 2).astype(np.float32)
        if np.any(palm_bbox[1] - palm_bbox[0] < 4):
            return None

        crop_rot, palm_bbox_i, pad_bias = self._crop_and_pad(image, palm_bbox, for_rotation=True)
        if crop_rot.shape[0] < 4 or crop_rot.shape[1] < 4:
            return None
        crop_rgb = cv2.cvtColor(crop_rot, cv2.COLOR_BGR2RGB)

        palm_bbox_local = palm_bbox_i.astype(np.float32) - pad_bias
        palm_lm = palm[4:18].reshape(7, 2).astype(np.float32) - pad_bias
        p1 = palm_lm[0]  # palm base
        p2 = palm_lm[2]  # middle finger base
        radians = math.pi / 2.0 - math.atan2(-(float(p2[1]) - float(p1[1])), float(p2[0]) - float(p1[0]))
        radians -= 2.0 * math.pi * math.floor((radians + math.pi) / (2.0 * math.pi))
        angle = math.degrees(radians)

        center_palm = tuple(((palm_bbox_local[0] + palm_bbox_local[1]) / 2.0).tolist())
        rot_mat = cv2.getRotationMatrix2D(center_palm, angle, 1.0)
        rotated_img = cv2.warpAffine(crop_rgb, rot_mat, (crop_rgb.shape[1], crop_rgb.shape[0]))

        hom = np.c_[palm_lm, np.ones(palm_lm.shape[0], dtype=np.float32)]
        rot_lm = np.vstack([hom @ rot_mat[0], hom @ rot_mat[1]])
        rot_palm_bbox = np.array([np.amin(rot_lm, axis=1), np.amax(rot_lm, axis=1)], dtype=np.float32)

        hand_crop, rot_palm_bbox_i, _ = self._crop_and_pad(rotated_img, rot_palm_bbox, for_rotation=False)
        if hand_crop.shape[0] < 4 or hand_crop.shape[1] < 4:
            return None
        blob = cv2.resize(hand_crop, (int(self.input_size[0]), int(self.input_size[1])), interpolation=cv2.INTER_AREA)
        blob = (blob.astype(np.float32) / 255.0)[np.newaxis, :, :, :]

        self.model.setInput(blob)
        outputs = self.model.forward(self._out_names)

        # OpenCV Zoo handpose 輸出：[landmarks(1,63), conf(1,1), handedness(1,1), world_landmarks(1,63)]
        # 按順序取（同時做基本形狀保護）
        if len(outputs) < 2:
            return None
        by_name = dict(zip(self._out_names, outputs))
        if "Identity" in by_name and "Identity_1" in by_name:
            raw_lm = by_name["Identity"]
            raw_conf = by_name["Identity_1"]
        else:
            raw_lm = outputs[0]
            raw_conf = outputs[1]

        conf = float(np.asarray(raw_conf).reshape(-1)[0])
        if conf < self.conf_threshold:
            return None

        landmarks = np.asarray(raw_lm, dtype=np.float32).reshape(21, 3).copy()
        wh_rot = rot_palm_bbox_i[1] - rot_palm_bbox_i[0]
        scale_factor = float(max(wh_rot / self.input_size))
        landmarks[:, :2] = (landmarks[:, :2] - self.input_size / 2.0) * scale_factor
        landmarks[:, 2] *= scale_factor

        coords_rot = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)
        rot_xy = landmarks[:, :2] @ coords_rot[:, :2]

        rot_comp = np.array([[rot_mat[0, 0], rot_mat[1, 0]], [rot_mat[0, 1], rot_mat[1, 1]]], dtype=np.float64)
        trans_comp = np.array([rot_mat[0, 2], rot_mat[1, 2]], dtype=np.float64)
        inv_trans = np.array([-np.dot(rot_comp[0], trans_comp), -np.dot(rot_comp[1], trans_comp)], dtype=np.float64)
        inv_rot = np.c_[rot_comp, inv_trans]

        c_rot = np.append((rot_palm_bbox_i[0] + rot_palm_bbox_i[1]) / 2.0, 1.0)
        orig_center = np.array([np.dot(c_rot, inv_rot[0]), np.dot(c_rot, inv_rot[1])], dtype=np.float32)
        landmarks[:, :2] = rot_xy.astype(np.float32) + orig_center + pad_bias

        mins = np.amin(landmarks[:, :2], axis=0)
        maxs = np.amax(landmarks[:, :2], axis=0)
        pad = np.maximum(6.0, (maxs - mins) * 0.15)
        bbox = (float(mins[0] - pad[0]), float(mins[1] - pad[1]), float(maxs[0] + pad[0]), float(maxs[1] + pad[1]))
        return bbox, landmarks, conf


class HandModels:
    """管理 PalmDetector + HandPoseEstimator 權重自動下載與載入。"""

    def __init__(self, model_dir: Path, palm_score: float = 0.45, hand_conf: float = 0.65):
        model_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for key, url in MODEL_URLS.items():
            path = model_dir / url.rsplit("/", 1)[1]
            if not path.exists():
                log.info("下載手部骨架模型 %s", path.name)
                tmp = path.with_suffix(".part")
                try:
                    with urllib.request.urlopen(url, timeout=30) as resp, tmp.open("wb") as fh:
                        shutil.copyfileobj(resp, fh)
                    tmp.rename(path)
                finally:
                    tmp.unlink(missing_ok=True)
            paths[key] = str(path)
        self.palm = PalmDetector(paths["palm"], score_threshold=palm_score)
        self.hand = HandPoseEstimator(paths["hand"], conf_threshold=hand_conf)

    def detect_hands(self, roi: np.ndarray) -> list[tuple[tuple[float, float, float, float], np.ndarray, float]]:
        palms = self.palm.detect(roi)
        if len(palms) == 0:
            return []
        out: list[tuple[tuple[float, float, float, float], np.ndarray, float]] = []
        for palm in palms[:2]:
            res = self.hand.infer(roi, palm)
            if res is not None:
                out.append(res)
        return out


# ---------- 旋轉不變的中指幾何判定 ----------

def _finger_cos(p_mcp: np.ndarray, p_pip: np.ndarray, p_tip: np.ndarray) -> float:
    v1 = p_pip - p_mcp
    v2 = p_tip - p_pip
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return -1.0
    return float(np.dot(v1, v2) / (n1 * n2))


def is_middle_finger(landmarks: np.ndarray) -> bool:
    """從 21 點手部骨架判斷是否比中指（相對於手腕與掌長，支援任意傾斜角度）。"""
    pts = np.asarray(landmarks, dtype=np.float32)[:, :2]
    if pts.shape != (21, 2):
        return False

    wrist = pts[0]
    palm_len = float(np.linalg.norm(pts[9] - wrist))
    if palm_len < 8.0:
        return False

    def _stats(mcp: int, pip: int, tip: int) -> tuple[float, float, float, float]:
        d_mcp = float(np.linalg.norm(pts[mcp] - wrist))
        d_pip = float(np.linalg.norm(pts[pip] - wrist))
        d_tip = float(np.linalg.norm(pts[tip] - wrist))
        straight = _finger_cos(pts[mcp], pts[pip], pts[tip])
        return d_mcp, d_pip, d_tip, straight

    # 1. 中指必須明確伸直且顯著長於掌長
    _, m_pip, m_tip, m_cos = _stats(9, 10, 12)
    middle_extended = (
        m_tip >= palm_len * 1.50
        and m_tip > m_pip * 1.15
        and m_cos > 0.60
    )
    if not middle_extended:
        return False

    # 2. 食指、無名指、小指必須彎曲／收起，且指尖距手腕顯著短於中指
    other_tips: list[float] = []
    for mcp, pip, tip in ((5, 6, 8), (13, 14, 16), (17, 18, 20)):
        d_mcp, d_pip, d_tip, cos_v = _stats(mcp, pip, tip)
        other_tips.append(d_tip)
        clearly_extended = d_tip > d_pip * 1.18 and d_tip > d_mcp * 1.35 and cos_v > 0.55
        if clearly_extended:
            return False

    if m_tip < max(other_tips) * 1.22:
        return False
    return True


def hand_rois_for_person(image: np.ndarray, p: Person, min_wrist_conf: float = 0.25) -> list[tuple[int, int, np.ndarray]]:
    """從人員骨架切出左／右手腕周圍的高解析度原圖 ROI，回傳 [(x0, y0, crop), ...]。"""
    h, w = image.shape[:2]
    kp = p.keypoints
    x1, y1, x2, y2 = p.xyxy
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    shoulder_w = bw * 0.45
    if kp[L_SHOULDER, 2] >= 0.3 and kp[R_SHOULDER, 2] >= 0.3:
        sw = float(np.linalg.norm(kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2]))
        if sw > 10:
            shoulder_w = sw

    raw_hands: list[tuple[float, float, float]] = []
    for elbow_idx, wrist_idx in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        if kp[wrist_idx, 2] < min_wrist_conf:
            continue
        wx, wy = float(kp[wrist_idx, 0]), float(kp[wrist_idx, 1])
        cx, cy = wx, wy
        forearm = 0.0
        if kp[elbow_idx, 2] >= min_wrist_conf:
            ex, ey = float(kp[elbow_idx, 0]), float(kp[elbow_idx, 1])
            dx, dy = wx - ex, wy - ey
            forearm = math.hypot(dx, dy)
            cx = wx + dx * 0.35
            cy = wy + dy * 0.35
        size = max(160.0, min(420.0, max(forearm * 1.8, shoulder_w * 1.05, bh * 0.38)))
        raw_hands.append((cx, cy, size))

    # 雙手靠得很近時改以兩手聯集中心與擴大正方形 ROI 涵蓋雙手，避免丟棄第二隻手
    merged_boxes: list[tuple[float, float, float]] = []
    if len(raw_hands) == 2:
        (x_a, y_a, s_a), (x_b, y_b, s_b) = raw_hands
        dist = math.hypot(x_a - x_b, y_a - y_b)
        if dist < max(55.0, shoulder_w * 0.45):
            merged_boxes.append(((x_a + x_b) / 2.0, (y_a + y_b) / 2.0, min(480.0, max(s_a, s_b) + dist)))
        else:
            merged_boxes = raw_hands
    else:
        merged_boxes = raw_hands

    rois: list[tuple[int, int, np.ndarray]] = []
    for cx, cy, size in merged_boxes:
        ax = int(max(0, cx - size / 2.0))
        ay = int(max(0, cy - size / 2.0))
        bx = int(min(w, cx + size / 2.0))
        by = int(min(h, cy + size / 2.0))
        if bx - ax >= 32 and by - ay >= 32:
            rois.append((ax, ay, image[ay:by, ax:bx]))

    return rois


def forearm_raised(p: Person, min_conf: float = 0.25) -> bool:
    """任一隻手的手腕明顯高於手肘。"""
    kp = p.keypoints
    for elbow, wrist in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        if kp[elbow, 2] < min_conf or kp[wrist, 2] < min_conf:
            continue
        length = float(np.linalg.norm(kp[wrist, :2] - kp[elbow, :2]))
        if length > 1.0 and float(kp[elbow, 1] - kp[wrist, 1]) >= length * RAISED_FOREARM_RATIO:
            return True
    return False


class GestureRecognizer:
    """整合手部骨架偵測、中指維持計時、已命名人臉檢核與開門顯示狀態。"""

    def __init__(
        self,
        cfg: dict | None = None,
        models_factory: Callable[[], HandModels] | None = None,
    ):
        self.cfg = cfg or {}
        self._factory = models_factory
        self._models: HandModels | None = None
        self._failed = False
        self._last_infer = float("-inf")
        self._hands: list[DetectedHand] = []
        self._votes: dict[int, list[tuple[float, bool]]] = {}  # 編號 → 最近幾次檢查 (時間, 是否中指)
        self._first_seen: dict[int, float] = {}
        self._wait_logged: set[int] = set()
        self._raised_since: dict[int, float] = {}
        self._last_trigger_at: float = float("-inf")
        self._door_open_until: float = float("-inf")
        self._door_open_by: str | None = None
        self._door_open_at: float | None = None
        self._statuses: dict[int, PersonGestureStatus] = {}
        self._recent: list[dict] = []

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled", True)) and not self._failed

    @property
    def show_skeleton(self) -> bool:
        return bool(self.cfg.get("show_skeleton", True))

    def update_config(self, cfg: dict | None) -> None:
        self.cfg = cfg or {}
        if self._models is not None:
            if hasattr(self._models, "palm"):
                self._models.palm.score_threshold = float(self.cfg.get("palm_score", 0.40))
            if hasattr(self._models, "hand"):
                self._models.hand.conf_threshold = float(self.cfg.get("hand_conf", 0.60))

    def _ensure_models(self) -> HandModels | None:
        if self._models is None and not self._failed:
            try:
                self._models = (self._factory or self._default_models)()
            except Exception as exc:
                log.error("手部骨架模型載入失敗，停用手勢開門：%s", exc)
                self._failed = True
        return self._models

    def _default_models(self) -> HandModels:
        raw_dir = Path(self.cfg.get("model_dir", "models"))
        if not raw_dir.is_absolute():
            raw_dir = Path(__file__).resolve().parents[2] / raw_dir
        return HandModels(
            raw_dir,
            palm_score=float(self.cfg.get("palm_score", 0.40)),
            hand_conf=float(self.cfg.get("hand_conf", 0.60)),
        )

    def update(self, image: np.ndarray, people: list[Person], now: float) -> list[GestureTrigger]:
        """分析畫面中的手部骨架與中指手勢，回傳本次新觸發的開門事件。"""
        if not self.enabled or not people:
            self._hands = []
            self._statuses = {}
            if not people:
                self._clear_votes()
            return []

        interval = float(self.cfg.get("interval_seconds", 0.35))
        focus = self.focus(people, now)
        if focus:
            targets = [p for p in people if p.number in focus]
        elif now - self._last_infer >= interval:
            self._last_infer = now
            targets = people
        else:
            targets = []
        return self._check(image, targets, people, now)

    def recheck(self, image: np.ndarray, p: Person, people: list[Person], now: float) -> list[GestureTrigger]:
        """用較新的畫面、同一個手部位置再看一次。"""
        return self._check(image, [p], people, now)

    def awaiting_confirm(self, people: list[Person], now: float) -> Person | None:
        """身分已確認、剛認到第一次中指的人。"""
        if now - self._last_trigger_at < self._cooldown:
            return None
        for p in people:
            votes = self._votes.get(p.number, [])
            if votes and votes[-1] == (now, True) and sum(ok for _, ok in votes) < VOTE_HITS and self._eligible(p):
                return p
        return None

    def _check(self, image: np.ndarray, targets: list[Person], people: list[Person], now: float) -> list[GestureTrigger]:
        checked = [p for p in self._checkable(targets) if not self._votes.get(p.number) or self._votes[p.number][-1][0] < now]
        if checked:
            numbers = {p.number for p in checked}
            fresh = self._detect_all(image, checked)
            self._hands = [h for h in self._hands if h.person_number not in numbers] + fresh
            middle = {h.person_number for h in fresh if h.is_middle_finger}
            for n in numbers:
                self._votes[n] = (self._votes.get(n, []) + [(now, n in middle)])[-VOTE_CHECKS:]

        return self._evaluate_triggers(people, now, {p.number for p in checked})

    @property
    def _cooldown(self) -> float:
        return max(1.0, float(self.cfg.get("cooldown_seconds", 8.0)))

    def _eligible(self, p: Person) -> bool:
        return not bool(self.cfg.get("require_named_face", True)) or bool(p.named and p.name and p.face_verified)

    def focus(self, people: list[Person], now: float) -> set[int]:
        """要優先處理的編號：已命名的人剛舉起前臂，或剛認到中指還在確認。"""
        min_conf = float(self.cfg.get("min_wrist_conf", 0.25))
        require_named = bool(self.cfg.get("require_named_face", True))
        raised = {p.number for p in people if p.number is not None and (p.named or not require_named)
                  and forearm_raised(p, min_conf)}
        self._raised_since = {n: self._raised_since.get(n, now) for n in raised}
        if not self.enabled or now - self._last_trigger_at < self._cooldown:
            return set()
        present = {p.number for p in people if p.named or not require_named}
        starts = [*self._raised_since.items(), *((n, ts) for n, ts in self._first_seen.items() if n in present)]
        return {n for n, ts in starts if now - ts <= FOCUS_SECONDS}

    def _checkable(self, people: list[Person]) -> list[Person]:
        skip_unnamed = bool(self.cfg.get("require_named_face", True)) and not self.show_skeleton
        return [p for p in people if p.number is not None and (p.named or not skip_unnamed)]

    def _clear_votes(self, numbers: set[int] | None = None) -> None:
        for n in list(self._votes) if numbers is None else numbers:
            self._votes.pop(n, None)
            self._first_seen.pop(n, None)
            self._wait_logged.discard(n)

    def _detect_all(self, image: np.ndarray, people: list[Person]) -> list[DetectedHand]:
        models = self._ensure_models()
        if models is None:
            return []
        min_wrist_conf = float(self.cfg.get("min_wrist_conf", 0.25))
        detected: list[DetectedHand] = []
        for p in people:
            person_hands: list[DetectedHand] = []
            for x0, y0, roi in hand_rois_for_person(image, p, min_wrist_conf=min_wrist_conf):
                for bbox, lm, conf in models.detect_hands(roi):
                    full_lm = lm.copy()
                    full_lm[:, 0] += x0
                    full_lm[:, 1] += y0
                    full_bbox = (bbox[0] + x0, bbox[1] + y0, bbox[2] + x0, bbox[3] + y0)
                    # 去重：兩個 ROI 抓到同一隻手時保留信心較高者
                    wrist_xy = full_lm[0, :2]
                    dup_idx = next(
                        (i for i, h in enumerate(person_hands) if float(np.linalg.norm(h.landmarks[0, :2] - wrist_xy)) < 32.0),
                        None,
                    )
                    hand = DetectedHand(
                        person_number=p.number,
                        bbox=full_bbox,
                        landmarks=full_lm,
                        conf=conf,
                        is_middle_finger=is_middle_finger(full_lm),
                    )
                    if dup_idx is None:
                        person_hands.append(hand)
                    elif conf > person_hands[dup_idx].conf:
                        person_hands[dup_idx] = hand
            detected.extend(person_hands)
        return detected

    def _evaluate_triggers(self, people: list[Person], now: float, checked: set[int]) -> list[GestureTrigger]:
        cooldown = self._cooldown
        display_sec = max(1.0, float(self.cfg.get("display_seconds", 6.0)))
        require_named = bool(self.cfg.get("require_named_face", True))

        active_numbers = {p.number for p in people if p.number is not None}
        self._hands = [h for h in self._hands if h.person_number in active_numbers]
        self._clear_votes(set(self._votes) - active_numbers)
        hits: dict[int, int] = {}
        for n, votes in list(self._votes.items()):
            self._votes[n] = votes = [v for v in votes if now - v[0] <= VOTE_TTL_SECONDS]
            hits[n] = sum(ok for _, ok in votes)
            if not hits[n]:
                self._clear_votes({n})
                self._votes[n] = votes
            elif n not in self._first_seen:
                self._first_seen[n] = next(ts for ts, ok in votes if ok)

        triggers: list[GestureTrigger] = []
        statuses: dict[int, PersonGestureStatus] = {}
        for p in people:
            if p.number is None:
                continue
            if not hits.get(p.number):
                statuses[p.number] = PersonGestureStatus()
                continue

            held = max(0.0, now - self._first_seen[p.number])
            enough = hits[p.number] >= VOTE_HITS
            eligible = (p.named and bool(p.name)) if require_named else True
            if not eligible:
                statuses[p.number] = PersonGestureStatus(gesture="middle_finger", hold_seconds=held, status="unnamed")
                continue
            if require_named and not p.face_verified:
                statuses[p.number] = PersonGestureStatus(gesture="middle_finger", hold_seconds=held, status="unverified")
                if enough and p.number not in self._wait_logged:
                    self._wait_logged.add(p.number)
                    log.info("中指手勢等待露臉確認：%s (#%s)", p.name, p.number)
                continue

            who_name = p.label
            if enough:
                latest_ok = p.number in checked and self._votes[p.number][-1][1]
                if latest_ok and now - self._last_trigger_at >= cooldown:
                    self._last_trigger_at = now
                    self._door_open_at = now
                    self._door_open_until = now + display_sec
                    self._door_open_by = who_name
                    trig = GestureTrigger(
                        timestamp=now,
                        person_number=p.number,
                        person_name=who_name,
                        face_id=p.face_id,
                        named=bool(p.named and p.name and p.face_verified),
                        first_seen=self._first_seen[p.number],
                    )
                    triggers.append(trig)
                    self._recent.insert(0, {
                        "timestamp": now,
                        "person_no": p.number,
                        "person_name": who_name,
                        "face_id": p.face_id,
                        "unlock": None,
                    })
                    self._recent = self._recent[:10]
                    log.info("中指手勢觸發：%s (#%s)，第一次認到後 %.1f 秒", who_name, p.number, held)
                # 只有在目前開門提示視窗內且觸發者為本人時才標 door_open，避免冷卻期誤顯示開門
                is_active_open = now <= self._door_open_until and self._door_open_by == who_name
                statuses[p.number] = PersonGestureStatus(
                    gesture="middle_finger",
                    hold_seconds=held,
                    status="door_open" if is_active_open else "holding",
                )
            else:
                statuses[p.number] = PersonGestureStatus(gesture="middle_finger", hold_seconds=held, status="holding")

        self._statuses = statuses
        return triggers

    def set_unlock(self, trigger: GestureTrigger, result: str) -> None:
        """記錄這次手勢實際開門的結果：pending、opened 或 failed；只在網頁顯示時為 None。"""
        for item in self._recent:
            if item["timestamp"] == trigger.timestamp:
                item["unlock"] = result

    @property
    def hands(self) -> list[DetectedHand]:
        return list(self._hands)

    def status_of(self, number: int) -> PersonGestureStatus:
        return self._statuses.get(number, PersonGestureStatus())

    def door_open_state(self, now: float) -> dict:
        active = now <= self._door_open_until and self._door_open_by is not None
        remaining = max(0.0, self._door_open_until - now) if active else 0.0
        return {
            "enabled": self.enabled,
            "show_skeleton": self.show_skeleton,
            "require_named_face": bool(self.cfg.get("require_named_face", True)),
            "unlock_door": bool(self.cfg.get("unlock_door", False)),
            "door_open": active,
            "door_open_by": self._door_open_by if active else None,
            "door_open_at": self._door_open_at,
            "unlock": self._recent[0]["unlock"] if active and self._recent else None,
            "door_open_remaining_s": round(remaining, 1),
            "hands_detected": len(self._hands),
            "middle_finger_detected": any(h.is_middle_finger for h in self._hands),
            "recent": list(self._recent),
        }

    def forget(self, numbers: set[int]) -> None:
        self._hands = [h for h in self._hands if h.person_number not in numbers]
        self._clear_votes(set(numbers))
        for n in numbers:
            self._statuses.pop(n, None)

    def reset(self) -> None:
        self._hands.clear()
        self._clear_votes()
        self._statuses.clear()


# ---------- 骨架繪製（身體 17 點 + 手部 21 點） ----------

def draw_pose_skeleton(image: np.ndarray, people: list[Person], kp_conf: float = 0.3) -> None:
    """在畫面上繪製 YOLO26-pose 的 17 點身體骨架。"""
    for p in people:
        kp = p.keypoints
        if kp is None or kp.shape[0] < 17:
            continue
        for a, b in POSE_CONNECTIONS:
            if kp[a, 2] >= kp_conf and kp[b, 2] >= kp_conf:
                pa = (int(kp[a, 0]), int(kp[a, 1]))
                pb = (int(kp[b, 0]), int(kp[b, 1]))
                cv2.line(image, pa, pb, (220, 200, 60), 2, cv2.LINE_AA)
        for idx in range(17):
            if kp[idx, 2] < kp_conf:
                continue
            pt = (int(kp[idx, 0]), int(kp[idx, 1]))
            # 手腕點畫稍大且亮色，方便確認手部 ROI 追蹤位置
            if idx in (L_WRIST, R_WRIST):
                cv2.circle(image, pt, 5, (0, 210, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(image, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hand_skeletons(image: np.ndarray, hands: list[DetectedHand]) -> None:
    """在畫面上繪製每隻手的 21 點骨架，中指額外高亮標示。"""
    for h in hands:
        x1, y1, x2, y2 = (int(v) for v in h.bbox)
        box_color = (60, 240, 120) if h.is_middle_finger else (255, 200, 40)
        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 2 if h.is_middle_finger else 1)

        pts = h.landmarks[:, :2]
        for a, b in HAND_CONNECTIONS:
            pa = (int(pts[a, 0]), int(pts[a, 1]))
            pb = (int(pts[b, 0]), int(pts[b, 1]))
            is_mid = (a, b) in MIDDLE_FINGER_CONNECTIONS
            if is_mid:
                color = (60, 255, 120) if h.is_middle_finger else (0, 180, 255)
                thickness = 3 if h.is_middle_finger else 2
            else:
                color = (255, 220, 60)
                thickness = 1
            cv2.line(image, pa, pb, color, thickness, cv2.LINE_AA)

        for idx in range(21):
            pt = (int(pts[idx, 0]), int(pts[idx, 1]))
            color = (60, 255, 120) if (h.is_middle_finger and idx in (9, 10, 11, 12)) else (255, 255, 255)
            cv2.circle(image, pt, 3 if idx in (4, 8, 12, 16, 20) else 2, color, -1, cv2.LINE_AA)

        if h.is_middle_finger:
            label = "MIDDLE FINGER"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th + 8, y1 - 6)
            cv2.rectangle(image, (x1, ly - th - 4), (x1 + tw + 6, ly + 4), (40, 180, 80), -1)
            cv2.putText(image, label, (x1 + 3, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
