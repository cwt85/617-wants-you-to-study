"""人臉自動歸人（v2：YuNet 偵測 + 512 維 ArcFace 特徵 + 防漂移比對）。

流程（每個人每 interval_seconds 試一次）：
1. 從骨架的頭部關鍵點（看不到就用框的上半部）切出頭部區域。
2. YuNet 偵測臉與 5 個關鍵點，濾掉過小、側臉、嚴重低頭與運動模糊的臉。
3. 5 點仿射對齊成 112x112，以 ArcFace 512 維（預設 `w600k_r50` 或 `w600k_mbf`；亦可切換舊版 SFace 128 維）抽特徵。
4. 防黑洞比對：
   - 同時檢查「Top-3 最像樣本平均」與「該人整體質心（Centroid）相似度」雙門檻，避免少數混入的髒樣本把其他人吸進去。
   - 檢查最高分與第二高分的安全差距（margin），太接近則觀望不硬猜。
   - 支援多幀一致確認（confirm_hits，預設 2 幀），避免單幀誤判即鎖定整段軌跡。
5. 認出後持續複查：
   - 追蹤器可能在兩人交錯時把編號接到另一人，所以認出後仍每 verify_seconds 秒比對一次臉。
   - 連續 MISMATCH_HITS 張臉都不像原本的人，就取消身分重新辨識。
   - 框重疊、追蹤編號改變或短暫消失後標成不確定，看到本人的臉才恢復；別的編號露臉認出是同一人時讓出身分。
6. 高門檻自動補樣本：
   - 仍會對已認出人員持續補存高品質樣本，但要求更高的質心／Top-3 相似度、臉部像素寬度與銳利度，防止特徵庫越用越髒。
7. 若切換特徵模型（例如從 128 維 SFace 升到 512 維 ArcFace），首次載入時會自動對現有 112x112 樣本重算 embedding。
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..types import L_EAR, L_EYE, L_SHOULDER, NOSE, R_EAR, R_EYE, R_SHOULDER, Person
from .store import FaceStore

log = logging.getLogger(__name__)

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
ARCFACE_PACKS = {
    "arcface_r50": (
        "w600k_r50.onnx",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    ),
    "arcface_mbf": (
        "w600k_mbf.onnx",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
    ),
}

# InsightFace / ArcFace 標準 112x112 五點對齊模板（右眼、左眼、鼻尖、右嘴角、左嘴角）
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


# arcface_r50 的特徵長度門檻：清楚的臉約 20 以上，誤偵測多在 15 以下
MIN_FEATURE_NORM = 15.0
MIN_PARTIAL_FEATURE_NORM = 20.0
MAX_MISSING_RATIO = 0.05


def missing_ratio(crop: np.ndarray) -> float:
    """對齊後超出原圖而補黑的比例：與邊緣相連的全黑區塊。"""
    h, w = crop.shape[:2]
    _, _, stats, _ = cv2.connectedComponentsWithStats((crop.max(axis=2) < 8).astype(np.uint8))
    edge = [a for x, y, bw, bh, a in stats[1:] if x == 0 or y == 0 or x + bw == w or y + bh == h]
    return float(sum(edge)) / (h * w)


def align_face_112(image: np.ndarray, face: np.ndarray) -> np.ndarray:
    """依 YuNet 的 5 個臉部關鍵點做相似變換，對齊裁切成標準 112x112 影像。"""
    src = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
    mat, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
    if mat is None:
        x, y, w, h = (int(v) for v in face[:4])
        ih, iw = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + max(1, w)), min(ih, y + max(1, h))
        roi = image[y1:y2, x1:x2]
        return cv2.resize(roi, (112, 112)) if roi.size > 0 else np.zeros((112, 112, 3), np.uint8)
    return cv2.warpAffine(image, mat, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def crop_sharpness(crop: np.ndarray) -> float:
    """計算對齊後 112x112 臉部中心區域的 Laplacian 方差銳利度（忽略四周黑邊）。"""
    if crop is None or crop.size == 0:
        return 0.0
    h, w = crop.shape[:2]
    roi = crop[h // 7 : h - h // 7, w // 7 : w - w // 7] if h >= 28 and w >= 28 else crop
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> None:
    log.info("下載人臉模型 %s", dest.name)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _download_from_zip(zip_url: str, member_name: str, dest: Path, timeout: float = 60.0) -> None:
    log.info("下載並解壓縮人臉特徵模型 %s", dest.name)
    zip_tmp = dest.with_suffix(".zip.part")
    part = dest.with_suffix(".onnx.part")
    try:
        with urllib.request.urlopen(zip_url, timeout=timeout) as resp, zip_tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        with zipfile.ZipFile(zip_tmp) as zf:
            match = next((n for n in zf.namelist() if n.endswith(member_name)), None)
            if match is None:
                raise RuntimeError(f"壓縮檔中找不到 {member_name}")
            part.write_bytes(zf.read(match))
        part.rename(dest)
    finally:
        zip_tmp.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


@dataclass
class FaceHit:
    embedding: np.ndarray   # 已正規化特徵向量（512 維或 128 維）
    quality: float          # 0~1
    crop: np.ndarray        # 對齊後的臉部照片（112x112）
    face_px: float = 0.0    # 原始畫面中的臉部像素寬度
    sharpness: float = 0.0  # 對齊臉部的 Laplacian 銳利度


class FaceModels:
    """YuNet 偵測 + ArcFace（512 維，預設）或 SFace（128 維）特徵抽取。"""

    def __init__(self, model_dir: Path, det_score: float = 0.75, recognizer: str = "arcface_r50"):
        model_dir.mkdir(parents=True, exist_ok=True)
        self.recognizer_type = (recognizer or "arcface_r50").strip().lower()
        self._net_lock = threading.Lock()

        det_path = model_dir / YUNET_URL.rsplit("/", 1)[1]
        if not det_path.exists():
            _download_file(YUNET_URL, det_path)
        self.detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), det_score)

        self._sface = None
        self._arcface = None
        if self.recognizer_type in ARCFACE_PACKS:
            filename, zip_url = ARCFACE_PACKS[self.recognizer_type]
            rec_path = model_dir / filename
            if not rec_path.exists():
                _download_from_zip(zip_url, filename, rec_path)
            self._arcface = cv2.dnn.readNet(str(rec_path))
            self.embedding_dim = 512
        else:
            rec_path = model_dir / SFACE_URL.rsplit("/", 1)[1]
            if not rec_path.exists():
                _download_file(SFACE_URL, rec_path)
            self._sface = cv2.FaceRecognizerSF.create(str(rec_path), "")
            self.embedding_dim = 128
            self.recognizer_type = "sface"

    def detect(self, image: np.ndarray) -> np.ndarray:
        """回傳 (N, 15)：x, y, w, h, 5 個特徵點 (x, y), 分數。"""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def embed_crop(self, crop: np.ndarray) -> np.ndarray:
        """對已對齊的 112x112 臉部圖抽 L2 正規化特徵向量。"""
        feat = self._raw_feature(crop)
        return feat / (float(np.linalg.norm(feat)) + 1e-9)

    def embed_face(self, crop: np.ndarray) -> np.ndarray | None:
        """同 embed_crop，但看起來不是清楚的臉時回傳 None。

        後腦勺、紙箱等誤偵測的特徵長度明顯較短；對齊後缺一塊的圖多半也不是正臉，門檻更高。
        """
        feat = self._raw_feature(crop)
        norm = float(np.linalg.norm(feat))
        if self.recognizer_type == "arcface_r50":
            partial = missing_ratio(crop) > MAX_MISSING_RATIO
            if norm < (MIN_PARTIAL_FEATURE_NORM if partial else MIN_FEATURE_NORM):
                return None
        return feat / (norm + 1e-9)

    def _raw_feature(self, crop: np.ndarray) -> np.ndarray:
        if crop.shape[:2] != (112, 112):
            crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
        with self._net_lock:
            if self._arcface is not None:
                blob = cv2.dnn.blobFromImage(
                    crop,
                    scalefactor=1.0 / 127.5,
                    size=(112, 112),
                    mean=(127.5, 127.5, 127.5),
                    swapRB=True,
                )
                self._arcface.setInput(blob)
                feat = self._arcface.forward().flatten().astype(np.float32)
            else:
                feat = self._sface.feature(crop).flatten().astype(np.float32)  # type: ignore[union-attr]
        return feat

    def align(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """對齊並裁切成 112x112 臉部圖（便宜操作，可先做銳利度過濾再推論特徵）。"""
        if self._sface is not None:
            return self._sface.alignCrop(image, face)
        return align_face_112(image, face)

    def embed(self, image: np.ndarray, face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        crop = self.align(image, face)
        return self.embed_crop(crop), crop


def face_quality(
    face: np.ndarray,
    min_px: float,
    min_eye_ratio: float = 0.3,
    min_frontal: float = 0.5,
    min_pitch: float = 0.25,
) -> float:
    """分數 × 大小 × 正面程度 × 俯仰對稱度；側臉或嚴重低頭直接算 0。

    從高處斜拍，側臉與嚴重低頭的特徵不可靠，容易把不同人歸成同一人：
    - 兩眼距離至少是臉寬的 min_eye_ratio（擋側臉）
    - 鼻子在兩眼水平中間附近（frontal 越接近 1 越正）
    - 鼻子在眼睛與嘴角之間的合理垂直位置（擋嚴重低頭／抬頭）
    """
    w = float(face[2])
    if w < min_px:
        return 0.0
    re, le, nose = face[4:6], face[6:8], face[8:10]
    rm, lm = face[10:12], face[12:14]
    eye_dist = float(np.linalg.norm(le - re))
    if eye_dist < 1 or eye_dist / w < min_eye_ratio:
        return 0.0
    frontal = max(0.0, 1.0 - abs(float(nose[0] - (re[0] + le[0]) / 2)) / eye_dist)
    if frontal < min_frontal:
        return 0.0

    # 上下俯仰檢查：正常正臉鼻尖位於眼線與嘴線之間約 0.45~0.60 處
    eye_y = (float(re[1]) + float(le[1])) / 2.0
    mouth_y = (float(rm[1]) + float(lm[1])) / 2.0
    face_v = mouth_y - eye_y
    if face_v < max(2.0, eye_dist * 0.35):
        return 0.0
    nose_ratio = (float(nose[1]) - eye_y) / face_v
    if nose_ratio < 0.18 or nose_ratio > 0.85:
        return 0.0
    pitch = max(0.0, 1.0 - abs(nose_ratio - 0.52) / 0.42)
    if pitch < min_pitch:
        return 0.0

    size = min(1.0, w / (min_px * 2.5))
    return float(face[14]) * size * frontal * (0.6 + 0.4 * pitch)


def head_crop(image: np.ndarray, p: Person) -> tuple[np.ndarray, float] | None:
    """切出頭部附近的正方形區域，回傳 (影像, 放大倍率)。"""
    h, w = image.shape[:2]
    kp = p.keypoints
    x1, y1, x2, y2 = p.xyxy
    pts = [kp[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if kp[i, 2] >= 0.3]
    if pts:
        cx, cy = np.mean(pts, axis=0)
        size = (x2 - x1) * 0.6
        if kp[L_SHOULDER, 2] >= 0.3 and kp[R_SHOULDER, 2] >= 0.3:
            size = max(size, float(np.linalg.norm(kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2])) * 1.4)
    else:
        cx, cy = (x1 + x2) / 2, y1 + (y2 - y1) * 0.2
        size = (x2 - x1) * 0.8
    size = max(size, 48.0)
    ax, ay = int(max(0, cx - size / 2)), int(max(0, cy - size / 2))
    bx, by = int(min(w, cx + size / 2)), int(min(h, cy + size / 2))
    if bx - ax < 24 or by - ay < 24:
        return None
    crop = image[ay:by, ax:bx]
    # 臉通常只有幾十 px，放大一點偵測比較穩
    scale = 2.0 if crop.shape[1] < 200 else 1.0
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop, scale


def _centroid(feats: np.ndarray) -> np.ndarray:
    c = feats.mean(axis=0).astype(np.float32)
    norm = float(np.linalg.norm(c))
    return c / norm if norm > 1e-9 else c


def _score_against(feats: np.ndarray, centroid: np.ndarray, emb: np.ndarray) -> tuple[float, float, float, float]:
    """回傳 (combined_score, top3_sim, centroid_sim, median_sim)。"""
    sims = feats @ emb
    top3 = float(np.sort(sims)[::-1][:3].mean())
    csim = float(centroid @ emb)
    med = float(np.median(sims))
    return 0.4 * top3 + 0.3 * csim + 0.3 * med, top3, csim, med


@dataclass
class _Track:
    """當天某個編號的狀態。"""

    person_id: int | None = None
    last_try: float = float("-inf")
    last_learn: float = float("-inf")
    last_seen: float = float("-inf")
    confirmed_at: float = float("-inf")  # 最近一次用臉確認是本人；交錯或跟丟後歸零
    track_id: int | None = None
    mismatches: int = 0
    face_at: float = float("-inf")  # 最近一次看到本人的臉；框重疊時不歸零
    disturbed: bool = False         # 交錯或中斷過，之後還沒看到本人的臉
    uncertain: bool = False
    pending: list[tuple[float, FaceHit]] = field(default_factory=list)  # (ts, hit) 建新代號用
    match_votes: list[tuple[int, float, FaceHit]] = field(default_factory=list)  # 多幀比對確認票


MISMATCH_SIMILARITY = 0.30  # 同一人的臉幾乎都高於此值，不同人幾乎都低於此值
MISMATCH_HITS = 2
VERIFIED_SECONDS = 8.0      # 確認過的臉在這段時間內可用來開門
MAX_UNSEEN_SECONDS = 1.0    # 中斷更久再出現，視為可能換了人
MAX_STALL_SECONDS = 3.0     # 整個分析停頓超過此值（例如串流斷線），視為可能換了人
CAPTURE_BUDGET_SECONDS = 0.1  # 每張畫面花在取臉部特徵的時間上限，輪不到的人下一張再看
CROSSING_GRACE_SECONDS = 1.5  # 框持續重疊時，剛看到本人的臉，在這段時間內仍算確定
OVERLAP_RATIO = 0.15        # 兩人的框重疊超過較小框的這個比例，視為可能交換編號


def _overlapping(people: list[Person]) -> set[int]:
    """回傳與別人的框重疊的編號。"""
    out: set[int] = set()
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            w = min(a.xyxy[2], b.xyxy[2]) - max(a.xyxy[0], b.xyxy[0])
            h = min(a.xyxy[3], b.xyxy[3]) - max(a.xyxy[1], b.xyxy[1])
            if w <= 0 or h <= 0:
                continue
            small = min((p.xyxy[2] - p.xyxy[0]) * (p.xyxy[3] - p.xyxy[1]) for p in (a, b))
            if w * h > small * OVERLAP_RATIO:
                out |= {n for n in (a.number, b.number) if n is not None}
    return out


class FaceIdentifier:
    def __init__(
        self,
        cfg: dict | None,
        store: FaceStore | None,
        models_factory: Callable[[], FaceModels] | None = None,
        on_identified: Callable[[int, int, str], None] | None = None,
        focus: Callable[[list[Person], float], set[int]] | None = None,
    ):
        """on_identified(編號, person_id, 顯示名稱)：某個編號第一次認出是誰時呼叫（補事件紀錄用）。

        focus(人員, 時間)：正在比手勢的編號；這時只看還沒確認身分的那個人，其他人的臉延後。
        """
        self.focus = focus
        self.cfg = dict(cfg or {})
        self.store = store
        self._factory = models_factory
        self._models: FaceModels | None = None
        self._failed = False
        self._reembed_checked = False
        self.on_identified = on_identified
        self._tracks: dict[int, _Track] = {}
        self._last_numbers: set[int] = set()  # 上一張分析的畫面裡有哪些編號
        self._gallery: dict[int, np.ndarray] = {}
        self._centroids: dict[int, np.ndarray] = {}
        self._names: dict[int, str] = {}
        self._named_ids: set[int] = set()
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        if self.store is not None:
            self.reload()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return bool(self.cfg.get("enabled")) and self.store is not None and not self._failed

    def update_config(self, cfg: dict) -> None:
        new_cfg = dict(cfg or {})
        with self._lock:
            old_rec = str(self.cfg.get("recognizer") or "arcface_r50").strip().lower()
            new_rec = str(new_cfg.get("recognizer") or "arcface_r50").strip().lower()
            self.cfg = new_cfg
            swap_model = old_rec != new_rec and self._factory is None
        if swap_model:
            with self._model_lock:
                self._models = None
                self._reembed_checked = False
            with self._lock:
                self._failed = False

    def reload(self, reset_person_ids: set[int] | None = None) -> None:
        """資料庫改過（改名、合併、拆分、移轉、刪除）之後重新載入；受影響的人員讓當天編號重新比對。"""
        gallery, names = self.store.gallery()
        named_ids = self.store.named_ids() if hasattr(self.store, "named_ids") else set()
        centroids = {pid: _centroid(feats) for pid, feats in gallery.items()}
        with self._lock:
            self._gallery = gallery
            self._centroids = centroids
            self._names = names
            self._named_ids = named_ids
            for t in self._tracks.values():
                if t.person_id is not None and (
                    t.person_id not in names or (reset_person_ids and t.person_id in reset_person_ids)
                ):
                    t.person_id = None
                    t.match_votes.clear()

    def reset(self) -> None:
        """每日編號歸零時清空編號對應。"""
        with self._lock:
            self._tracks.clear()

    def forget(self, numbers: set[int]) -> None:
        with self._lock:
            for n in numbers:
                self._tracks.pop(n, None)

    # ---------- 主流程 ----------
    def identify(self, image: np.ndarray, people: list[Person], now: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            cfg = dict(self.cfg)
        interval = float(cfg.get("interval_seconds", 0.5))
        resample = float(cfg.get("resample_seconds", 10))
        verify = float(cfg.get("verify_seconds", 2))
        crossed = _overlapping(people)

        # 第一段：先填入本幀已知人臉，並記錄同幀已佔用的 person_id 防止多人互搶同一身分
        used_pids: set[int] = set()
        candidates: list[tuple[Person, _Track, int | None]] = []
        with self._lock:
            for p in people:
                if p.number is None:
                    continue
                t = self._tracks.setdefault(p.number, _Track())
                known = t.person_id
                limit = MAX_STALL_SECONDS if p.number in self._last_numbers else MAX_UNSEEN_SECONDS
                interrupted = p.track_id != t.track_id or now - t.last_seen > limit
                t.track_id, t.last_seen = p.track_id, now
                if interrupted:
                    t.face_at = float("-inf")
                if interrupted or p.number in crossed:
                    t.confirmed_at = float("-inf")
                    t.disturbed = True
                t.uncertain = known is not None and t.disturbed and not (
                    p.number in crossed and now - t.face_at <= CROSSING_GRACE_SECONDS)
                if known is not None:
                    p.face_id, p.name = known, self._names.get(known)
                    p.named = known in self._named_ids
                    p.uncertain = t.uncertain
                    if not t.uncertain:
                        used_pids.add(known)
                p.face_verified = known is not None and now - t.confirmed_at <= VERIFIED_SECONDS
                candidates.append((p, t, known))
            self._last_numbers = {p.number for p in people if p.number is not None}
        focus = self.focus(people, now) if self.focus else set()
        started = time.perf_counter()

        # 第二段：擷取本幀需嘗試辨識的臉；已知者視高門檻補樣本，未知者做防黑洞比對
        unknown_hits: list[tuple[Person, _Track, FaceHit]] = []
        for p, t, known in sorted(candidates, key=lambda c: c[1].last_try):
            if focus:
                wait = 0.0 if p.number in focus and not p.face_verified else float("inf")
            else:
                wait = verify if p.face_verified else interval
            if now - t.last_try < wait or wait == float("inf"):
                continue
            if time.perf_counter() - started > CAPTURE_BUDGET_SECONDS:
                break
            t.last_try = now
            hit = self._capture(image, p)
            if hit is None:
                continue
            if known is not None and self._still_same(p, t, hit, now):
                if not t.uncertain:
                    used_pids.add(known)
                if now - t.last_learn >= resample:
                    t.last_learn = now
                    self._learn_known(t, hit, now)
            else:
                used_pids.discard(known)
                unknown_hits.append((p, t, hit))

        if not unknown_hits:
            return

        threshold = float(cfg.get("match_threshold", 0.45))
        centroid_threshold = float(cfg.get("centroid_threshold", 0.42))
        margin = float(cfg.get("match_margin", 0.05))
        confirm_hits = max(1, int(cfg.get("confirm_hits", 1)))
        confirm_window = float(cfg.get("confirm_window_seconds", 10.0))

        with self._lock:
            gallery_items = [
                (pid, feats, self._centroids[pid])
                for pid, feats in self._gallery.items()
                if pid in self._centroids
            ]

        # 針對每個未知臉計算對全體 gallery 的雙門檻（Top-3 + 質心／中位數）分數與 Margin
        pairs: list[tuple[float, int, int]] = []
        skip_learn_new: set[int] = set()  # 已命中已佔用者、模糊拉鋸、或正在多幀確認中的臉，不得拿去建新代號
        for idx, (_, _, hit) in enumerate(unknown_hits):
            scored_all: list[tuple[float, float, float, float, int]] = []
            for pid, feats, cent in gallery_items:
                if feats.shape[1] != hit.embedding.shape[0]:
                    continue
                combined, top3, csim, med = _score_against(feats, cent, hit.embedding)
                scored_all.append((combined, top3, csim, med, pid))
            if not scored_all:
                continue
            scored_all.sort(key=lambda x: x[0], reverse=True)
            best_combined, best_top3, best_csim, best_med, best_pid = scored_all[0]
            second_combined = scored_all[1][0] if len(scored_all) >= 2 else -1.0

            # 雙門檻：Top-3 達標，且整體質心與中位數皆不低於防黑洞下限
            passes = best_top3 >= threshold and best_csim >= centroid_threshold and best_med >= (centroid_threshold - 0.06)
            if not passes:
                # 若很接近某人（只差一點點）也先觀望，避免同一人因為一張差一點的臉被拆成新人
                if best_top3 >= threshold * 0.92 and best_csim >= centroid_threshold * 0.90:
                    skip_learn_new.add(idx)
                continue

            # Margin 保護：第一名與第二名差距太小代表模稜兩可，不硬猜也不建新人
            if len(scored_all) >= 2 and (best_combined - second_combined) < margin:
                skip_learn_new.add(idx)
                continue

            if best_pid in used_pids:
                skip_learn_new.add(idx)
            else:
                pairs.append((best_combined, idx, best_pid))

        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_idxs: set[int] = set()
        for _, idx, pid in pairs:
            if idx in matched_idxs:
                continue
            if pid in used_pids:
                skip_learn_new.add(idx)
                continue
            p, t, hit = unknown_hits[idx]
            if confirm_hits <= 1:
                if self._assign(p, t, pid, now, [hit], is_new=False):
                    matched_idxs.add(idx)
                    used_pids.add(pid)
            else:
                # 要求連續命中同一人才累計（若中間改命中不同人則重置計數，防止 A-B-A 誤鎖定）
                with self._lock:
                    valid_votes = [(vp, vt, vh) for vp, vt, vh in t.match_votes if now - vt <= confirm_window]
                    if valid_votes and valid_votes[-1][0] != pid:
                        valid_votes = []
                    valid_votes.append((pid, now, hit))
                    t.match_votes = valid_votes[-6:]
                    ready_votes = [vh for vp, _, vh in t.match_votes if vp == pid] if len(t.match_votes) >= confirm_hits else None
                    if ready_votes is not None:
                        t.match_votes.clear()
                skip_learn_new.add(idx)
                if ready_votes is not None and self._assign(p, t, pid, now, ready_votes, is_new=False):
                    matched_idxs.add(idx)
                    used_pids.add(pid)

        for idx, (p, t, hit) in enumerate(unknown_hits):
            if idx not in matched_idxs and idx not in skip_learn_new:
                self._learn_new(p, t, hit, now, threshold, confirm_window)

        for p, t, _ in candidates:
            if t.person_id is None and p.face_id is not None:  # 身分被露臉的本人收回
                p.face_id, p.name, p.named, p.face_verified, p.uncertain = None, None, False, False, False

    def _ensure_models(self) -> FaceModels | None:
        with self._model_lock:
            if self._models is None and not self._failed:
                try:
                    self._models = (self._factory or self._default_models)()
                except Exception as exc:
                    log.error("人臉模型載入失敗，停用人臉歸人：%s", exc)
                    with self._lock:
                        self._failed = True
                    return None

            if self._models is not None and not self._reembed_checked and self.store is not None:
                self._reembed_checked = True
                expected_dim = getattr(self._models, "embedding_dim", None)
                embed_crop = getattr(self._models, "embed_crop", None)
                if expected_dim and embed_crop and hasattr(self.store, "embedding_dims"):
                    dims = self.store.embedding_dims()
                    if dims and dims != {expected_dim}:
                        log.info("偵測到特徵庫維度 %s 與目前模型維度 %d 不同，自動重算現有樣本", sorted(dims), expected_dim)
                        self.store.reembed_all(embed_crop, expected_dim=expected_dim)
                        self.reload()
            return self._models

    def _default_models(self) -> FaceModels:
        with self._lock:
            cfg = dict(self.cfg)
        raw_dir = Path(cfg.get("model_dir", "models"))
        if not raw_dir.is_absolute():
            raw_dir = Path(__file__).resolve().parents[2] / raw_dir
        return FaceModels(
            raw_dir,
            det_score=float(cfg.get("det_score", 0.75)),
            recognizer=str(cfg.get("recognizer", "arcface_r50")),
        )

    def _capture(self, image: np.ndarray, p: Person) -> FaceHit | None:
        models = self._ensure_models()
        if models is None:
            return None
        cut = head_crop(image, p)
        if cut is None:
            return None
        crop, scale = cut
        faces = models.detect(crop)
        if len(faces) == 0:
            return None
        with self._lock:
            cfg = dict(self.cfg)
        min_px = float(cfg.get("min_face_px", 28)) * scale  # 設定值是原始畫面的像素
        eye = float(cfg.get("min_eye_ratio", 0.3))
        frontal = float(cfg.get("min_frontal", 0.5))
        min_pitch = float(cfg.get("min_pitch", 0.25))
        min_quality = float(cfg.get("min_quality", 0.4))
        min_sharp = float(cfg.get("min_sharpness", 0.0))
        ch, cw = crop.shape[:2]
        cx0, cy0 = cw / 2.0, ch / 2.0
        # 多人並肩或重疊時，排除掉落在頭部裁切邊緣的旁人臉，並優先挑接近中心的臉
        scored: list[tuple[float, float, np.ndarray]] = []
        for f in faces:
            q = face_quality(f, min_px, eye, frontal, min_pitch)
            if q < min_quality:
                continue
            fcx = float(f[0] + f[2] / 2.0)
            fcy = float(f[1] + f[3] / 2.0)
            dx = abs(fcx - cx0) / max(cw, 1.0)
            dy = abs(fcy - cy0) / max(ch, 1.0)
            if dx > 0.42 or dy > 0.42:
                continue
            dist_norm = (dx * dx + dy * dy) ** 0.5
            scored.append((q * max(0.2, 1.0 - dist_norm), q, f))
        if not scored:
            return None
        _, quality, best = max(scored, key=lambda item: item[0])

        # 先做對齊與銳利度檢查，模糊臉直接丟棄，省下 ~100ms ArcFace 推論
        if hasattr(models, "align") and hasattr(models, "embed_crop"):
            aligned = models.align(crop, best)
            sharp = crop_sharpness(aligned)
            if min_sharp > 0 and sharp < min_sharp:
                return None
            emb = getattr(models, "embed_face", models.embed_crop)(aligned)
            if emb is None:
                return None
        else:
            emb, aligned = models.embed(crop, best)
            sharp = crop_sharpness(aligned)
            if min_sharp > 0 and sharp < min_sharp:
                return None
        face_px = float(best[2]) / scale
        return FaceHit(emb, quality, aligned, face_px=face_px, sharpness=sharp)

    def _can_auto_learn(
        self,
        pid: int,
        hit: FaceHit,
        precomputed: tuple[float, float, float] | None = None,
    ) -> bool:
        """高門檻自動補存檢核：只有極高相似度＋高畫質＋夠清晰的正臉才允許寫回資料庫。"""
        with self._lock:
            cfg = dict(self.cfg)
            feats = self._gallery.get(pid)
            cent = self._centroids.get(pid)
        if feats is None or cent is None or feats.shape[1] != hit.embedding.shape[0]:
            return False

        match_th = float(cfg.get("match_threshold", 0.45))
        cent_th = float(cfg.get("centroid_threshold", 0.42))
        learn_threshold = float(cfg.get("learn_threshold", max(0.56, match_th + 0.12)))
        learn_centroid = float(cfg.get("learn_centroid_threshold", max(0.50, cent_th + 0.12)))
        learn_min_q = float(cfg.get("learn_min_quality", max(0.68, float(cfg.get("min_quality", 0.4)))))
        learn_min_px = float(cfg.get("learn_min_face_px", max(34.0, float(cfg.get("min_face_px", 28)))))
        learn_min_sharp = float(cfg.get("learn_min_sharpness", float(cfg.get("min_sharpness", 0.0))))

        if hit.quality < learn_min_q:
            return False
        if hit.face_px > 0 and hit.face_px < learn_min_px:
            return False
        if learn_min_sharp > 0 and hit.sharpness < learn_min_sharp:
            return False

        if precomputed is not None:
            top3, csim, med = precomputed
        else:
            _, top3, csim, med = _score_against(feats, cent, hit.embedding)
        return top3 >= learn_threshold and csim >= learn_centroid and med >= (learn_centroid - 0.06)

    def _still_same(self, p: Person, t: _Track, hit: FaceHit, now: float) -> bool:
        """複查已認出的人；連續幾張臉都不像時取消身分並回傳 False。"""
        with self._lock:
            pid = t.person_id
            feats = self._gallery.get(pid)
            cent = self._centroids.get(pid)
            threshold = float(self.cfg.get("match_threshold", 0.45))
            centroid_threshold = float(self.cfg.get("centroid_threshold", 0.42))
        if feats is None or cent is None or feats.shape[1] != hit.embedding.shape[0]:
            return True
        _, top3, csim, med = _score_against(feats, cent, hit.embedding)
        if top3 >= threshold and csim >= centroid_threshold and med >= centroid_threshold - 0.06:
            was_uncertain = t.uncertain
            self._mark_confirmed(p, t, now)
            if was_uncertain and self.on_identified:  # 不確定期間的紀錄只有編號，補上名字
                self.on_identified(p.number, pid, p.name)
            return True
        t.confirmed_at = float("-inf")
        p.face_verified = False
        if top3 >= MISMATCH_SIMILARITY:
            return True
        t.mismatches += 1
        t.face_at, t.disturbed, t.uncertain = float("-inf"), True, True
        p.uncertain = True
        if t.mismatches < MISMATCH_HITS:
            return True
        with self._lock:
            old = self._names.get(pid)
            self._release(t)
        p.face_id, p.name, p.named, p.uncertain = None, None, False, False
        log.info("編號 #%s 的臉不是 %s，重新辨識", p.number, old)
        return False

    @staticmethod
    def _mark_confirmed(p: Person, t: _Track, now: float) -> None:
        t.confirmed_at = t.face_at = now
        t.mismatches, t.disturbed, t.uncertain = 0, False, False
        p.face_verified, p.uncertain = True, False

    @staticmethod
    def _release(t: _Track) -> None:
        t.person_id, t.mismatches, t.uncertain = None, 0, False
        t.match_votes.clear()
        t.pending.clear()

    def _learn_known(self, t: _Track, hit: FaceHit, now: float) -> None:
        with self._lock:
            pid = t.person_id
            cfg = dict(self.cfg)
            feats = self._gallery.get(pid) if pid is not None else None
            cent = self._centroids.get(pid) if pid is not None else None
        if pid is None or feats is None or cent is None or feats.shape[1] != hit.embedding.shape[0]:
            return

        threshold = float(cfg.get("match_threshold", 0.45))
        centroid_threshold = float(cfg.get("centroid_threshold", 0.42))
        _, top3, csim, med = _score_against(feats, cent, hit.embedding)
        # 只要仍符合辨識門檻就更新 last_seen；但只有通過高門檻 _can_auto_learn 才把新臉存進樣本庫
        if top3 >= threshold and csim >= centroid_threshold and med >= (centroid_threshold - 0.06):
            self.store.touch(pid, now)
            if self._can_auto_learn(pid, hit, precomputed=(top3, csim, med)):
                self._add_sample(pid, now, hit)

    def _learn_new(
        self,
        p: Person,
        t: _Track,
        hit: FaceHit,
        now: float,
        threshold: float,
        confirm_window: float = 10.0,
    ) -> None:
        with self._lock:
            cfg = dict(self.cfg)
            # 若此編號目前已有未過期的比對投票（正在多幀確認某既有人員），暫不建立新代號
            has_votes = any(now - vt <= confirm_window for _, vt, _ in t.match_votes)
        if has_votes:
            return

        # 建新代號採用與辨識一致的清晰與臉寬門檻（可單獨設 new_min_*），避免遠處新成員永遠無法建檔
        new_min_px = float(cfg.get("new_min_face_px", float(cfg.get("min_face_px", 28))))
        new_min_sharp = float(cfg.get("new_min_sharpness", float(cfg.get("min_sharpness", 0.0))))
        if hit.face_px > 0 and hit.face_px < new_min_px:
            return
        if new_min_sharp > 0 and hit.sharpness < new_min_sharp:
            return

        pending_ttl = float(cfg.get("pending_ttl_seconds", 30.0))
        with self._lock:
            t.pending = [(ts, h) for ts, h in t.pending if now - ts <= pending_ttl]
            t.pending.append((now, hit))
            t.pending = t.pending[-5:]
            if len(t.pending) < 2:
                return
            embs = np.stack([h.embedding for _, h in t.pending])
            sims = embs @ embs.T
            i, j = np.unravel_index(np.argmax(sims - np.eye(len(embs)) * 2), sims.shape)
            new_threshold = float(cfg.get("new_person_threshold", max(threshold, 0.45)))
            if sims[i, j] < new_threshold:
                return
            hits = [t.pending[int(i)][1], t.pending[int(j)][1]]
            t.pending.clear()

        new_id, code = self.store.create_person(now)
        with self._lock:
            self._names[new_id] = code
        self._assign(p, t, new_id, now, hits, is_new=True)
        log.info("新的人臉代號 %s（編號 #%s）", code, p.number)

    def _assign(
        self,
        p: Person,
        t: _Track,
        pid: int,
        now: float,
        hits: list[FaceHit],
        *,
        is_new: bool = False,
    ) -> bool:
        with self._lock:
            # 鎖內二次確認該人員未被並行刪除／併掉，避免把追蹤鎖到幽靈 ID
            if pid not in self._names:
                return False
            for other in self._tracks.values():
                if other is not t and other.person_id == pid and other.uncertain:
                    self._release(other)
            t.person_id, t.last_learn = pid, now
            self._mark_confirmed(p, t, now)
            name = self._names[pid]
            is_named = pid in self._named_ids
        if is_new:
            for h in hits:
                self._add_sample(pid, now, h)
        else:
            # 既有人員：只在通過高門檻自動補存檢核時才寫入新樣本，避免邊界分數污染資料庫
            saved = False
            for h in hits:
                if self._can_auto_learn(pid, h):
                    self._add_sample(pid, now, h)
                    saved = True
            if not saved:
                self.store.touch(pid, now)
        p.face_id, p.name, p.named = pid, name, is_named
        if self.on_identified:
            self.on_identified(p.number, pid, name)
        return True

    def _add_sample(self, pid: int, now: float, hit: FaceHit) -> None:
        self.store.add_sample(pid, now, hit.quality, hit.embedding, hit.crop)
        # 同步資料庫淘汰低品質樣本後的實際特徵矩陣，確保記憶體質心與 DB 完全一致
        refreshed = self.store.person_embeddings(pid) if hasattr(self.store, "person_embeddings") else None
        with self._lock:
            if refreshed is not None:
                self._gallery[pid] = refreshed
                self._centroids[pid] = _centroid(refreshed)
            else:
                old = self._gallery.get(pid)
                updated = hit.embedding[None] if old is None or old.shape[1] != hit.embedding.shape[0] else np.vstack([old, hit.embedding])[-30:]
                self._gallery[pid] = updated
                self._centroids[pid] = _centroid(updated)

    def name_of(self, number: int) -> tuple[int | None, str | None]:
        with self._lock:
            t = self._tracks.get(number)
            pid = t.person_id if t and not t.uncertain else None
            return pid, self._names.get(pid) if pid is not None else None
