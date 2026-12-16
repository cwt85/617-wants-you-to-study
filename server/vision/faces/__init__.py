"""人臉自動歸人（規格 2.3）。

流程（每個人每 interval_seconds 試一次）：
1. 從骨架的頭部關鍵點（看不到就用框的上半部）切出頭部區域。
2. YuNet 偵測臉，分數、大小、正面程度不夠就跳過。
3. SFace 抽 128 維特徵，和已知的人比對（餘弦相似度取該人最像的幾張樣本平均）：
   - 夠像 → 當天這個編號就是這個人。
   - 都不像 → 先暫存；同一個編號累積到兩張彼此相像的臉，才建立新代號（P001…），避免一張爛臉就多一個人。
4. 認出後，之後仍會定期補存樣本（要和這個人夠像才收），樣本越多越穩定。

模型：OpenCV Zoo 的 YuNet（MIT）與 SFace（Apache-2.0），第一次使用時下載到 model_dir。
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..types import L_EAR, L_EYE, L_SHOULDER, NOSE, R_EAR, R_EYE, R_SHOULDER, Person
from .store import FaceStore

log = logging.getLogger(__name__)

MODEL_URLS = {
    "detector": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "recognizer": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


@dataclass
class FaceHit:
    embedding: np.ndarray   # 128 維，已正規化
    quality: float          # 0~1
    crop: np.ndarray        # 對齊後的臉部照片（112x112）


class FaceModels:
    """YuNet 偵測 + SFace 特徵。"""

    def __init__(self, model_dir: Path, det_score: float = 0.75):
        model_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for key, url in MODEL_URLS.items():
            path = model_dir / url.rsplit("/", 1)[1]
            if not path.exists():
                log.info("下載人臉模型 %s", path.name)
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.rename(path)
            paths[key] = str(path)
        self.detector = cv2.FaceDetectorYN.create(paths["detector"], "", (320, 320), det_score)
        self.recognizer = cv2.FaceRecognizerSF.create(paths["recognizer"], "")

    def detect(self, image: np.ndarray) -> np.ndarray:
        """回傳 (N, 15)：x, y, w, h, 5 個特徵點 (x, y), 分數。"""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def embed(self, image: np.ndarray, face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        crop = self.recognizer.alignCrop(image, face)
        feat = self.recognizer.feature(crop).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9), crop


def face_quality(face: np.ndarray, min_px: float, min_eye_ratio: float = 0.3, min_frontal: float = 0.5) -> float:
    """分數 × 大小 × 正面程度；側臉直接算 0。

    從高處斜拍，大部分偵測到的臉是側臉，側臉的特徵不可靠，容易把不同人歸成同一人，所以只收接近正面的臉：
    - 兩眼距離至少是臉寬的 min_eye_ratio（側臉時兩眼會擠在一起）
    - 鼻子在兩眼中間附近（frontal 越接近 1 越正）
    """
    w = float(face[2])
    if w < min_px:
        return 0.0
    re, le, nose = face[4:6], face[6:8], face[8:10]
    eye_dist = float(np.linalg.norm(le - re))
    if eye_dist < 1 or eye_dist / w < min_eye_ratio:
        return 0.0
    frontal = max(0.0, 1.0 - abs(float(nose[0] - (re[0] + le[0]) / 2)) / eye_dist)
    if frontal < min_frontal:
        return 0.0
    size = min(1.0, w / (min_px * 2.5))
    return float(face[14]) * size * frontal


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


@dataclass
class _Track:
    """當天某個編號的狀態。"""

    person_id: int | None = None
    last_try: float = float("-inf")
    pending: list[tuple[np.ndarray, float, np.ndarray]] = field(default_factory=list)  # 還沒歸人的臉


class FaceIdentifier:
    def __init__(self, cfg: dict | None, store: FaceStore | None,
                 models_factory: Callable[[], FaceModels] | None = None,
                 on_identified: Callable[[int, int, str], None] | None = None):
        """on_identified(編號, person_id, 顯示名稱)：某個編號第一次認出是誰時呼叫（補事件紀錄用）。"""
        self.cfg = cfg or {}
        self.store = store
        self._factory = models_factory
        self._models: FaceModels | None = None
        self._failed = False
        self.on_identified = on_identified
        self._tracks: dict[int, _Track] = {}
        self._gallery: dict[int, np.ndarray] = {}
        self._names: dict[int, str] = {}
        self._codes: dict[int, str] = {}
        self._lock = threading.Lock()
        if self.store is not None:
            self.reload()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled")) and self.store is not None and not self._failed

    def update_config(self, cfg: dict) -> None:
        self.cfg = cfg or {}

    def reload(self) -> None:
        """資料庫改過（改名、合併、刪除）之後重新載入。被刪掉或併掉的人，當天的編號要重新認。"""
        gallery, names = self.store.gallery()
        with self._lock:
            self._gallery, self._names = gallery, names
            for t in self._tracks.values():
                if t.person_id is not None and t.person_id not in names:
                    t.person_id = None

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
        interval = self.cfg.get("interval_seconds", 2)
        resample = self.cfg.get("resample_seconds", 10)

        # 第一段：先填入本幀已知人臉，並記錄同幀已佔用的 person_id 防止多人互搶同一身分
        used_pids: set[int] = set()
        candidates: list[tuple[Person, _Track, int | None]] = []
        with self._lock:
            for p in people:
                if p.number is None:
                    continue
                t = self._tracks.setdefault(p.number, _Track())
                known = t.person_id
                if known is not None:
                    p.face_id, p.name = known, self._names.get(known)
                    used_pids.add(known)
                candidates.append((p, t, known))

        # 第二段：擷取本幀需嘗試辨識的臉；已知者直接補樣本，未知者依最高相似度一對一分配
        unknown_hits: list[tuple[Person, _Track, FaceHit]] = []
        for p, t, known in candidates:
            wait = resample if known is not None else interval
            if now - t.last_try < wait:
                continue
            t.last_try = now
            hit = self._capture(image, p)
            if hit is None:
                continue
            if known is not None:
                self._learn_known(t, hit, now)
            else:
                unknown_hits.append((p, t, hit))

        if not unknown_hits:
            return

        threshold = self.cfg.get("match_threshold", 0.40)
        # 對本幀所有未知人臉，依與 gallery 的相似度由高到低做互斥一對一配對；
        # 同時記錄「不排除已佔用者」是否已達門檻，避免重複框掉進 _learn_new 建立重複幽靈代號
        pairs: list[tuple[float, int, int]] = []
        matched_occupied: set[int] = set()
        with self._lock:
            gallery_items = list(self._gallery.items())
        for idx, (_, _, hit) in enumerate(unknown_hits):
            for pid, feats in gallery_items:
                sim = float(np.sort(feats @ hit.embedding)[::-1][:3].mean())
                if sim < threshold:
                    continue
                if pid in used_pids:
                    matched_occupied.add(idx)
                else:
                    pairs.append((sim, idx, pid))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_idxs: set[int] = set()
        for _, idx, pid in pairs:
            if idx in matched_idxs:
                continue
            if pid in used_pids:
                matched_occupied.add(idx)
                continue
            p, t, hit = unknown_hits[idx]
            self._assign(p, t, pid, now, [hit])
            matched_idxs.add(idx)
            used_pids.add(pid)

        for idx, (p, t, hit) in enumerate(unknown_hits):
            if idx not in matched_idxs and idx not in matched_occupied:
                self._learn_new(p, t, hit, now, threshold)

    def _ensure_models(self) -> FaceModels | None:
        if self._models is None and not self._failed:
            try:
                self._models = (self._factory or self._default_models)()
            except Exception as exc:
                log.error("人臉模型載入失敗，停用人臉歸人：%s", exc)
                self._failed = True
        return self._models

    def _default_models(self) -> FaceModels:
        return FaceModels(Path(self.cfg.get("model_dir", "models")), self.cfg.get("det_score", 0.75))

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
        min_px = self.cfg.get("min_face_px", 28) * scale  # 設定值是原始畫面的像素
        eye, frontal = self.cfg.get("min_eye_ratio", 0.3), self.cfg.get("min_frontal", 0.5)
        ch, cw = crop.shape[:2]
        cx0, cy0 = cw / 2.0, ch / 2.0
        # 多人並肩或重疊時，排除掉落在頭部裁切邊緣的旁人臉，並優先挑接近中心的臉
        scored: list[tuple[float, float, np.ndarray]] = []
        for f in faces:
            q = face_quality(f, min_px, eye, frontal)
            if q < self.cfg.get("min_quality", 0.4):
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
        emb, aligned = models.embed(crop, best)
        return FaceHit(emb, quality, aligned)

    def _match(self, emb: np.ndarray, exclude: set[int] | None = None) -> tuple[int | None, float]:
        """和每個人最像的 3 張樣本取平均，回傳最像的人與相似度。"""
        best_id, best_sim = None, -1.0
        with self._lock:
            items = list(self._gallery.items())
        for pid, feats in items:
            if exclude and pid in exclude:
                continue
            sims = np.sort(feats @ emb)[::-1][:3]
            sim = float(sims.mean())
            if sim > best_sim:
                best_id, best_sim = pid, sim
        return best_id, best_sim

    def _learn_known(self, t: _Track, hit: FaceHit, now: float) -> None:
        threshold = self.cfg.get("match_threshold", 0.40)
        pid = t.person_id
        if pid is None:
            return
        with self._lock:
            feats = self._gallery.get(pid)
        # 已認出：和這個人夠像才補存樣本並更新 last_seen，避免追蹤換人時汙染特徵庫
        if feats is not None and float(np.sort(feats @ hit.embedding)[::-1][:3].mean()) >= threshold:
            self._add_sample(pid, now, hit)
            self.store.touch(pid, now)

    def _learn_new(self, p: Person, t: _Track, hit: FaceHit, now: float, threshold: float) -> None:
        # 沒有認識的人：同一編號湊到兩張彼此相像的臉才建新代號
        t.pending.append((hit.embedding, hit.quality, hit.crop))
        t.pending = t.pending[-5:]
        if len(t.pending) >= 2:
            embs = np.stack([e for e, _, _ in t.pending])
            sims = embs @ embs.T
            i, j = np.unravel_index(np.argmax(sims - np.eye(len(embs)) * 2), sims.shape)
            if sims[i, j] >= threshold:
                new_id, code = self.store.create_person(now)
                with self._lock:
                    self._names[new_id] = code
                hits = [FaceHit(*t.pending[k]) for k in (i, j)]
                t.pending.clear()
                self._assign(p, t, new_id, now, hits)
                log.info("新的人臉代號 %s（編號 #%s）", code, p.number)

    def _assign(self, p: Person, t: _Track, pid: int, now: float, hits: list[FaceHit]) -> None:
        with self._lock:
            t.person_id = pid
            name = self._names.get(pid)
        for h in hits:
            self._add_sample(pid, now, h)
        p.face_id, p.name = pid, name
        if self.on_identified:
            self.on_identified(p.number, pid, name)

    def _add_sample(self, pid: int, now: float, hit: FaceHit) -> None:
        self.store.add_sample(pid, now, hit.quality, hit.embedding, hit.crop)
        with self._lock:
            old = self._gallery.get(pid)
            self._gallery[pid] = hit.embedding[None] if old is None else np.vstack([old, hit.embedding])[-60:]

    def name_of(self, number: int) -> tuple[int | None, str | None]:
        with self._lock:
            t = self._tracks.get(number)
            pid = t.person_id if t else None
            return pid, self._names.get(pid) if pid is not None else None

