"""偵測模組：姿態估計（含內建追蹤）、手機偵測、遊戲搖桿偵測。

用到三個模型：
1. YOLO26-pose：找人 + 17 個骨架關鍵點，並用 Ultralytics 內建追蹤器（ByteTrack）給 track_id。
2. YOLO26 一般物件偵測：COCO 類別裡的 "cell phone"。
3. YOLOE：開放詞彙偵測，給文字提示（"game controller"）就能找搖桿，COCO 沒有這個類別所以需要它。

模型在第一次使用時才載入（第一次會自動下載權重），所以 import 這個模組很便宜，
測試也不需要裝 torch 以外的東西。
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

from ..types import Box, Frame, Person

log = logging.getLogger(__name__)

PHONE_LABEL = "cell phone"  # COCO 類別名稱
OPENCV_THREADS = 3


def _restore_opencv_threads() -> None:
    """匯入 ultralytics 會把 OpenCV 設成單執行緒，臉部與手部模型會慢約一倍，載入後改回來。"""
    cv2.setNumThreads(max(1, min(OPENCV_THREADS, os.cpu_count() or 1)))


class Detector:
    def __init__(self, models_cfg: dict):
        self.cfg = models_cfg
        self._pose = None
        self._objects = None
        self._gamepad = None
        self._gamepad_failed = False
        self._detected_boxes: list[tuple[float, float, float, float]] = []

    # ---------- 模型延遲載入 ----------
    def _load_pose(self):
        if self._pose is None:
            from ultralytics import YOLO

            log.info("載入姿態模型 %s", self.cfg["pose"])
            self._pose = YOLO(self.cfg["pose"])
            _restore_opencv_threads()
            # 比追蹤器先註冊，才拿得到還沒給編號的人框
            self._pose.add_callback("on_predict_postprocess_end", self._keep_detected_boxes)
        return self._pose

    def _load_objects(self):
        if not self.cfg.get("objects"):
            return None
        if self._objects is None:
            from ultralytics import YOLO

            log.info("載入物件模型 %s", self.cfg["objects"])
            self._objects = YOLO(self.cfg["objects"])
            _restore_opencv_threads()
        return self._objects

    def _load_gamepad(self):
        if not self.cfg.get("gamepad"):
            return None
        if self._gamepad is None and not self._gamepad_failed:
            try:
                from ultralytics import YOLOE

                log.info("載入 YOLOE 模型 %s", self.cfg["gamepad"])
                model = YOLOE(self.cfg["gamepad"])
                _restore_opencv_threads()
                model.set_classes(list(self.cfg.get("gamepad_prompts", ["game controller"])))
                self._gamepad = model
            except Exception:  # YOLOE 需要額外下載文字編碼器，失敗時不讓整個系統掛掉
                log.exception("YOLOE 載入失敗，B4（拿搖桿）將停用")
                self._gamepad_failed = True
        return self._gamepad

    # ---------- 推論 ----------
    def _common_kwargs(self) -> dict:
        return {
            "imgsz": self.cfg.get("imgsz", 640),
            "conf": self.cfg.get("conf", 0.35),
            "device": self.cfg.get("device", "cpu"),
            "verbose": False,
        }

    def _keep_detected_boxes(self, predictor) -> None:
        boxes = predictor.results[0].boxes
        self._detected_boxes = [] if boxes is None else [tuple(b) for b in boxes.xyxy.cpu().tolist()]

    @property
    def detected_boxes(self) -> list[tuple[float, float, float, float]]:
        """最近一張畫面偵測到的所有人框，包含走太快、追蹤器還沒給編號的人。"""
        return self._detected_boxes

    def detect_people(self, frame: Frame) -> list[Person]:
        """姿態估計 + 追蹤。persist=True 讓追蹤器記得前一張的人，才能延續 track_id。"""
        model = self._load_pose()
        result = model.track(
            frame.image,
            persist=True,
            tracker=self.cfg.get("tracker", "bytetrack.yaml"),
            **self._common_kwargs(),
        )[0]

        people: list[Person] = []
        boxes = result.boxes
        if boxes is None or boxes.id is None or result.keypoints is None:
            return people  # 這張沒人，或追蹤器還沒確認任何人

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().numpy()
        kpts = result.keypoints.data.cpu().numpy()  # (N, 17, 3)
        for i in range(len(ids)):
            people.append(
                Person(
                    track_id=int(ids[i]),
                    xyxy=tuple(float(v) for v in xyxy[i]),
                    conf=float(confs[i]),
                    keypoints=kpts[i].astype(np.float32),
                )
            )
        return people

    def detect_objects(self, frame: Frame) -> list[Box]:
        """找手機與遊戲搖桿；設定為 null 時跳過對應模型，省下大量 CPU。"""
        found: list[Box] = []
        kwargs = self._common_kwargs()

        model = self._load_objects()
        if model is not None:
            names = model.names
            phone_ids = [k for k, v in names.items() if v == PHONE_LABEL]
            result = model.predict(frame.image, classes=phone_ids or None, **kwargs)[0]
            found += _boxes_from(result, "phone")

        gamepad_model = self._load_gamepad()
        if gamepad_model is not None:
            result = gamepad_model.predict(frame.image, **kwargs)[0]
            found += _boxes_from(result, "gamepad")
        return found

    def reset_tracking(self) -> None:
        """清掉追蹤器狀態（換影像來源時用）。"""
        if self._pose is not None and getattr(self._pose, "predictor", None) is not None:
            for tracker in getattr(self._pose.predictor, "trackers", []) or []:
                tracker.reset()


def _boxes_from(result, label: str) -> list[Box]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    return [Box(xyxy=tuple(float(v) for v in xyxy[i]), conf=float(confs[i]), label=label) for i in range(len(confs))]
