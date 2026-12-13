"""影像來源：影片檔、webcam、Pi 串流，共用 FrameSource 介面。"""

from __future__ import annotations

from .base import FrameSource
from .mjpeg import MjpegSource
from .video import VideoFileSource
from .webcam import WebcamSource

__all__ = ["FrameSource", "VideoFileSource", "WebcamSource", "MjpegSource", "create_source"]


def create_source(source_cfg: dict, target_fps: float) -> FrameSource:
    """依照 config.yaml 的 source 區塊建立對應的來源。"""
    kind = source_cfg.get("type", "video")
    if kind == "video":
        return VideoFileSource(
            source_cfg["path"],
            target_fps=target_fps,
            loop=source_cfg.get("loop", True),
            realtime=source_cfg.get("realtime", True),
        )
    if kind == "webcam":
        return WebcamSource(source_cfg.get("device", 0), target_fps=target_fps)
    if kind == "mjpeg":
        return MjpegSource(
            source_cfg["url"],
            target_fps=target_fps,
            reconnect_seconds=source_cfg.get("reconnect_seconds", 5),
        )
    raise ValueError(f"不支援的 source.type：{kind}")
