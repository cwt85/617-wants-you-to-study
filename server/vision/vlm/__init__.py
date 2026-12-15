"""多模態模型描述（規格 2.2）。

流程：每 interval 秒挑一張畫面 → 畫上每個人的框與 #編號 → base64 JPEG 送到
OpenAI 相容的 /v1/chat/completions → 模型回 JSON：
    {"#3": {"activity": "phone", "detail": "靠在椅背上用手機看影片"}}
結果用於 B5、B6 判定，以及警報訊息的描述文字。

上一次請求還沒回來時，這一輪直接跳過（不排隊），避免請求越積越多。
請求在背景執行緒跑，不會卡住分析主迴圈。
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import requests

from ..types import Person

log = logging.getLogger(__name__)

# 實驗室的 API 會擋掉 Python 函式庫預設的 User-Agent
USER_AGENT = "moli-vision/1.0"

# 模型可以回的行為類別；B5/B6 依賴 idle_at_computer 與 computer_game
ACTIVITIES = {
    "working": "在電腦前工作或讀書",
    "idle_at_computer": "坐在電腦前但沒有在使用電腦（發呆、聊天、看別處）",
    "computer_game": "用電腦玩遊戲",
    "phone": "滑手機",
    "sleeping": "趴睡",
    "lying": "躺著",
    "gamepad": "拿遊戲搖桿",
    "talking": "與人交談",
    "walking": "走動",
    "other": "其他",
}

PROMPT = (
    "這是實驗室天花板往下拍的監視畫面，每個人都被框起來並標上 #編號。"
    "請判斷每個編號的人正在做什麼，只能用以下類別之一：\n"
    + "\n".join(f"- {k}：{v}" for k, v in ACTIVITIES.items())
    + "\n\n只回傳 JSON，不要其他文字，格式："
    '{"#編號": {"activity": "類別", "detail": "一句繁體中文描述"}}。'
    "看不清楚的人也要列出，activity 填 other。"
)


@dataclass
class VlmResult:
    activity: str
    detail: str
    timestamp: float


def annotate(image: np.ndarray, people: list[Person]) -> np.ndarray:
    """在畫面上畫出每個人的框與 #編號（送給模型用，讓它知道誰是誰）。"""
    out = image.copy()
    for p in people:
        x1, y1, x2, y2 = (int(v) for v in p.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"#{p.number}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 255, 255), -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out


def parse_response(text: str) -> dict[int, tuple[str, str]]:
    """把模型的回覆解析成 {編號: (activity, detail)}，容忍 ```json 包裝與多餘文字。"""
    match = re.search(r"\{.*\}", text, re.S)  # 抓最外層的 {...}
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    out: dict[int, tuple[str, str]] = {}
    if not isinstance(data, dict):
        return out
    for key, value in data.items():
        num = re.sub(r"\D", "", str(key))  # "#3" → "3"
        if not num or not isinstance(value, dict):
            continue
        activity = str(value.get("activity", "other")).strip().lower()
        if activity not in ACTIVITIES:
            activity = "other"
        out[int(num)] = (activity, str(value.get("detail", "")).strip())
    return out


class VlmDescriber:
    def __init__(self, cfg: dict, api_key: str | None):
        self.cfg = cfg
        self.api_key = api_key
        self._busy = threading.Lock()
        self._results: dict[int, VlmResult] = {}
        self._results_lock = threading.Lock()
        self._last_submit = float("-inf")

    def update_config(self, cfg: dict) -> None:
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    def maybe_submit(self, image: np.ndarray, people: list[Person], now: float, urgent: bool = False) -> bool:
        """時間到了且沒有進行中的請求就送出；回傳是否有送出。

        urgent：有人出現行為候選、需要多模態確認，只要距離上次送出超過 confirm_min_gap_seconds 就送。
        """
        if not self.enabled or not people:
            return False
        gap = self.cfg.get("confirm_min_gap_seconds", 10) if urgent else self.cfg.get("interval_seconds", 60)
        if now - self._last_submit < gap:
            return False
        if not self._busy.acquire(blocking=False):
            return False  # 上一次還沒回來 → 跳過這一輪
        self._last_submit = now
        annotated = annotate(image, people)
        threading.Thread(target=self._run, args=(annotated, now), daemon=True, name="vlm").start()
        return True

    def _run(self, image: np.ndarray, ts: float) -> None:
        try:
            parsed = self._request(image)
            with self._results_lock:
                for num, (activity, detail) in parsed.items():
                    self._results[num] = VlmResult(activity, detail, ts)
            log.info("多模態結果：%s", parsed)
        except Exception as exc:  # 網路錯誤、模型掛掉都不能讓分析停下來
            log.warning("多模態請求失敗：%s", exc)
        finally:
            self._busy.release()

    def _request(self, image: np.ndarray) -> dict[int, tuple[str, str]]:
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return {}
        b64 = base64.b64encode(jpg.tobytes()).decode()
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.cfg["model"],
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.get("enable_thinking", True))},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        resp = requests.post(url, json=body, headers=headers, timeout=self.cfg.get("timeout_seconds", 60))
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return parse_response(content or "")

    def get(self, number: int, now: float) -> VlmResult | None:
        """取某人最近一次的結果；超過 result_ttl_seconds 視為過期。"""
        with self._results_lock:
            r = self._results.get(number)
        if r is None or now - r.timestamp > self.cfg.get("result_ttl_seconds", 150):
            return None
        return r

    def reset(self) -> None:
        """每日編號歸零時清空，避免把昨天 #3 的描述套到今天的 #3。"""
        with self._results_lock:
            self._results.clear()
