"""多模態模型描述（規格 2.2）。

流程：有人的時候每 interval_seconds 秒挑一張畫面 → 畫上每個人的框與 #編號 → base64 JPEG
送到 OpenAI 相容的 /v1/chat/completions → 模型回 JSON：
    {"#3": {"activity": "phone", "detail": "靠在椅背上用手機看影片"}}

白名單類別（WHITELIST_ACTIVITIES）視為正常（用電腦／讀書、走動整理、看不清楚），
其餘類別視為沒在讀書（B0），並把送出當時的畫面保留在 VlmResult.image 作為證據截圖。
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

# 模型可以回的行為類別
ACTIVITIES = {
    "working": "坐直面向桌面或前方（用電腦、看書、寫字；即使螢幕或書本在畫面邊緣外，只要坐直且沒在滑手機或仰躺就填 working）",
    "walking": "走動、剛進門穿脫鞋、站著整理物品或準備離開",
    "phone": "滑手機或低頭看手機",
    "sleeping": "趴在桌上睡覺",
    "lying": "往後仰躺、斜躺、頭靠在椅背上休息、癱在椅子上或躺臥",
    "gamepad": "拿著遊戲搖桿玩遊戲",
    "computer_game": "用電腦打遊戲",
    "idle_at_computer": "坐直在位置上，沒有滑手機、趴睡或仰躺",
    "talking": "明顯轉頭與旁人聊天交談",
    "other": "畫面太暗、被遮擋或看不清楚在做什麼",
}

# 白名單：這些類別視為正常，不觸發「沒在讀書（B0）」警報（坐直且沒滑手機／沒躺臥／沒趴睡即放過）
WHITELIST_ACTIVITIES = frozenset({"working", "studying", "walking", "idle_at_computer", "other"})

# 動作中文短稱（給畫面與警報簡短動作詞用，不含標點）
ACTIVITY_LABELS = {
    "working": "讀書用電腦",
    "studying": "讀書用電腦",
    "walking": "走動",
    "phone": "滑手機",
    "sleeping": "趴睡",
    "lying": "躺著",
    "gamepad": "拿搖桿",
    "computer_game": "打遊戲",
    "idle_at_computer": "正常坐著",
    "talking": "聊天",
    "other": "看不清",
}

PROMPT = (
    "這是實驗室高處往下拍的監視畫面，每個人都被框起來並標上 #編號。"
    "注意：桌面、電腦或書本可能落在畫面邊緣外而拍不到。"
    "請判斷每個編號的人是否在做明確的摸魚行為，只能選以下類別之一：\n"
    + "\n".join(f"- {k}：{v}" for k, v in ACTIVITIES.items())
    + "\n\n規則：\n"
    "1. 正常行為：坐直面向桌面或前方，且沒在滑手機、趴睡、仰躺、打遊戲或轉頭聊天，即使看不到電腦與書本也一律填 working；剛進門、走動或整理物品填 walking。\n"
    "2. 無法辨識：畫面昏暗、只有雜物或看不清楚動作，一律填 other，不要猜測。\n"
    "3. 明確摸魚：往後仰躺／斜躺／頭靠椅背填 lying；低頭看手機或拿手機填 phone；趴桌睡覺填 sleeping；拿搖桿填 gamepad；用電腦打遊戲填 computer_game；轉頭聊天填 talking。\n"
    "4. detail 限 2～6 字簡短動作詞並貼合實際姿勢（如：躺著、斜躺、滑手機、趴睡、打遊戲、聊天、看電腦、走動），不要寫完整句子，不可有任何逗號或句號。\n"
    "5. 只回傳 JSON，不要其他文字，格式："
    '{"#編號": {"activity": "類別", "detail": "簡短動作詞"}}'
)


@dataclass
class VlmResult:
    activity: str
    detail: str
    timestamp: float
    image: np.ndarray | None = None  # 送給模型當下的畫面（作為證據截圖）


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
        if activity == "studying":
            activity = "working"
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
        """時間到了且沒有進行中的請求就送出；回傳是否有送出。"""
        if not self.enabled or not people:
            return False
        interval = float(self.cfg.get("interval_seconds", 8))
        confirm_gap = float(self.cfg.get("confirm_min_gap_seconds", 5))
        gap = min(interval, confirm_gap) if urgent else interval
        if now - self._last_submit < gap:
            return False
        if not self._busy.acquire(blocking=False):
            return False  # 上一次還沒回來 → 跳過這一輪
        self._last_submit = now
        annotated = annotate(image, people)
        evidence = image.copy()
        threading.Thread(target=self._run, args=(annotated, evidence, now), daemon=True, name="vlm").start()
        return True

    def _run(self, annotated: np.ndarray, evidence: np.ndarray, ts: float) -> None:
        try:
            parsed = self._request(annotated)
            with self._results_lock:
                for num, (activity, detail) in parsed.items():
                    self._results[num] = VlmResult(activity, detail, ts, image=evidence)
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
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.get("enable_thinking", False))},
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
        if r is None or now - r.timestamp > self.cfg.get("result_ttl_seconds", 30):
            return None
        return r

    def invalidate(self, number: int) -> None:
        """某人姿勢大幅改變或走動時，立刻清掉舊的 VLM 判斷，避免繼續累加讀條。"""
        with self._results_lock:
            self._results.pop(number, None)

    def reset(self) -> None:
        """每日編號歸零時清空，避免把昨天 #3 的描述套到今天的 #3。"""
        with self._results_lock:
            self._results.clear()
