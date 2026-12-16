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
    "idle_at_computer": "坐著發呆、放空、沒在讀書或用電腦（若往後仰躺請填 lying，低頭看手機填 phone，趴桌填 sleeping）",
    "talking": "明顯轉頭與旁人聊天交談",
    "other": "畫面太暗、被遮擋或看不清楚在做什麼",
}

# 白名單：這些類別視為正常，不觸發「沒在讀書（B0）」警報
WHITELIST_ACTIVITIES = frozenset({"working", "studying", "walking", "other"})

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
    "idle_at_computer": "發呆",
    "talking": "聊天",
    "other": "看不清",
}

PROMPT = (
    "這是實驗室高處往下拍的監視畫面，每個人都被框起來並標上 #編號。"
    "注意：桌面、電腦或書本可能落在畫面邊緣外而拍不到。"
    "請判斷每個編號的人是否在做明確的摸魚行為，只能選以下類別之一：\n"
    + "\n".join(f"- {k}：{v}" for k, v in ACTIVITIES.items())
    + "\n\n規則：\n"
    "1. 正常行為：坐直面向桌面或前方（用電腦、看書、寫字），且沒在滑手機、趴睡、仰躺、打遊戲、發呆放空或轉頭聊天，即使電腦與書本在畫面邊緣外也填 working；剛進門、走動或整理物品填 walking。\n"
    "2. 無法辨識：畫面昏暗、只有雜物或看不清楚動作，一律填 other，不要猜測。\n"
    "3. 明確摸魚：往後仰躺／斜躺／頭靠椅背填 lying；低頭看手機或拿手機填 phone；趴桌睡覺填 sleeping；拿搖桿填 gamepad；用電腦打遊戲填 computer_game；明顯坐著發呆放空填 idle_at_computer；轉頭聊天填 talking。\n"
    "4. detail 限 2～6 字簡短動作詞並貼合實際姿勢（如：躺著、斜躺、滑手機、趴睡、打遊戲、發呆、聊天、看電腦、走動），不要寫完整句子，不可有任何逗號或句號。\n"
    "5. 只回傳 JSON，不要其他文字，格式："
    '{"#編號": {"activity": "類別", "detail": "簡短動作詞"}}'
)


@dataclass
class VlmResult:
    activity: str
    detail: str
    timestamp: float
    image: np.ndarray | None = None  # 送給模型當下的畫面（作為證據截圖）


def annotate(image: np.ndarray, people: list[Person], max_size: int = 960) -> np.ndarray:
    """縮放後再畫出每個人的框與 #編號（送給模型用，省 token 且字體不糊；同時避免頂端與多人標籤重疊）。"""
    h, w = image.shape[:2]
    scale = min(1.0, max_size / max(h, w)) if max_size and max_size > 0 and max(h, w) > 0 else 1.0
    if scale < 1.0:
        out = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        out = image.copy()
    oh, ow = out.shape[:2]
    placed: list[tuple[int, int, int, int]] = []
    for p in people:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in p.xyxy)
        x1, y1 = max(0, min(ow - 1, x1)), max(0, min(oh - 1, y1))
        x2, y2 = max(0, min(ow - 1, x2)), max(0, min(oh - 1, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"#{p.number}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        box_w, box_h = tw + 6, th + 8
        lx1 = max(0, min(ow - box_w, x1))
        ly1 = y1 - box_h if y1 >= box_h else min(oh - box_h, y1 + 2)
        # 若與前一個人的 #編號標籤重疊，往下挪進框內
        for _ in range(3):
            lx2, ly2 = lx1 + box_w, ly1 + box_h
            if not any(not (lx2 <= px1 or lx1 >= px2 or ly2 <= py1 or ly1 >= py2) for px1, py1, px2, py2 in placed):
                break
            ly1 = min(oh - box_h, ly1 + box_h + 2)
        lx2, ly2 = lx1 + box_w, ly1 + box_h
        placed.append((lx1, ly1, lx2, ly2))
        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), (0, 255, 255), -1)
        cv2.putText(out, label, (lx1 + 3, ly2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
    return out


_KEY_NUM_RE = re.compile(r"^#?\s*(\d+)$")


def parse_response(text: str) -> dict[int, tuple[str, str]]:
    """把模型的回覆解析成 {編號: (activity, detail)}，容忍 ```json 包裝與多餘文字，且不把 "#1, #2" 誤拼成 #12。"""
    cleaned = re.sub(r"```(?:json)?", "", text or "", flags=re.I).strip()
    decoder = json.JSONDecoder()
    data = None
    for m in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            data = obj
            break
    if not isinstance(data, dict):
        return {}
    out: dict[int, tuple[str, str]] = {}
    for key, value in data.items():
        km = _KEY_NUM_RE.match(str(key).strip())
        if not km or not isinstance(value, dict):
            continue
        activity = str(value.get("activity", "other")).strip().lower()
        if activity == "studying":
            activity = "working"
        if activity not in ACTIVITIES:
            activity = "other"
        out[int(km.group(1))] = (activity, str(value.get("detail", "")).strip())
    return out


class VlmDescriber:
    def __init__(self, cfg: dict, api_key: str | None):
        self.cfg = cfg
        self.api_key = api_key
        self._busy = threading.Lock()
        self._results: dict[int, VlmResult] = {}
        self._invalidated_at: dict[int, float] = {}
        self._results_lock = threading.Lock()
        self._last_submit = float("-inf")
        self.consecutive_failures = 0
        self.consecutive_empty = 0
        self.last_error: str | None = None
        self.last_error_code: str | None = None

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
        max_size = int(self.cfg.get("max_image_size", 960) or 0)
        annotated = annotate(image, people, max_size=max_size)
        evidence = image.copy()
        submitted = {p.number for p in people if p.number is not None}
        threading.Thread(
            target=self._run, args=(annotated, evidence, now, submitted), daemon=True, name="vlm"
        ).start()
        return True

    def _run(self, annotated: np.ndarray, evidence: np.ndarray, ts: float, submitted: set[int] | None = None) -> None:
        try:
            parsed = self._request(annotated)
            self.consecutive_failures = 0
            self.last_error = None
            self.last_error_code = None
            if parsed:
                self.consecutive_empty = 0
            elif submitted:
                self.consecutive_empty += 1
                log.warning("多模態回覆無法解析（連續 %d 次）", self.consecutive_empty)
            with self._results_lock:
                for num, (activity, detail) in parsed.items():
                    if submitted is not None and num not in submitted:
                        continue  # 忽略模型幻覺出的不存在編號
                    if ts < self._invalidated_at.get(num, float("-inf")):
                        continue  # 送出時間早於姿勢撤銷時間 → 忽略過時回覆；同幀急件重判（ts == invalidated_at）應生效
                    self._results[num] = VlmResult(activity, detail, ts, image=evidence)
            log.info("多模態結果：%s", parsed)
        except Exception as exc:  # 網路錯誤、模型掛掉都不能讓分析停下來
            self.consecutive_failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_error_code = type(exc).__name__
            log.warning("多模態請求失敗（連續 %d 次）：%s", self.consecutive_failures, exc)
        finally:
            self._busy.release()

    def _request(self, image: np.ndarray) -> dict[int, tuple[str, str]]:
        quality = int(self.cfg.get("jpeg_quality", 80))
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, max(30, min(95, quality))])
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

    def invalidate(self, number: int, now: float | None = None) -> None:
        """某人姿勢大幅改變或走動時，立刻清掉舊的 VLM 判斷，並擋掉送出中的過時回覆。"""
        with self._results_lock:
            self._results.pop(number, None)
            cutoff = now if now is not None else self._last_submit
            prev = self._invalidated_at.get(number, float("-inf"))
            if cutoff > prev:
                self._invalidated_at[number] = cutoff

    def reset(self) -> None:
        """每日編號歸零時清空，避免把昨天 #3 的描述套到今天的 #3。"""
        with self._results_lock:
            self._results.clear()
            self._invalidated_at.clear()
