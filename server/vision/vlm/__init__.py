"""多模態模型描述（規格 2.2）。

流程：有人的時候每 interval_seconds 秒挑一張畫面 → 畫上每個框與 #編號，並附上各框的放大圖 → base64 JPEG
送到 OpenAI 相容的 /v1/chat/completions → 模型回 JSON：
    {"#3": {"seen": "坐在椅子上的人拿著手機", "person": "yes", "doing": "滑手機", "slacking": "yes"}}

doing 是自由描述，直接填進警報文字「叫某人不要再＿＿」；要不要計時只看 person 與 slacking。
框裡沒有人（EMPTY）或看不出來時不計時，連續兩次判定在摸魚才算確認。
送出當時的畫面保留在 VlmResult.image 作為證據截圖。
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

EMPTY = "empty"  # 框裡沒有人（空椅子、衣物、雜物）

# 不計入「沒在讀書（B0）」的判定結果
WHITELIST_ACTIVITIES = frozenset({"working", "studying", "walking", "other", EMPTY})

# 判定結果的中文短稱（給畫面用；警報優先用模型的描述）
ACTIVITY_LABELS = {
    "working": "正常",
    "studying": "正常",
    "walking": "正常",
    "phone": "滑手機",
    "sleeping": "睡覺",
    "lying": "躺著",
    "gamepad": "拿搖桿",
    "computer_game": "打遊戲",
    "idle_at_computer": "發呆",
    "talking": "聊天",
    "slacking": "摸魚",
    "other": "看不清",
    EMPTY: "無人",
}

# 從自由描述對應到 B1～B6 選配規則使用的類別，依序比對；都不符合就是 slacking
_KEYWORDS = (
    ("phone", ("手機",)),
    ("sleeping", ("睡",)),
    ("lying", ("躺", "癱")),
    ("gamepad", ("搖桿", "手把")),
    ("computer_game", ("遊戲",)),
    ("talking", ("聊天", "閒聊")),
    ("idle_at_computer", ("發呆", "放空", "休息")),
)

# 模型偶爾會夾雜簡體字，描述中常見的字直接換回繁體
_TO_TRADITIONAL = str.maketrans(
    "电脑机戏书写闲边开门关进离动东带头发乱谈话说读听饭饮线观视频阅笔记键盘标无软体检与对间过这个们转换裤帮双脸腾懒讨论张镜纸绘画图长墙剧寻着处弯撑举将",
    "電腦機戲書寫閒邊開門關進離動東帶頭發亂談話說讀聽飯飲線觀視頻閱筆記鍵盤標無軟體檢與對間過這個們轉換褲幫雙臉騰懶討論張鏡紙繪畫圖長牆劇尋著處彎撐舉將",
)

PROMPT = """這是實驗室高處往下拍的監視畫面。黃框和 #編號 是程式自動標的，可能標錯：框裡不一定有人，也可能只是空椅子、衣服、背包或雜物。
第一張是完整畫面，後面依序是{crops}框內的放大圖。人可能只露出一部分身體，頭、桌面或電腦可能在畫面外。

對每個 #編號 依序回答：
1. seen：框裡實際看到什麼，20 字以內。先找頭髮、臉、手、手臂、腿，或穿在身上的衣服；都沒有才寫看到的物品。
2. person：yes（有人）、no（只有椅子、衣物或雜物）、unsure（看不清楚）。
3. slacking：這個人是不是沒在做事。
   - yes：滑手機、睡覺、躺著或癱在椅子上、坐著休息、發呆、打遊戲、閒聊。
   - no：讀書、寫字、用電腦、討論、走動、開門、穿鞋、整理東西。
   - unsure：只看到背影或局部，看不出在做什麼。
   person 不是 yes 時一律填 no。
4. doing：這個人正在做什麼，2～8 個字的動詞片語，依看到的內容自由描述，不要猜，不要標點。
   slacking 為 yes 時，這段文字會直接接在提醒訊息後面：「叫小明不要再＿＿」，填進去要通順，例如「滑手機」「坐著休息」「趴在桌上睡覺」「癱在椅子上」。
   person 為 no 時填「無人」，unsure 時填「看不清」。

看不到頭時，不能只因為身體往後靠就說在躺或睡覺。
全部用臺灣繁體中文。只回傳 JSON，不要其他文字，格式：
{{"#編號": {{"seen": "...", "person": "yes", "slacking": "no", "doing": "..."}}}}"""


@dataclass
class VlmResult:
    activity: str
    detail: str
    timestamp: float
    image: np.ndarray | None = None  # 送給模型當下的畫面（作為證據截圖）
    confirmed: bool = True           # 摸魚需連續兩次判定才算確認

    @property
    def slacking(self) -> bool:
        return self.activity not in WHITELIST_ACTIVITIES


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


def crop_person(image: np.ndarray, box: tuple[float, float, float, float], size: int = 640) -> np.ndarray | None:
    """裁出框內與周圍一點範圍並放大，讓模型看清楚框裡是不是真的有人。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * 0.25, (y2 - y1) * 0.15
    crop = image[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))]
    if crop.size == 0:
        return None
    scale = size / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)


def _classify(value: dict) -> tuple[str, str]:
    """把模型的一筆回答轉成 (判定結果, 描述)。"""
    person = str(value.get("person", "")).strip().lower()
    slacking = str(value.get("slacking", "")).strip().lower()
    doing = str(value.get("doing", "")).strip().translate(_TO_TRADITIONAL)
    if person == "no":
        return EMPTY, "無人"
    if person != "yes" or slacking not in ("yes", "no"):
        return "other", doing or "看不清"
    if slacking == "no":
        return "working", doing
    for activity, words in _KEYWORDS:
        if any(word in doing for word in words):
            return activity, doing
    return "slacking", doing


_KEY_NUM_RE = re.compile(r"^#?\s*(\d+)$")


def parse_response(text: str) -> dict[int, tuple[str, str]]:
    """把模型的回覆解析成 {編號: (判定結果, 描述)}，容忍 ```json 包裝與多餘文字，且不把 "#1, #2" 誤拼成 #12。"""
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
        out[int(km.group(1))] = _classify(value)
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
        images = [annotate(image, people, max_size=max_size)]
        cropped = []
        for p in people:
            crop = crop_person(image, p.xyxy)
            if crop is not None:
                images.append(crop)
                cropped.append(f"#{p.number}")
        prompt = PROMPT.format(crops="、".join(cropped) or "各編號")
        evidence = image.copy()
        submitted = {p.number for p in people if p.number is not None}
        threading.Thread(
            target=self._run, args=(images, evidence, now, submitted, prompt), daemon=True, name="vlm"
        ).start()
        return True

    def _run(self, images: list[np.ndarray], evidence: np.ndarray, ts: float, submitted: set[int] | None = None,
             prompt: str = "") -> None:
        try:
            parsed = self._request(images, prompt)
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
                    prev = self._results.get(num)
                    res = VlmResult(activity, detail, ts, image=evidence)
                    if res.slacking:
                        ttl = float(self.cfg.get("result_ttl_seconds", 30))
                        res.confirmed = prev is not None and prev.slacking and ts - prev.timestamp <= ttl
                    self._results[num] = res
            log.info("多模態結果：%s", parsed)
        except Exception as exc:  # 網路錯誤、模型掛掉都不能讓分析停下來
            self.consecutive_failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_error_code = type(exc).__name__
            log.warning("多模態請求失敗（連續 %d 次）：%s", self.consecutive_failures, exc)
        finally:
            self._busy.release()

    def _request(self, images: list[np.ndarray], prompt: str) -> dict[int, tuple[str, str]]:
        quality = int(self.cfg.get("jpeg_quality", 80))
        content: list[dict] = [{"type": "text", "text": prompt}]
        for image in images:
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, max(30, min(95, quality))])
            if not ok:
                return {}
            b64 = base64.b64encode(jpg.tobytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.cfg["model"],
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.get("enable_thinking", False))},
            "messages": [{"role": "user", "content": content}],
        }
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        resp = requests.post(url, json=body, headers=headers, timeout=self.cfg.get("timeout_seconds", 60))
        resp.raise_for_status()
        return parse_response(resp.json()["choices"][0]["message"]["content"] or "")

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
