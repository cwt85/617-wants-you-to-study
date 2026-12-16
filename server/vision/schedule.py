"""摸魚警報排程與休息時段（不影響 24 小時進出計數與未刷卡偵測）。"""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

_HHMM_RE = re.compile(r"^(\d{2}):(\d{2})$")


def parse_hhmm(value: str) -> int:
    """把 HH:MM 轉成分鐘數（0..1440）；格式不合法就丟 ValueError。"""
    if not isinstance(value, str):
        raise ValueError("時間必須是 HH:MM 字串")
    m = _HHMM_RE.match(value.strip())
    if not m:
        raise ValueError(f"時間格式錯誤：{value}")
    hh, mm = int(m.group(1)), int(m.group(2))
    if hh == 24 and mm == 0:
        return 1440
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"時間超出範圍：{value}")
    return hh * 60 + mm


def validate_schedule(cfg: dict) -> str | None:
    """驗證排程設定，合法回傳 None，否則回傳錯誤訊息。"""
    if not isinstance(cfg, dict):
        return "schedule 必須是物件"
    if "enabled" in cfg and not isinstance(cfg["enabled"], bool):
        return "schedule.enabled 必須是布林值"
    if "days" in cfg:
        days = cfg["days"]
        if not isinstance(days, list) or any(not isinstance(d, int) or isinstance(d, bool) or not (1 <= d <= 7) for d in days):
            return "schedule.days 必須是 1~7 的整數陣列"
        if cfg.get("enabled") and not days:
            return "啟用排程時 schedule.days 至少須勾選一天"
    if "start" in cfg or "end" in cfg:
        try:
            s = parse_hhmm(cfg.get("start", "09:00"))
            e = parse_hhmm(cfg.get("end", "22:00"))
        except ValueError as exc:
            return f"schedule 時間錯誤：{exc}"
        if s >= e:
            return "schedule.end 必須晚於 schedule.start"
    if "breaks" in cfg:
        breaks = cfg["breaks"]
        if not isinstance(breaks, list):
            return "schedule.breaks 必須是陣列"
        for i, item in enumerate(breaks):
            if not isinstance(item, dict):
                return f"schedule.breaks[{i}] 必須是物件"
            try:
                bs = parse_hhmm(item.get("start", ""))
                be = parse_hhmm(item.get("end", ""))
            except ValueError as exc:
                return f"schedule.breaks[{i}] 錯誤：{exc}"
            if bs >= be:
                return f"schedule.breaks[{i}] 結束時間必須晚於開始時間"
    return None


def is_monitoring_time(ts: float, cfg: dict | None, tz_name: str = "Asia/Taipei") -> tuple[bool, str | None]:
    """判斷某時間點是否啟用摸魚警報；回傳 (是否啟用, 未啟用原因 'off_hours'|'break'|None)。"""
    if not cfg or not cfg.get("enabled"):
        return True, None
    dt = datetime.fromtimestamp(ts, ZoneInfo(tz_name))
    days = cfg.get("days")
    if days is None:
        days = [1, 2, 3, 4, 5]
    if dt.isoweekday() not in days:
        return False, "off_hours"
    cur = dt.hour * 60 + dt.minute
    try:
        start_m = parse_hhmm(cfg.get("start", "09:00"))
        end_m = parse_hhmm(cfg.get("end", "22:00"))
    except ValueError:
        return True, None
    if not (start_m <= cur < end_m):
        return False, "off_hours"
    for b in cfg.get("breaks") or []:
        if not isinstance(b, dict):
            continue
        try:
            bs = parse_hhmm(b.get("start", ""))
            be = parse_hhmm(b.get("end", ""))
        except ValueError:
            continue
        if bs <= cur < be:
            return False, "break"
    return True, None
