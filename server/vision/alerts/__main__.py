"""Telegram 設定小工具（在 server/ 目錄執行）。

    python -m vision.alerts chats   列出最近傳訊息給 bot 的聊天室與 chat ID
    python -m vision.alerts test    用 .env 的設定送一則測試警報（附一張測試圖）

兩個指令都從 server/.env 讀 TELEGRAM_BOT_TOKEN（test 另外需要 TELEGRAM_CHAT_ID）。
"""

from __future__ import annotations

import sys

import cv2
import numpy as np
import requests

from config import Config

API = "https://api.telegram.org/bot{token}/{method}"


def _token() -> str:
    Config()  # 載入 server/.env
    token = Config.secret("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("server/.env 裡沒有 TELEGRAM_BOT_TOKEN，請先填入 BotFather 給的 token")
    return token


def list_chats() -> None:
    """getUpdates 會回傳 bot 最近收到的訊息，從裡面取出聊天室 ID。"""
    resp = requests.get(API.format(token=_token(), method="getUpdates"), timeout=15)
    if resp.status_code == 401:
        sys.exit("token 錯誤（401），請確認 TELEGRAM_BOT_TOKEN 是否完整複製")
    resp.raise_for_status()
    chats: dict[int, str] = {}
    for update in resp.json().get("result", []):
        msg = update.get("message") or update.get("channel_post") or update.get("my_chat_member") or {}
        chat = msg.get("chat")
        if chat:
            name = chat.get("title") or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
            chats[chat["id"]] = f"{chat.get('type')}：{name}"
    if not chats:
        print("找不到任何聊天室。請先在 Telegram 對 bot 傳一則訊息（群組則在群組裡傳），再執行一次。")
        return
    print("把要收警報的那個 ID 填進 .env 的 TELEGRAM_CHAT_ID：")
    for chat_id, desc in chats.items():
        print(f"  {chat_id:>16}  {desc}")


def send_test() -> None:
    token = _token()
    chat_id = Config.secret("TELEGRAM_CHAT_ID")
    if not chat_id:
        sys.exit("server/.env 裡沒有 TELEGRAM_CHAT_ID，先執行 python -m vision.alerts chats 查詢")
    # 畫一張簡單的測試圖
    image = np.full((240, 480, 3), 40, np.uint8)
    cv2.putText(image, "617 alert test", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    ok, jpg = cv2.imencode(".jpg", image)
    resp = requests.post(
        API.format(token=token, method="sendPhoto"),
        data={"chat_id": chat_id, "caption": "#0 這是一則測試警報，看到代表 Telegram 設定成功"},
        files={"photo": ("test.jpg", jpg.tobytes(), "image/jpeg")},
        timeout=30,
    )
    if resp.ok:
        print("已送出，請到 Telegram 確認")
    else:
        # Telegram 會在 description 說明原因，例如 chat not found
        sys.exit(f"送出失敗（HTTP {resp.status_code}）：{resp.json().get('description', resp.text[:200])}")


if __name__ == "__main__":
    commands = {"chats": list_chats, "test": send_test}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
