"""Telegram 指令：在群組用 /bind 點名字按鈕配對，/unbind 解除。

以 getUpdates 長輪詢接收更新，不需要對外開放網址。只處理已啟用群組的指令；
被加入新群組時登記為未啟用，由網頁設定頁啟用。
"""

from __future__ import annotations

import html
import logging
import threading
import time
from typing import Callable

import requests

from .telegram_store import LinkError, TelegramStore

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/{method}"
POLL_SECONDS = 25
MAX_COMMAND_AGE = 300   # 停機期間累積的舊指令不回覆
MAX_BUTTONS = 90        # Telegram 每則訊息最多 100 個按鈕
COMMANDS = [
    {"command": "bind", "description": "配對自己的名字"},
    {"command": "unbind", "description": "解除配對"},
]


class TelegramApiError(RuntimeError):
    pass


class TelegramBot:
    def __init__(self, token: str | None, store: TelegramStore, people: Callable[[], list[dict]],
                 enabled: Callable[[], bool]):
        self.token = token
        self.store = store
        self._people = people    # 回傳 [{"id", "name", "display"}]
        self._enabled = enabled
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._username = ""

    # ---------- 執行緒 ----------
    def start(self) -> None:
        if self.token and self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="telegram-bot", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        offset = None
        ready = False
        while not self._stop.is_set():
            if not self._enabled():
                self._stop.wait(5)
                continue
            try:
                if not ready:
                    self._setup()
                    ready = True
                updates = self._call("getUpdates", offset=offset, timeout=POLL_SECONDS,
                                     allowed_updates=["message", "callback_query", "my_chat_member"])
            except (requests.RequestException, TelegramApiError) as exc:
                log.warning("Telegram 指令接收失敗：%s", exc if isinstance(exc, TelegramApiError) else type(exc).__name__)
                self._stop.wait(15)
                continue
            for update in updates:
                offset = update["update_id"] + 1
                try:
                    self.handle(update)
                except Exception as exc:  # 單一更新出錯不影響後續指令
                    log.warning("Telegram 指令處理失敗：%s", exc if isinstance(exc, TelegramApiError) else type(exc).__name__)

    def _setup(self) -> None:
        self._username = self._call("getMe").get("username", "")
        self._call("setMyCommands", commands=COMMANDS, scope={"type": "all_group_chats"})
        for group in self.store.groups():
            if not group["title"]:
                try:
                    self.store.seen(group["chat_id"], self._call("getChat", chat_id=group["chat_id"]).get("title"))
                except TelegramApiError as exc:
                    log.warning("讀取 Telegram 群組名稱失敗：%s", exc)

    def _call(self, method: str, **params):
        params = {k: v for k, v in params.items() if v is not None}
        resp = requests.post(API.format(token=self.token, method=method), json=params, timeout=POLL_SECONDS + 10)
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if not body.get("ok"):
            raise TelegramApiError(f"{method} HTTP {resp.status_code} {body.get('description', '')}".strip())
        return body["result"]

    # ---------- 更新處理 ----------
    def handle(self, update: dict) -> None:
        if member := update.get("my_chat_member"):
            chat = member["chat"]
            if chat.get("type") in ("group", "supergroup"):
                if member["new_chat_member"]["status"] in ("left", "kicked"):
                    self.store.mark_left(chat["id"])
                else:
                    self.store.seen(chat["id"], chat.get("title"))
        elif query := update.get("callback_query"):
            self._on_button(query)
        elif message := update.get("message"):
            self._on_message(message)

    def _on_message(self, message: dict) -> None:
        chat = message["chat"]
        if chat.get("type") not in ("group", "supergroup"):
            return
        if new_id := message.get("migrate_to_chat_id"):
            self.store.migrate(chat["id"], new_id)
            return
        if old_id := message.get("migrate_from_chat_id"):
            self.store.migrate(old_id, chat["id"])
            return
        self.store.seen(chat["id"], message.get("new_chat_title") or chat.get("title"))
        words = (message.get("text") or "").split()
        if not words or not words[0].startswith("/"):
            return
        command, _, target = words[0][1:].partition("@")
        if target and target.lower() != self._username.lower():
            return
        if command not in ("bind", "unbind") or time.time() - message.get("date", 0) > MAX_COMMAND_AGE:
            return
        if not self.store.is_enabled(chat["id"]):
            self._call("sendMessage", chat_id=chat["id"], text="這個群組還沒啟用，請先到網頁設定頁啟用")
        elif command == "bind":
            keyboard = self._keyboard()
            text = "點自己的名字完成配對" if keyboard else "目前沒有可以配對的人"
            self._call("sendMessage", chat_id=chat["id"], text=text,
                       reply_markup={"inline_keyboard": keyboard} if keyboard else None)
        else:
            person_id = self.store.unbind_user(message["from"])
            name = self._display(person_id)
            self._call("sendMessage", chat_id=chat["id"], text=f"已解除 {name} 的配對" if person_id else "你還沒有配對")

    def _on_button(self, query: dict) -> None:
        chat_id = ((query.get("message") or {}).get("chat") or {}).get("id")
        action, _, value = (query.get("data") or "").partition(":")
        if chat_id is None or action != "bind" or not value.isdigit():
            return
        person_id, user = int(value), query["from"]
        name = self._display(person_id)
        error = None
        if not self.store.is_enabled(chat_id):
            error = "這個群組還沒啟用"
        elif name is None:
            error = "找不到這個人，請重新輸入 /bind"
        else:
            try:
                self.store.bind(person_id, user)
            except LinkError as exc:
                error = str(exc)
        self._call("answerCallbackQuery", callback_query_id=query["id"], text=error or f"已配對為 {name}",
                   show_alert=bool(error))
        if error:
            return
        log.info("Telegram 配對完成：%s", name)
        self._call("editMessageReplyMarkup", chat_id=chat_id, message_id=query["message"]["message_id"],
                   reply_markup={"inline_keyboard": self._keyboard()})
        who = html.escape(user.get("first_name") or "使用者")
        self._call("sendMessage", chat_id=chat_id, parse_mode="HTML",
                   text=f'<a href="tg://user?id={user["id"]}">{who}</a> 已配對為 {html.escape(name)}')

    def _display(self, person_id: int | None) -> str | None:
        return next((p["display"] for p in self._people() if p["id"] == person_id), None)

    def _keyboard(self) -> list[list[dict]]:
        """還沒配對的人，有名字的排前面，每列三個。"""
        linked = self.store.labels()
        free = sorted((p for p in self._people() if p["id"] not in linked), key=lambda p: (not p["name"], p["id"]))
        buttons = [{"text": p["display"], "callback_data": f"bind:{p['id']}"} for p in free[:MAX_BUTTONS]]
        return [buttons[i:i + 3] for i in range(0, len(buttons), 3)]
