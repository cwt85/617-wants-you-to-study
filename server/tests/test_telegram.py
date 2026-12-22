"""Telegram 群組、配對指令與 tag。"""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from config import Config
from vision.alerts import TelegramNotifier, behavior_message
from vision.alerts.telegram_bot import TelegramBot
from vision.alerts.telegram_store import LinkError, TelegramStore
from vision.events import EventStore
from vision.faces.store import FaceStore
from vision.pipeline import Pipeline

HOME = -100
OTHER = -200
AMY = {"id": 11, "first_name": "Amy", "username": "amy_1"}
BOB = {"id": 22, "first_name": "Bob<b>"}
IMAGE = np.zeros((20, 20, 3), np.uint8)


@pytest.fixture
def env(tmp_path):
    events = EventStore(tmp_path / "data")
    faces = FaceStore(events)
    store = TelegramStore(events, str(HOME))
    for name in ("小明", None, "小華"):
        pid, _ = faces.create_person(1000.0)
        if name:
            faces.rename(pid, name)
    bot = TelegramBot("t", store, faces.names, enabled=lambda: True)
    bot._username = "test_bot"
    calls = []
    bot._call = lambda method, **kw: calls.append((method, kw)) or {}
    return events, faces, store, bot, calls


def say(bot, text, user=AMY, chat=HOME, age=0):
    bot.handle({"message": {"chat": {"id": chat, "type": "group", "title": "實驗室"}, "from": user, "text": text,
                            "date": time.time() - age}})


def press(bot, person_id, user=AMY, chat=HOME):
    bot.handle({"callback_query": {"id": "q", "from": user, "data": f"bind:{person_id}",
                                   "message": {"message_id": 5, "chat": {"id": chat}}}})


def test_bind_by_button(env):
    _, faces, store, bot, calls = env
    say(bot, "/bind@test_bot")
    buttons = [b["text"] for row in calls[-1][1]["reply_markup"]["inline_keyboard"] for b in row]
    assert buttons == ["小明", "小華", "P002"]  # 有名字的在前

    calls.clear()
    press(bot, 1)
    assert [c[0] for c in calls] == ["answerCallbackQuery", "editMessageReplyMarkup", "sendMessage"]
    assert store.labels() == {1: "@amy_1"}
    assert store.mention(1, "小明") == '<a href="tg://user?id=11">@小明</a>'
    assert faces.list_people()[0].keys() >= {"telegram"}

    # 已被配對的人不能搶，也不能重複配對
    for person_id, user in ((1, BOB), (3, AMY)):
        calls.clear()
        press(bot, person_id, user)
        assert calls[0][1]["show_alert"] is True and len(calls) == 1
    assert store.labels() == {1: "@amy_1"}

    say(bot, "/unbind")
    assert "小明" in calls[-1][1]["text"] and store.labels() == {}
    press(bot, 3, BOB)
    assert store.labels() == {3: "Bob<b>"} and "Bob&lt;b&gt;" in calls[-1][1]["text"]


def test_ignores_other_bots_old_and_disabled_groups(env):
    _, _, store, bot, calls = env
    say(bot, "/bind@someone_else")
    say(bot, "/bind", age=3600)
    say(bot, "大家好")
    assert calls == []
    say(bot, "/bind", chat=OTHER)
    assert "還沒啟用" in calls[-1][1]["text"] and "reply_markup" not in calls[-1][1]
    press(bot, 1, chat=OTHER)
    assert store.labels() == {}


def test_group_lifecycle(env):
    events, _, store, bot, _ = env
    member = {"chat": {"id": OTHER, "type": "supergroup", "title": "別組"}, "new_chat_member": {"status": "member"}}
    bot.handle({"my_chat_member": member})
    new = next(g for g in store.groups() if g["chat_id"] == OTHER)
    assert (new["title"], new["enabled"], new["photos"]) == ("別組", False, False)
    store.update_group(OTHER, enabled=True)
    bot.handle({"my_chat_member": {**member, "new_chat_member": {"status": "kicked"}}})
    assert [g["chat_id"] for g in store.groups()] == [HOME]
    assert store.update_group(OTHER, enabled=True) is None

    # 升級成超級群組：沿用設定，重新啟動也不會把舊 id 加回來
    bot.handle({"message": {"chat": {"id": HOME, "type": "group"}, "migrate_to_chat_id": -1009}})
    assert store.groups(enabled_only=True) == [{"chat_id": -1009, "title": None, "enabled": True, "photos": True}]
    assert len(TelegramStore(events, str(HOME)).groups()) == 1


def test_username_from_web_and_upgrade_to_user_id(env):
    _, _, store, bot, _ = env
    assert store.set_username(1, " @Amy_1 ") == "@Amy_1"
    assert store.mention(1, "小明") == "@Amy_1"
    with pytest.raises(LinkError):
        store.set_username(3, "amy_1")
    with pytest.raises(LinkError):
        store.set_username(3, "不是帳號")
    press(bot, 3, AMY)  # 同一個帳號已填在小明，補上 user id 而不是再配對一次
    assert store.linked_person(AMY["id"]) == 1 and list(store.labels()) == [1]
    assert store.set_username(1, "") is None and store.labels() == {}


def test_merge_and_delete_keep_links_consistent(env):
    _, faces, store, _, _ = env
    store.bind(2, AMY)
    faces.merge(1, [2])
    assert store.labels() == {1: "@amy_1"}
    store.bind(3, BOB)
    faces.merge(1, [3])
    assert store.labels() == {1: "@amy_1"}
    faces.delete_person(1)
    assert store.labels() == {}


def test_notifier_sends_to_enabled_groups_and_tags(env):
    _, _, store, _, _ = env
    store.seen(OTHER, "別組")
    store.seen(-300, "沒啟用")
    store.update_group(OTHER, enabled=True)
    store.bind(1, AMY)
    notifier = TelegramNotifier(True, "t", store)
    sent = []
    notifier._post = lambda url, chat_id, data, files=None: sent.append((url.rsplit("/", 1)[1], chat_id, data))
    text = behavior_message("小明", "摸魚", "滑手機", 12)
    notifier.send_photo(IMAGE, text, tag=("小明", store.mention(1, "小明")))
    notifier._pool.shutdown(wait=True)
    expected = '劉怡欣叫 <a href="tg://user?id=11">@小明</a> 不要再滑手機 已12秒'
    assert sorted((m, c, d.get("caption") or d.get("text")) for m, c, d in sent) == [
        ("sendMessage", OTHER, expected), ("sendPhoto", HOME, expected)]


def test_api(tmp_path):
    cfg = Config(tmp_path / "config.yaml")
    cfg.update({"data_dir": str(tmp_path / "data"), "faces": {"enabled": False}, "gesture": {"enabled": False},
                "vlm": {"enabled": False}})

    class Det:
        def detect_people(self, frame):
            return []

    pipe = Pipeline(cfg, EventStore(cfg.data_dir()), detector=Det())
    client = TestClient(create_app(cfg, pipe, autostart=False, password="pw"))
    assert client.get("/api/telegram/groups").status_code == 401
    client.post("/api/login", json={"password": "pw"})
    pid, _ = pipe.face_store.create_person(1000.0)
    assert client.put(f"/api/faces/{pid}/telegram", json={"username": "@amy_1"}).json() == {"telegram": "@amy_1"}
    assert client.get("/api/faces").json()["items"][0]["telegram"] == "@amy_1"
    assert client.put(f"/api/faces/{pid}/telegram", json={"username": "x!"}).status_code == 400
    assert client.put("/api/faces/99/telegram", json={"username": "amy_1"}).status_code == 404
    pipe.telegram.seen(OTHER, "別組")
    assert client.patch(f"/api/telegram/groups/{OTHER}", json={"enabled": True}).json()["enabled"] is True
    assert client.patch("/api/telegram/groups/-999", json={"enabled": True}).status_code == 404
