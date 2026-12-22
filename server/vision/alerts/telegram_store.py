"""Telegram 群組與人員配對的資料庫（和事件共用同一個 SQLite）。

- telegram_groups：bot 所在的群組，啟用後才會收到警報；可個別決定要不要附照片。
- telegram_links：人員對應的 Telegram 帳號，與群組無關，配對一次所有群組通用。
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, DateTime, Integer, String, select
from sqlalchemy.orm import Mapped, mapped_column

from ..events import Base, EventStore

USERNAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{3,31}")


class TelegramGroup(Base):
    __tablename__ = "telegram_groups"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    previous_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # 升級成超級群組前的 id
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    photos: Mapped[bool] = mapped_column(Boolean, default=False)
    left: Mapped[bool] = mapped_column(Boolean, default=False)                  # bot 已不在群組
    created_at: Mapped[datetime] = mapped_column(DateTime)

    def to_dict(self) -> dict:
        return {"chat_id": self.chat_id, "title": self.title, "enabled": self.enabled, "photos": self.photos}


class TelegramLink(Base):
    __tablename__ = "telegram_links"

    person_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    user_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True, unique=True)  # 只從網頁填帳號時為空
    username: Mapped[str | None] = mapped_column(String(32), nullable=True)
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)

    @property
    def label(self) -> str:
        return f"@{self.username}" if self.username else (self.display_name or "已配對")


class LinkError(ValueError):
    """配對失敗，訊息可直接顯示給使用者。"""


class TelegramStore:
    def __init__(self, events: EventStore, primary_chat_id: str | None = None):
        Base.metadata.create_all(events.engine, tables=[TelegramGroup.__table__, TelegramLink.__table__])
        self._session = events.session
        self._lock = events._lock
        if primary_chat_id:
            self._seed(int(primary_chat_id))

    def _seed(self, chat_id: int) -> None:
        """TELEGRAM_CHAT_ID 指定的群組第一次出現時直接啟用並附照片，之後以網頁設定為準。"""
        with self._lock, self._session() as s:
            known = s.scalar(select(TelegramGroup).where(
                (TelegramGroup.chat_id == chat_id) | (TelegramGroup.previous_id == chat_id)))
            if known is None:
                s.add(TelegramGroup(chat_id=chat_id, enabled=True, photos=True, created_at=_now()))
                s.commit()

    # ---------- 群組 ----------
    def groups(self, *, enabled_only: bool = False) -> list[dict]:
        with self._session() as s:
            q = select(TelegramGroup).where(TelegramGroup.left.is_(False)).order_by(TelegramGroup.created_at)
            if enabled_only:
                q = q.where(TelegramGroup.enabled.is_(True))
            return [g.to_dict() for g in s.scalars(q)]

    def is_enabled(self, chat_id: int) -> bool:
        with self._session() as s:
            g = s.get(TelegramGroup, chat_id)
            return g is not None and g.enabled and not g.left

    def seen(self, chat_id: int, title: str | None) -> None:
        """bot 在這個群組裡：新群組先登記為未啟用，由網頁啟用。"""
        with self._lock, self._session() as s:
            g = s.get(TelegramGroup, chat_id)
            if g is None:
                g = TelegramGroup(chat_id=chat_id, created_at=_now())
                s.add(g)
            if title:
                g.title = title[:255]
            g.left = False
            s.commit()

    def mark_left(self, chat_id: int) -> None:
        with self._lock, self._session() as s:
            g = s.get(TelegramGroup, chat_id)
            if g is not None:
                g.left, g.enabled = True, False
                s.commit()

    def migrate(self, old_id: int, new_id: int) -> None:
        """一般群組升級成超級群組後 id 會改變，沿用原本的設定。"""
        with self._lock, self._session() as s:
            old = s.get(TelegramGroup, old_id)
            if old is None or old_id == new_id:
                return
            new = s.get(TelegramGroup, new_id)
            if new is None:
                new = TelegramGroup(chat_id=new_id, created_at=old.created_at)
                s.add(new)
            new.title, new.previous_id = old.title or new.title, old_id
            new.enabled, new.photos, new.left = old.enabled, old.photos, False
            s.delete(old)
            s.commit()

    def update_group(self, chat_id: int, *, enabled: bool | None = None, photos: bool | None = None) -> dict | None:
        with self._lock, self._session() as s:
            g = s.get(TelegramGroup, chat_id)
            if g is None or g.left:
                return None
            if enabled is not None:
                g.enabled = enabled
            if photos is not None:
                g.photos = photos
            s.commit()
            return g.to_dict()

    # ---------- 配對 ----------
    def labels(self) -> dict[int, str]:
        with self._session() as s:
            return {row.person_id: row.label for row in s.scalars(select(TelegramLink))}

    def linked_person(self, user_id: int) -> int | None:
        with self._session() as s:
            return s.scalar(select(TelegramLink.person_id).where(TelegramLink.user_id == user_id))

    def bind(self, person_id: int, user: dict) -> None:
        """群組按鈕配對。已被別人配對的人、或自己已配對其他人時拒絕。"""
        self.refresh_user(user)
        with self._lock, self._session() as s:
            mine = s.scalar(select(TelegramLink).where(TelegramLink.user_id == user["id"]))
            if mine is not None:
                raise LinkError("你已經配對過了，要更換請先用 /unbind")
            if s.get(TelegramLink, person_id) is not None:
                raise LinkError("這個人已經配對過了")
            s.add(TelegramLink(person_id=person_id, user_id=user["id"], username=user.get("username"),
                               display_name=_display_name(user)))
            s.commit()

    def unbind_user(self, user: dict) -> int | None:
        self.refresh_user(user)
        with self._lock, self._session() as s:
            row = s.scalar(select(TelegramLink).where(TelegramLink.user_id == user["id"]))
            if row is None:
                return None
            person_id = row.person_id
            s.delete(row)
            s.commit()
            return person_id

    def set_username(self, person_id: int, username: str | None) -> str | None:
        """網頁手動填帳號；空白代表解除配對。回傳顯示用的帳號。"""
        name = (username or "").strip().removeprefix("@")
        if name and not USERNAME_RE.fullmatch(name):
            raise LinkError("Telegram 帳號只能用英文字母、數字與底線，且以字母開頭")
        with self._lock, self._session() as s:
            row = s.get(TelegramLink, person_id)
            if not name:
                if row is not None:
                    s.delete(row)
                    s.commit()
                return None
            if row is not None and (row.username or "").lower() == name.lower():
                return row.label
            for other in s.scalars(select(TelegramLink).where(TelegramLink.person_id != person_id)):
                if (other.username or "").lower() == name.lower():
                    raise LinkError("這個帳號已經配對給別人")
            if row is None:
                row = TelegramLink(person_id=person_id)
                s.add(row)
            row.username, row.user_id, row.display_name = name, None, None
            s.commit()
            return row.label

    def refresh_user(self, user: dict) -> None:
        """看到使用者時更新帳號名稱，並替只填了帳號的配對補上不會改變的 user id。"""
        username = user.get("username")
        with self._lock, self._session() as s:
            row = s.scalar(select(TelegramLink).where(TelegramLink.user_id == user["id"]))
            if row is None and username:
                row = next((r for r in s.scalars(select(TelegramLink).where(TelegramLink.user_id.is_(None)))
                            if (r.username or "").lower() == username.lower()), None)
            if row is not None:
                row.user_id, row.username, row.display_name = user["id"], username, _display_name(user)
                s.commit()

    def mention(self, person_id: int | None, label: str) -> str | None:
        """警報用的 tag（HTML）；沒配對回傳 None。"""
        if person_id is None:
            return None
        with self._session() as s:
            row = s.get(TelegramLink, person_id)
            if row is None:
                return None
            if row.user_id is not None:
                return f'<a href="tg://user?id={row.user_id}">@{html.escape(label)}</a>'
            return f"@{row.username}"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _display_name(user: dict) -> str:
    return " ".join(filter(None, (user.get("first_name"), user.get("last_name"))))[:128]
