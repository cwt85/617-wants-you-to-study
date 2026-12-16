"""人臉代號與臉部樣本的資料庫（和事件共用同一個 SQLite）。

- face_people：每個人一筆，代號 P001、P002…，名字可在網頁修改。
- face_samples：每個人的臉部特徵（128 維）與臉部照片，照片放 data/faces/。
  每人最多保留 max_samples 張，超過就刪掉品質最差的。
"""

from __future__ import annotations

import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import DateTime, Float, Integer, LargeBinary, String, delete, func, select
from sqlalchemy.orm import Mapped, mapped_column

from ..events import Base, EventStore, iso_utc


class FacePerson(Base):
    __tablename__ = "face_people"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(16), default="")
    name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    @property
    def display(self) -> str:
        return self.name or self.code


class FaceSample(Base):
    __tablename__ = "face_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int] = mapped_column(Integer, index=True)
    at: Mapped[datetime] = mapped_column(DateTime)
    quality: Mapped[float] = mapped_column(Float)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)   # float32 x 128
    image: Mapped[str] = mapped_column(String(255))         # 相對於 faces/ 的路徑


def _now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _naive(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)


class FaceStore:
    def __init__(self, events: EventStore, max_samples: int = 30):
        self.events = events
        self.max_samples = max_samples
        self.face_dir = events.data_dir / "faces"
        self.face_dir.mkdir(parents=True, exist_ok=True)
        Base.metadata.create_all(events.engine, tables=[FacePerson.__table__, FaceSample.__table__])
        self._session = events.session
        self._lock = threading.Lock()

    # ---------- 寫入（分析執行緒） ----------
    def create_person(self, ts: float) -> tuple[int, str]:
        with self._lock, self._session() as s:
            row = FacePerson(created_at=_naive(ts), last_seen=_naive(ts))
            s.add(row)
            s.flush()
            row.code = f"P{row.id:03d}"
            s.commit()
            return row.id, row.code

    def add_sample(self, person_id: int, ts: float, quality: float, embedding: np.ndarray, face_img: np.ndarray) -> None:
        with self._lock, self._session() as s:
            person = s.get(FacePerson, person_id)
            if person is None:
                return
            rel = Path(person.code) / f"{_naive(ts).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}.jpg"
            path = self.face_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), face_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            s.add(FaceSample(person_id=person_id, at=_naive(ts), quality=quality,
                             embedding=embedding.astype(np.float32).tobytes(), image=rel.as_posix()))
            person.last_seen = _naive(ts)
            s.flush()
            # 超過上限：刪掉品質最差的
            extra = s.scalars(select(FaceSample).where(FaceSample.person_id == person_id)
                              .order_by(FaceSample.quality.desc()).offset(self.max_samples)).all()
            for row in extra:
                self._unlink(row.image)
                s.delete(row)
            s.commit()

    def touch(self, person_id: int, ts: float) -> None:
        with self._lock, self._session() as s:
            person = s.get(FacePerson, person_id)
            if person:
                person.last_seen = _naive(ts)
                s.commit()

    # ---------- 讀取 ----------
    def gallery(self) -> tuple[dict[int, np.ndarray], dict[int, str]]:
        """{person_id: (樣本數, 128) 特徵矩陣}、{person_id: 顯示名稱}。"""
        feats: dict[int, list[np.ndarray]] = {}
        with self._session() as s:
            names = {p.id: p.display for p in s.scalars(select(FacePerson))}
            for row in s.scalars(select(FaceSample)):
                feats.setdefault(row.person_id, []).append(np.frombuffer(row.embedding, np.float32))
        return {pid: np.stack(v) for pid, v in feats.items() if pid in names}, names

    def list_people(self, photos_per_person: int = 6) -> list[dict]:
        with self._session() as s:
            counts = dict(s.execute(select(FaceSample.person_id, func.count()).group_by(FaceSample.person_id)).all())
            out = []
            for p in s.scalars(select(FacePerson).order_by(FacePerson.last_seen.desc())):
                photos = s.scalars(select(FaceSample).where(FaceSample.person_id == p.id)
                                   .order_by(FaceSample.quality.desc()).limit(photos_per_person)).all()
                out.append({
                    "id": p.id, "code": p.code, "name": p.name, "display": p.display,
                    "samples": counts.get(p.id, 0),
                    "created_at": iso_utc(p.created_at), "last_seen": iso_utc(p.last_seen),
                    "photos": [{"id": ph.id, "image": ph.image} for ph in photos],
                })
            return out

    def face_path(self, rel: str) -> Path | None:
        path = (self.face_dir / rel).resolve()
        if self.face_dir.resolve() not in path.parents or not path.is_file():
            return None
        return path

    # ---------- 網頁操作 ----------
    def rename(self, person_id: int, name: str | None) -> bool:
        with self._lock, self._session() as s:
            person = s.get(FacePerson, person_id)
            if person is None:
                return False
            person.name = (name or "").strip() or None
            display = person.display
            s.commit()
        self.events.relink_face([person_id], person_id, display)
        return True

    def merge(self, target_id: int, source_ids: list[int]) -> bool:
        """把 source 的樣本與事件全部併到 target，再刪掉 source。"""
        source_ids = [i for i in source_ids if i != target_id]
        with self._lock, self._session() as s:
            target = s.get(FacePerson, target_id)
            sources = [s.get(FacePerson, i) for i in source_ids]
            if target is None or not source_ids or any(p is None for p in sources):
                return False
            for row in s.scalars(select(FaceSample).where(FaceSample.person_id.in_(source_ids))):
                row.person_id = target_id
            seen = [p.last_seen for p in [target, *sources] if p.last_seen]
            target.last_seen = max(seen) if seen else None
            for p in sources:
                s.delete(p)
            display = target.display
            s.commit()
        self.events.relink_face([target_id, *source_ids], target_id, display)
        return True

    def delete_person(self, person_id: int) -> bool:
        with self._lock, self._session() as s:
            person = s.get(FacePerson, person_id)
            if person is None:
                return False
            for row in s.scalars(select(FaceSample).where(FaceSample.person_id == person_id)):
                self._unlink(row.image)
            s.execute(delete(FaceSample).where(FaceSample.person_id == person_id))
            s.delete(person)
            s.commit()
        self.events.relink_face([person_id], None, None)
        return True

    def delete_sample(self, sample_id: int) -> bool:
        with self._lock, self._session() as s:
            row = s.get(FaceSample, sample_id)
            if row is None:
                return False
            self._unlink(row.image)
            s.delete(row)
            s.commit()
            return True

    def _unlink(self, rel: str) -> None:
        path = self.face_dir / rel
        path.unlink(missing_ok=True)

    @staticmethod
    def now() -> datetime:
        return _now_naive()
