"""事件紀錄：SQLite（SQLAlchemy）+ 警報截圖（規格 2.7）。

- 資料庫存 UTC（SQLite 沒有時區型別，所以存「不帶時區的 UTC」），輸出給 API 時再標上時區。
- 截圖存原圖（不打碼），檔案放 data/snapshots/，資料庫只存相對路徑。
- 資料永久保留，不自動刪除。
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine, func, inspect, select, text, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


def _utc_naive(ts: float) -> datetime:
    """Unix timestamp → 不帶時區的 UTC datetime（存進 SQLite 用）。"""
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)


def iso_utc(dt: datetime | None) -> str | None:
    """資料庫讀出的 UTC datetime → ISO 字串（帶 +00:00，前端可正確轉成台北時間）。"""
    return dt.replace(tzinfo=timezone.utc).isoformat() if dt else None


class BehaviorEvent(Base):
    __tablename__ = "behavior_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)  # NULL = 進行中
    person_no: Mapped[int] = mapped_column(Integer)                  # 當天流水號
    person_name: Mapped[str | None] = mapped_column(String(64), nullable=True)  # 人名或人臉代號（顯示用）
    face_person_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)  # 人臉歸人的對象
    behavior: Mapped[str] = mapped_column(String(8), index=True)     # B1~B6
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)  # 多模態描述
    snapshot: Mapped[str | None] = mapped_column(String(255), nullable=True)     # 相對於 snapshots/ 的路徑
    alerts_sent: Mapped[int] = mapped_column(Integer, default=0)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "started_at": iso_utc(self.started_at),
            "ended_at": iso_utc(self.ended_at),
            "person_no": self.person_no,
            "person_name": self.person_name,
            "face_person_id": self.face_person_id,
            "behavior": self.behavior,
            "duration_s": round(self.duration_s, 1),
            "confidence": round(self.confidence, 2),
            "description": self.description,
            "snapshot": self.snapshot,
            "alerts_sent": self.alerts_sent,
        }


class ZoneEventRow(Base):
    __tablename__ = "zone_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, index=True)
    person_no: Mapped[int] = mapped_column(Integer)
    person_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    face_person_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    direction: Mapped[str] = mapped_column(String(3))  # in / out
    intrusion: Mapped[bool] = mapped_column(Boolean, default=False)
    snapshot: Mapped[str | None] = mapped_column(String(255), nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "at": iso_utc(self.at),
            "person_no": self.person_no,
            "person_name": self.person_name,
            "face_person_id": self.face_person_id,
            "direction": self.direction,
            "intrusion": self.intrusion,
            "snapshot": self.snapshot,
        }


class EventStore:
    """所有資料庫與截圖操作都經過這裡；分析執行緒與 API 執行緒共用，所以加鎖。"""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.snapshot_dir = self.data_dir / "snapshots"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        db_path = self.data_dir / "events.db"
        self.engine = create_engine(
            f"sqlite:///{db_path.as_posix()}",
            connect_args={"check_same_thread": False},  # 允許跨執行緒使用
        )
        Base.metadata.create_all(self.engine)
        self._migrate()
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        self._lock = threading.Lock()

    def _migrate(self) -> None:
        """舊資料庫補上後來新增的欄位（create_all 不會改已存在的資料表）。"""
        added = {"behavior_events": "face_person_id", "zone_events": "face_person_id"}
        insp = inspect(self.engine)
        with self.engine.begin() as conn:
            for table, column in added.items():
                if column not in {c["name"] for c in insp.get_columns(table)}:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} INTEGER"))

    # ---------- 截圖 ----------
    def save_snapshot(self, image: np.ndarray, ts: float, tag: str) -> str:
        """存 JPEG，回傳相對路徑（例如 2026-12-13/153012_B1_3.jpg）。日期目錄用 UTC 日期。"""
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        rel = Path(dt.strftime("%Y-%m-%d")) / f"{dt.strftime('%H%M%S_%f')}_{tag}.jpg"
        path = self.snapshot_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return rel.as_posix()

    def snapshot_path(self, rel: str) -> Path | None:
        """把相對路徑轉成實際檔案路徑，並擋掉 ../ 之類跳出目錄的請求。"""
        path = (self.snapshot_dir / rel).resolve()
        if self.snapshot_dir.resolve() not in path.parents or not path.is_file():
            return None
        return path

    # ---------- 行為事件 ----------
    def open_behavior(self, *, start: float, person_no: int, person_name: str | None, behavior: str,
                      duration: float, confidence: float, description: str | None, snapshot: str | None,
                      face_person_id: int | None = None) -> int:
        with self._lock, self._session() as s:
            row = BehaviorEvent(
                started_at=_utc_naive(start), person_no=person_no, person_name=person_name,
                face_person_id=face_person_id,
                behavior=behavior, duration_s=duration, confidence=confidence,
                description=description, snapshot=snapshot, alerts_sent=1,
            )
            s.add(row)
            s.commit()
            return row.id

    def update_behavior(self, event_id: int, *, duration: float | None = None, confidence: float | None = None,
                        end: float | None = None, description: str | None = None,
                        alert_sent: bool = False) -> None:
        with self._lock, self._session() as s:
            row = s.get(BehaviorEvent, event_id)
            if row is None:
                return
            if duration is not None:
                row.duration_s = duration
            if confidence is not None:
                row.confidence = confidence
            if end is not None:
                row.ended_at = _utc_naive(end)
            if description:
                row.description = description
            if alert_sent:
                row.alerts_sent += 1
            s.commit()

    def close_dangling(self) -> None:
        """程式上次異常結束留下的「進行中」事件，用 開始時間 + 持續秒數 補上結束時間。"""
        from datetime import timedelta

        with self._lock, self._session() as s:
            for row in s.scalars(select(BehaviorEvent).where(BehaviorEvent.ended_at.is_(None))):
                row.ended_at = row.started_at + timedelta(seconds=row.duration_s)
            s.commit()

    def list_behaviors(self, *, limit: int = 50, offset: int = 0, behavior: str | None = None,
                       since: datetime | None = None, until: datetime | None = None) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(BehaviorEvent)
            if behavior:
                q = q.where(BehaviorEvent.behavior == behavior)
            if since:
                q = q.where(BehaviorEvent.started_at >= since.astimezone(timezone.utc).replace(tzinfo=None))
            if until:
                q = q.where(BehaviorEvent.started_at < until.astimezone(timezone.utc).replace(tzinfo=None))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = s.scalars(q.order_by(BehaviorEvent.started_at.desc()).limit(limit).offset(offset)).all()
            return total, [r.to_dict() for r in rows]

    # ---------- 進出事件 ----------
    def add_zone_event(self, *, ts: float, person_no: int, person_name: str | None, direction: str,
                       intrusion: bool = False, snapshot: str | None = None,
                       face_person_id: int | None = None) -> int:
        with self._lock, self._session() as s:
            row = ZoneEventRow(at=_utc_naive(ts), person_no=person_no, person_name=person_name,
                               face_person_id=face_person_id,
                               direction=direction, intrusion=intrusion, snapshot=snapshot)
            s.add(row)
            s.commit()
            return row.id

    def mark_intrusion(self, zone_event_id: int, snapshot: str | None = None) -> None:
        with self._lock, self._session() as s:
            row = s.get(ZoneEventRow, zone_event_id)
            if row:
                row.intrusion = True
                if snapshot:
                    row.snapshot = snapshot
                s.commit()

    def list_zone_events(self, *, limit: int = 50, offset: int = 0,
                         since: datetime | None = None) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(ZoneEventRow)
            if since:
                q = q.where(ZoneEventRow.at >= since.astimezone(timezone.utc).replace(tzinfo=None))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = s.scalars(q.order_by(ZoneEventRow.at.desc()).limit(limit).offset(offset)).all()
            return total, [r.to_dict() for r in rows]

    def zone_counts(self, since: datetime) -> dict:
        with self._session() as s:
            since_utc = since.astimezone(timezone.utc).replace(tzinfo=None)
            rows = s.execute(
                select(ZoneEventRow.direction, func.count())
                .where(ZoneEventRow.at >= since_utc)
                .group_by(ZoneEventRow.direction)
            ).all()
            intrusions = s.scalar(
                select(func.count()).select_from(ZoneEventRow)
                .where(ZoneEventRow.at >= since_utc, ZoneEventRow.intrusion.is_(True))
            ) or 0
        counts = {d: c for d, c in rows}
        return {"in": counts.get("in", 0), "out": counts.get("out", 0), "intrusions": intrusions}

    # ---------- 事件與人臉歸人的連結 ----------
    def link_face(self, person_no: int, since: datetime, face_person_id: int, display: str) -> None:
        """當天某個編號認出是誰之後，把這個編號今天的事件補上人名（事件可能比認出臉還早發生）。"""
        since_utc = since.astimezone(timezone.utc).replace(tzinfo=None)
        with self._lock, self._session() as s:
            for model, col in ((BehaviorEvent, BehaviorEvent.started_at), (ZoneEventRow, ZoneEventRow.at)):
                s.execute(update(model).where(model.person_no == person_no, col >= since_utc,
                                              model.face_person_id.is_(None))
                          .values(face_person_id=face_person_id, person_name=display))
            s.commit()

    def relink_face(self, old_ids: list[int], new_id: int | None, display: str | None) -> None:
        """合併、改名、刪除人臉代號時，同步更新所有相關事件。"""
        with self._lock, self._session() as s:
            for model in (BehaviorEvent, ZoneEventRow):
                s.execute(update(model).where(model.face_person_id.in_(old_ids))
                          .values(face_person_id=new_id, person_name=display))
            s.commit()

    def session(self) -> Session:
        return self._session()
