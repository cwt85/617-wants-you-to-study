"""事件紀錄：SQLite（SQLAlchemy）+ 警報截圖（規格 2.7）。

- 資料庫存 UTC（SQLite 沒有時區型別，所以存「不帶時區的 UTC」），輸出給 API 時再標上時區。
- 截圖存原圖（不打碼），檔案放 data/snapshots/，資料庫只存相對路徑。
- 開門紀錄的截圖放 data/snapshots/passages/，依 zones.passage_photo_days 刪除。
- 其餘預設永久保留；若設定 retention.snapshot_days / event_days，由背景任務每日自動清理過期資料。
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import (
    Boolean, DateTime, Float, Integer, String, Text, and_, create_engine, func, inspect, or_, select, text, update,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

log = logging.getLogger(__name__)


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
    false_positive: Mapped[bool] = mapped_column(Boolean, default=False)
    feedback_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    feedback_note: Mapped[str | None] = mapped_column(String(200), nullable=True)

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
            "false_positive": bool(self.false_positive),
            "feedback_label": self.feedback_label,
            "feedback_note": self.feedback_note,
        }


class ZoneEventRow(Base):
    __tablename__ = "zone_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, index=True)
    person_no: Mapped[int] = mapped_column(Integer)
    person_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    face_person_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    direction: Mapped[str] = mapped_column(String(3))  # in / out
    passage_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)  # 所屬的開門紀錄
    intrusion: Mapped[bool] = mapped_column(Boolean, default=False)
    swipe_verified: Mapped[bool] = mapped_column(Boolean, default=False)  # intrusion 是否由已接上的刷卡來源核對
    snapshot: Mapped[str | None] = mapped_column(String(255), nullable=True)
    false_positive: Mapped[bool] = mapped_column(Boolean, default=False)
    feedback_note: Mapped[str | None] = mapped_column(String(200), nullable=True)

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
            "false_positive": bool(self.false_positive),
            "feedback_note": self.feedback_note,
        }


class DoorPassage(Base):
    """一次開門：系統算到的進出人數，以及人工確認的人數。

    人工確認不改動進出事件，只把差額計入場域人數。
    """

    __tablename__ = "door_passages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime)
    closed_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    auto_in: Mapped[int] = mapped_column(Integer, default=0)
    auto_out: Mapped[int] = mapped_column(Integer, default=0)
    count_in: Mapped[int | None] = mapped_column(Integer, nullable=True)   # 人工確認；NULL = 尚未確認
    count_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    photos: Mapped[str | None] = mapped_column(Text, nullable=True)        # 截圖相對路徑（JSON 陣列）

    @property
    def reviewed(self) -> bool:
        return self.count_in is not None and self.count_out is not None

    @property
    def delta(self) -> int:
        """人工確認與系統計數的淨人數差。"""
        return (self.count_in - self.count_out) - (self.auto_in - self.auto_out) if self.reviewed else 0


# 接上刷卡來源後確定沒有刷卡、也沒被標記誤報的進出
_UNSWIPED = and_(ZoneEventRow.intrusion.is_(True), ZoneEventRow.swipe_verified.is_(True),
                 ZoneEventRow.false_positive.is_(False))
_NEEDS_REVIEW = and_(
    DoorPassage.count_in.is_(None),
    or_(and_(DoorPassage.auto_in == 0, DoorPassage.auto_out == 0),
        and_(DoorPassage.auto_in > 0, DoorPassage.auto_out > 0),
        select(ZoneEventRow.id).where(ZoneEventRow.passage_id == DoorPassage.id, _UNSWIPED).exists()),
)


class OccupancyBase(Base):
    """場域人數的起算點：場域人數 = count + carry + 之後進場 − 之後離場 + 之後開門紀錄的人工確認差額。

    第一筆是系統建立的起點，其餘是網頁上的手動修正。復原只標記 undone_at，紀錄不刪除。
    """

    __tablename__ = "occupancy_bases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, index=True)
    manual: Mapped[bool] = mapped_column(Boolean, default=True)
    before: Mapped[int] = mapped_column(Integer, default=0)  # 修正前的場域人數
    count: Mapped[int] = mapped_column(Integer, default=0)   # 修正後的場域人數
    carry: Mapped[int] = mapped_column(Integer, default=0)   # 已被自動清理的進出事件淨人數
    note: Mapped[str | None] = mapped_column(String(200), nullable=True)
    undone_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "at": iso_utc(self.at),
            "before": self.before,
            "count": self.count,
            "note": self.note,
            "undone_at": iso_utc(self.undone_at),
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
            connect_args={"check_same_thread": False, "timeout": 15.0},  # 允許跨執行緒使用並避免鎖定逾時
        )
        with self.engine.begin() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL"))
            conn.execute(text("PRAGMA busy_timeout=15000"))
        Base.metadata.create_all(self.engine)
        self._migrate()
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        self._lock = threading.Lock()

    def _migrate(self) -> None:
        """舊資料庫補上後來新增的欄位（create_all 不會改已存在的資料表）。"""
        migrations = {
            "behavior_events": [
                ("face_person_id", "INTEGER"),
                ("false_positive", "INTEGER NOT NULL DEFAULT 0"),
                ("feedback_label", "VARCHAR(32)"),
                ("feedback_note", "VARCHAR(200)"),
            ],
            "zone_events": [
                ("face_person_id", "INTEGER"),
                ("false_positive", "INTEGER NOT NULL DEFAULT 0"),
                ("feedback_note", "VARCHAR(200)"),
                ("passage_id", "INTEGER"),
                ("swipe_verified", "INTEGER NOT NULL DEFAULT 0"),
            ],
        }
        insp = inspect(self.engine)
        with self.engine.begin() as conn:
            for table, cols in migrations.items():
                existing = {c["name"] for c in insp.get_columns(table)}
                for column, col_sql in cols:
                    if column not in existing:
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_sql}"))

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

    @staticmethod
    def _rmdir_if_empty(folder: Path, root: Path) -> None:
        if folder == root or root not in folder.parents or not folder.is_dir():
            return
        try:
            next(folder.iterdir())
        except StopIteration:
            try:
                folder.rmdir()
            except OSError:
                pass
        except OSError:
            pass

    def _unlink_snapshot(self, rel: str | None) -> int:
        """刪除截圖檔案與闖空門雙圖的第二張（*_2.jpg），嚴格限定在 snapshot_dir 內。"""
        if not rel:
            return 0
        removed = 0
        root = self.snapshot_dir.resolve()
        p_rel = Path(rel)
        # 主圖固定不以 _2 代表副圖（例如 intrusion_2.jpg 是 #2 的主圖，其副圖是 intrusion_2_2.jpg）
        candidates = [rel, (p_rel.parent / f"{p_rel.stem}_2{p_rel.suffix}").as_posix()]
        for item in candidates:
            target = (self.snapshot_dir / item).resolve()
            if root in target.parents and target.is_file():
                try:
                    target.unlink()
                    removed += 1
                except OSError:
                    pass
        self._rmdir_if_empty((self.snapshot_dir / p_rel.parent).resolve(), root)
        return removed

    def cleanup(
        self,
        snapshot_days: int | None = None,
        event_days: int | None = None,
        now: datetime | None = None,
        passage_photo_days: int | None = None,
    ) -> dict[str, int]:
        """依真實 UTC 時間清理過期截圖（含 _2.jpg 與日期目錄孤兒檔）與過期事件；不碰進行中事件與 data/faces/。"""
        ref = (now.astimezone(timezone.utc).replace(tzinfo=None) if now and now.tzinfo else now) or datetime.now(
            timezone.utc
        ).replace(tzinfo=None)
        deleted_events = 0
        deleted_snapshots = 0
        snaps_to_unlink: list[str] = []
        passage_photos: list[str] = []

        # 資料庫更新在鎖內快速完成，實體檔刪除移到鎖外避免阻塞分析執行緒寫入
        with self._lock, self._session() as s:
            if event_days and event_days > 0:
                ev_cutoff = ref - timedelta(days=int(event_days))
                old_behaviors = s.scalars(
                    select(BehaviorEvent).where(
                        BehaviorEvent.ended_at.is_not(None),
                        BehaviorEvent.started_at < ev_cutoff,
                    )
                ).all()
                for row in old_behaviors:
                    if row.snapshot:
                        snaps_to_unlink.append(row.snapshot)
                    s.delete(row)
                    deleted_events += 1
                old_zones = s.scalars(select(ZoneEventRow).where(ZoneEventRow.at < ev_cutoff)).all()
                # 刪除進出事件前，先把淨人數併入起算點，場域人數才不會因清理而改變
                for base in s.scalars(select(OccupancyBase)):
                    base.carry += sum(1 if z.direction == "in" else -1 for z in old_zones if z.at > base.at)
                for row in old_zones:
                    if row.snapshot:
                        snaps_to_unlink.append(row.snapshot)
                    s.delete(row)
                    deleted_events += 1
                old_passages = s.scalars(select(DoorPassage).where(DoorPassage.closed_at < ev_cutoff)).all()
                for base in s.scalars(select(OccupancyBase)):
                    base.carry += sum(p.delta for p in old_passages if p.closed_at > base.at)
                for row in old_passages:
                    passage_photos += json.loads(row.photos or "[]")
                    s.delete(row)
                    deleted_events += 1

            photo_days = min((int(d) for d in (passage_photo_days, snapshot_days) if d and d > 0), default=0)
            if photo_days:
                for row in s.scalars(select(DoorPassage).where(
                        DoorPassage.photos.is_not(None), DoorPassage.closed_at < ref - timedelta(days=photo_days))):
                    passage_photos += json.loads(row.photos)
                    row.photos = None

            if snapshot_days and snapshot_days > 0:
                snap_cutoff = ref - timedelta(days=int(snapshot_days))
                snap_behaviors = s.scalars(
                    select(BehaviorEvent).where(
                        BehaviorEvent.snapshot.is_not(None),
                        BehaviorEvent.started_at < snap_cutoff,
                    )
                ).all()
                for row in snap_behaviors:
                    snaps_to_unlink.append(row.snapshot)
                    row.snapshot = None
                snap_zones = s.scalars(
                    select(ZoneEventRow).where(
                        ZoneEventRow.snapshot.is_not(None),
                        ZoneEventRow.at < snap_cutoff,
                    )
                ).all()
                for row in snap_zones:
                    snaps_to_unlink.append(row.snapshot)
                    row.snapshot = None

            s.commit()

        # 鎖外刪除對應實體檔案與伴隨 _2.jpg
        for rel in dict.fromkeys(snaps_to_unlink):
            deleted_snapshots += self._unlink_snapshot(rel)
        for rel in passage_photos:
            path = self.snapshot_path(rel)
            if path is not None:
                path.unlink(missing_ok=True)
                deleted_snapshots += 1
                self._rmdir_if_empty(path.parent, self.snapshot_dir.resolve())

        # 掃尾：刪除 snapshot_dir 內早於 snap_cutoff 的 YYYY-MM-DD 目錄殘留孤兒檔
        if snapshot_days and snapshot_days > 0:
            cutoff_date = (ref - timedelta(days=int(snapshot_days))).date()
            root = self.snapshot_dir.resolve()
            if root.is_dir():
                for child in list(root.iterdir()):
                    if not child.is_dir():
                        continue
                    try:
                        folder_date = date.fromisoformat(child.name)
                    except ValueError:
                        continue
                    if folder_date < cutoff_date:
                        for f in list(child.glob("*.jpg")):
                            try:
                                f.unlink()
                                deleted_snapshots += 1
                            except OSError:
                                pass
                        self._rmdir_if_empty(child.resolve(), root)

        if deleted_events or deleted_snapshots:
            log.info("資料自動清理完成：刪除事件 %d 筆、截圖 %d 張", deleted_events, deleted_snapshots)
        return {"deleted_events": deleted_events, "deleted_snapshots": deleted_snapshots}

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

    def list_behaviors(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        behavior: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        false_positive: bool | None = None,
    ) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(BehaviorEvent)
            if behavior:
                q = q.where(BehaviorEvent.behavior == behavior)
            if since:
                q = q.where(BehaviorEvent.started_at >= since.astimezone(timezone.utc).replace(tzinfo=None))
            if until:
                q = q.where(BehaviorEvent.started_at < until.astimezone(timezone.utc).replace(tzinfo=None))
            if false_positive is not None:
                q = q.where(BehaviorEvent.false_positive.is_(false_positive))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = s.scalars(q.order_by(BehaviorEvent.started_at.desc()).limit(limit).offset(offset)).all()
            return total, [r.to_dict() for r in rows]

    def set_behavior_feedback(
        self,
        event_id: int,
        *,
        false_positive: bool,
        feedback_label: str | None = None,
        feedback_note: str | None = None,
    ) -> dict | None:
        with self._lock, self._session() as s:
            row = s.get(BehaviorEvent, event_id)
            if row is None:
                return None
            row.false_positive = bool(false_positive)
            if false_positive:
                row.feedback_label = (feedback_label or "").strip() or None
                row.feedback_note = (feedback_note or "").strip() or None
            else:
                row.feedback_label = None
                row.feedback_note = None
            s.commit()
            return row.to_dict()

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

    def mark_intrusion(self, zone_event_id: int, snapshot: str | None = None, *, verified: bool = False) -> None:
        with self._lock, self._session() as s:
            row = s.get(ZoneEventRow, zone_event_id)
            if row:
                row.intrusion = True
                row.swipe_verified = verified
                if snapshot:
                    row.snapshot = snapshot
                s.commit()

    def list_zone_events(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        since: datetime | None = None,
        intrusion_only: bool = False,
        false_positive: bool | None = None,
    ) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(ZoneEventRow)
            if since:
                q = q.where(ZoneEventRow.at >= since.astimezone(timezone.utc).replace(tzinfo=None))
            if intrusion_only:
                q = q.where(ZoneEventRow.intrusion.is_(True))
            if false_positive is not None:
                q = q.where(ZoneEventRow.false_positive.is_(false_positive))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = s.scalars(q.order_by(ZoneEventRow.at.desc()).limit(limit).offset(offset)).all()
            return total, [r.to_dict() for r in rows]

    def set_zone_feedback(
        self,
        zone_event_id: int,
        *,
        false_positive: bool,
        feedback_note: str | None = None,
    ) -> dict | None:
        with self._lock, self._session() as s:
            row = s.get(ZoneEventRow, zone_event_id)
            if row is None:
                return None
            row.false_positive = bool(false_positive)
            row.feedback_note = ((feedback_note or "").strip() or None) if false_positive else None
            s.commit()
            return row.to_dict()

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

    # ---------- 開門紀錄 ----------
    def add_passage(self, *, opened_at: float, closed_at: float, events: list[tuple[int, str]],
                    photos: list[tuple[float, bytes]]) -> int:
        """events = [(進出事件 id, in/out)]，photos = [(時間, JPEG)]。"""
        paths = []
        for i, (ts, jpg) in enumerate(photos, 1):
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            rel = Path("passages") / dt.strftime("%Y-%m-%d") / f"{dt.strftime('%H%M%S_%f')}_{i}.jpg"
            path = self.snapshot_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpg)
            paths.append(rel.as_posix())
        with self._lock, self._session() as s:
            row = DoorPassage(
                opened_at=_utc_naive(opened_at), closed_at=_utc_naive(closed_at),
                auto_in=sum(d == "in" for _, d in events), auto_out=sum(d == "out" for _, d in events),
                photos=json.dumps(paths) if paths else None,
            )
            s.add(row)
            s.flush()
            if events:
                s.execute(update(ZoneEventRow).where(ZoneEventRow.id.in_([i for i, _ in events]))
                          .values(passage_id=row.id))
            s.commit()
            return row.id

    def _passage_dicts(self, s: Session, rows: list[DoorPassage]) -> list[dict]:
        base = self._active_base(s)
        people: dict[int, list[dict]] = {}
        for z in s.scalars(select(ZoneEventRow).where(ZoneEventRow.passage_id.in_([r.id for r in rows]))
                           .order_by(ZoneEventRow.at)):
            people.setdefault(z.passage_id, []).append(
                {"direction": z.direction, "person_no": z.person_no, "person_name": z.person_name,
                 "unswiped": z.intrusion and z.swipe_verified and not z.false_positive})
        out = []
        for r in rows:
            counted = base is None or r.closed_at > base.at  # 較早的紀錄已被後來的手動修正涵蓋
            events = people.get(r.id, [])
            reasons = []  # 需要人工確認的原因；空的代表直接採用系統計數
            if not r.auto_in and not r.auto_out:
                reasons.append("nobody")
            if r.auto_in and r.auto_out:
                reasons.append("mixed")
            if any(e["unswiped"] for e in events):
                reasons.append("no_swipe")
            if r.reviewed:
                status = "reviewed"
            elif not reasons:
                status = "auto"
            else:
                status = "pending" if counted else "settled"
            out.append({
                "id": r.id,
                "opened_at": iso_utc(r.opened_at),
                "closed_at": iso_utc(r.closed_at),
                "auto_in": r.auto_in,
                "auto_out": r.auto_out,
                "count_in": r.count_in,
                "count_out": r.count_out,
                "reviewed_at": iso_utc(r.reviewed_at),
                "reasons": reasons,
                "status": status,
                "affects_occupancy": counted,
                "events": events,
                "photos": json.loads(r.photos or "[]"),
            })
        return out

    def _pending_filter(self, s: Session):
        base = self._active_base(s)
        return _NEEDS_REVIEW if base is None else and_(_NEEDS_REVIEW, DoorPassage.closed_at > base.at)

    def pending_passages(self) -> int:
        with self._session() as s:
            return s.scalar(select(func.count()).select_from(DoorPassage).where(self._pending_filter(s))) or 0

    def list_passages(self, *, limit: int = 50, offset: int = 0, pending_only: bool = False) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(DoorPassage)
            if pending_only:
                q = q.where(self._pending_filter(s))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = list(s.scalars(q.order_by(DoorPassage.opened_at.desc()).limit(limit).offset(offset)))
            return total, self._passage_dicts(s, rows)

    def passage_accuracy(self) -> dict:
        """人工核對過的紀錄裡，系統計數與人工確認完全相同的筆數。"""
        correct = and_(DoorPassage.count_in == DoorPassage.auto_in, DoorPassage.count_out == DoorPassage.auto_out)
        with self._session() as s:
            reviewed, matched = s.execute(
                select(func.count(), func.count().filter(correct)).select_from(DoorPassage)
                .where(DoorPassage.count_in.is_not(None))).one()
        return {"reviewed": reviewed, "correct": matched}

    def review_passage(self, passage_id: int, count_in: int | None, count_out: int | None, *, ts: float) -> dict | None:
        """人工確認一次開門的進出人數；兩者皆為 None 時取消確認。"""
        with self._lock, self._session() as s:
            row = s.get(DoorPassage, passage_id)
            if row is None:
                return None
            row.count_in, row.count_out = count_in, count_out
            row.reviewed_at = _utc_naive(ts) if row.reviewed else None
            s.commit()
            return self._passage_dicts(s, [row])[0]

    # ---------- 場域人數 ----------
    def init_occupancy(self, since: datetime) -> None:
        """第一次使用時建立起算點：從 since 起累計。已有起算點就不動。"""
        with self._lock, self._session() as s:
            if s.scalar(select(func.count()).select_from(OccupancyBase)):
                return
            s.add(OccupancyBase(at=since.astimezone(timezone.utc).replace(tzinfo=None), manual=False))
            s.commit()

    @staticmethod
    def _active_base(s: Session) -> OccupancyBase | None:
        return s.scalars(select(OccupancyBase).where(OccupancyBase.undone_at.is_(None))
                         .order_by(OccupancyBase.id.desc()).limit(1)).first()

    def _occupancy(self, s: Session) -> int:
        base = self._active_base(s)
        q = select(ZoneEventRow.direction, func.count()).group_by(ZoneEventRow.direction)
        if base is not None:
            q = q.where(ZoneEventRow.at > base.at)
        counts = {d: c for d, c in s.execute(q).all()}
        start = base.count + base.carry if base is not None else 0
        reviewed = select(DoorPassage).where(DoorPassage.count_in.is_not(None))
        if base is not None:
            reviewed = reviewed.where(DoorPassage.closed_at > base.at)
        return start + counts.get("in", 0) - counts.get("out", 0) + sum(p.delta for p in s.scalars(reviewed))

    def occupancy(self) -> int:
        """場域人數，跨日與重新啟動都延續；漏算時可能是負數。"""
        with self._session() as s:
            return self._occupancy(s)

    def correct_occupancy(self, count: int, *, ts: float, note: str | None = None) -> dict:
        """把場域人數改成 count，之後的進出從這個數字加減。進出事件不變。"""
        with self._lock, self._session() as s:
            row = OccupancyBase(at=_utc_naive(ts), manual=True, before=self._occupancy(s), count=count,
                                note=(note or "").strip() or None)
            s.add(row)
            s.commit()
            return row.to_dict()

    def undo_occupancy(self, base_id: int, *, ts: float) -> dict | None:
        """復原最近一次有效的手動修正；不是最近一次就回傳 None。"""
        with self._lock, self._session() as s:
            row = self._active_base(s)
            if row is None or not row.manual or row.id != base_id:
                return None
            row.undone_at = _utc_naive(ts)
            s.commit()
            return row.to_dict()

    def list_occupancy_corrections(self, *, limit: int = 50, offset: int = 0) -> tuple[int, list[dict]]:
        with self._session() as s:
            q = select(OccupancyBase).where(OccupancyBase.manual.is_(True))
            total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
            rows = s.scalars(q.order_by(OccupancyBase.id.desc()).limit(limit).offset(offset)).all()
            return total, [r.to_dict() for r in rows]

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
