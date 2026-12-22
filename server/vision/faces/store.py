"""人臉代號與臉部樣本的資料庫（和事件共用同一個 SQLite）。

- face_people：每個人一筆，代號 P001、P002…，名字可在網頁修改。
- face_samples：每個人的臉部特徵（128 維）與臉部照片，照片放 data/faces/。
  每人最多保留 max_samples 張，超過就刪掉品質最差的。
"""

from __future__ import annotations

import logging
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from sqlalchemy import DateTime, Float, Integer, LargeBinary, String, delete, func, select
from sqlalchemy.orm import Mapped, mapped_column

from ..alerts.telegram_store import TelegramLink
from ..events import Base, EventStore, iso_utc

log = logging.getLogger(__name__)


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
        Base.metadata.create_all(events.engine, tables=[FacePerson.__table__, FaceSample.__table__, TelegramLink.__table__])
        self._session = events.session
        # 共用 EventStore 同一把鎖，避免共用 SQLite 檔時雙鎖寫入競爭
        self._lock = events._lock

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
        """{person_id: (樣本數, D) 已正規化特徵矩陣}、{person_id: 顯示名稱}。"""
        feats: dict[int, list[np.ndarray]] = {}
        with self._session() as s:
            names = {p.id: p.display for p in s.scalars(select(FacePerson))}
            for row in s.scalars(select(FaceSample)):
                if not row.embedding or len(row.embedding) % 4 != 0:
                    continue
                vec = np.frombuffer(row.embedding, np.float32).copy()
                if vec.size == 0:
                    continue
                norm = float(np.linalg.norm(vec))
                if norm > 1e-9:
                    vec /= norm
                feats.setdefault(row.person_id, []).append(vec)
        out: dict[int, np.ndarray] = {}
        for pid, vecs in feats.items():
            if pid not in names or not vecs:
                continue
            # 防呆：升級過程若曾混雜不同維度，取最常見維度避免 np.stack 報錯
            dim_counts: dict[int, int] = {}
            for v in vecs:
                dim_counts[v.size] = dim_counts.get(v.size, 0) + 1
            main_dim = max(dim_counts, key=dim_counts.get)  # type: ignore[arg-type]
            aligned = [v for v in vecs if v.size == main_dim]
            if aligned:
                out[pid] = np.stack(aligned)
        return out, names

    def person_embeddings(self, person_id: int) -> np.ndarray | None:
        """回傳單一人員目前的特徵矩陣（與資料庫淘汰後的結果完全一致）。"""
        vecs: list[np.ndarray] = []
        with self._session() as s:
            for row in s.scalars(select(FaceSample).where(FaceSample.person_id == person_id)):
                if not row.embedding or len(row.embedding) % 4 != 0:
                    continue
                v = np.frombuffer(row.embedding, np.float32).copy()
                norm = float(np.linalg.norm(v))
                if v.size > 0 and norm > 1e-9:
                    vecs.append(v / norm)
        if not vecs:
            return None
        dim_counts: dict[int, int] = {}
        for v in vecs:
            dim_counts[v.size] = dim_counts.get(v.size, 0) + 1
        main_dim = max(dim_counts, key=dim_counts.get)  # type: ignore[arg-type]
        aligned = [v for v in vecs if v.size == main_dim]
        return np.stack(aligned) if aligned else None

    def embedding_dims(self) -> set[int]:
        """回傳資料庫中現存人臉特徵向量的維度集合（例如 {128} 或 {512}）。"""
        with self._session() as s:
            return {
                len(b) // 4
                for (b,) in s.execute(select(FaceSample.embedding)).all()
                if b and len(b) % 4 == 0
            }

    def reembed_all(
        self,
        embed_crop: Callable[[np.ndarray], np.ndarray],
        expected_dim: int | None = None,
    ) -> int:
        """用新的特徵模型重算異維度的 112x112 樣本 embedding（鎖外推論、短鎖寫回，並清理圖檔已失的孤兒列）。"""
        with self._session() as s:
            candidates = [
                (row.id, row.image, (len(row.embedding) // 4) if (row.embedding and len(row.embedding) % 4 == 0) else 0)
                for row in s.scalars(select(FaceSample)).all()
            ]

        targets = [
            (rid, rel)
            for rid, rel, dim in candidates
            if expected_dim is None or dim != expected_dim
        ]
        if not targets:
            return 0

        # 在鎖外讀圖與推論，避免長時間佔用 SQLite 寫入鎖
        new_vecs: dict[int, bytes] = {}
        dangling_ids: list[int] = []
        for rid, rel in targets:
            path = self.face_dir / rel
            if not path.is_file():
                dangling_ids.append(rid)
                continue
            crop = cv2.imread(str(path))
            if crop is None or crop.size == 0:
                dangling_ids.append(rid)
                continue
            try:
                vec = np.asarray(embed_crop(crop), dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if expected_dim is not None and vec.size != expected_dim:
                continue
            norm = float(np.linalg.norm(vec))
            if norm > 1e-9:
                vec = vec / norm
            new_vecs[rid] = vec.tobytes()

        updated = 0
        removed = 0
        with self._lock, self._session() as s:
            for rid, blob in new_vecs.items():
                row = s.get(FaceSample, rid)
                if row is not None:
                    row.embedding = blob
                    updated += 1
            for rid in dangling_ids:
                row = s.get(FaceSample, rid)
                if row is not None:
                    s.delete(row)
                    removed += 1
            s.commit()
        if updated or removed:
            log.info("人臉特徵庫重算完成：更新 %d 張，清理無圖孤兒列 %d 筆", updated, removed)
        return updated

    def names(self) -> list[dict]:
        with self._session() as s:
            return [{"id": p.id, "name": p.name, "display": p.display} for p in s.scalars(select(FacePerson))]

    def named_ids(self) -> set[int]:
        """回傳已輸入自訂姓名（name 非空）的人員 id 集合。"""
        with self._session() as s:
            return {
                p.id
                for p in s.scalars(select(FacePerson))
                if p.name and p.name.strip()
            }

    def list_people(self, photos_per_person: int = 6) -> list[dict]:
        with self._session() as s:
            counts = dict(s.execute(select(FaceSample.person_id, func.count()).group_by(FaceSample.person_id)).all())
            telegram = {t.person_id: t.label for t in s.scalars(select(TelegramLink))}
            out = []
            for p in s.scalars(select(FacePerson).order_by(FacePerson.last_seen.desc())):
                photos = s.scalars(select(FaceSample).where(FaceSample.person_id == p.id)
                                   .order_by(FaceSample.quality.desc()).limit(photos_per_person)).all()
                out.append({
                    "id": p.id, "code": p.code, "name": p.name, "display": p.display,
                    "samples": counts.get(p.id, 0), "telegram": telegram.get(p.id),
                    "created_at": iso_utc(p.created_at), "last_seen": iso_utc(p.last_seen),
                    "photos": [{"id": ph.id, "image": ph.image} for ph in photos],
                })
            return out

    def list_samples(self, person_id: int) -> list[dict] | None:
        """回傳某人的全部臉部樣本（依時間由新到舊），並計算每張與質心的相似度與離群標記。"""
        with self._session() as s:
            if s.get(FacePerson, person_id) is None:
                return None
            rows = s.scalars(
                select(FaceSample)
                .where(FaceSample.person_id == person_id)
                .order_by(FaceSample.at.desc(), FaceSample.id.desc())
            ).all()

            vecs: list[np.ndarray | None] = []
            dim_counts: dict[int, int] = {}
            for row in rows:
                if not row.embedding or len(row.embedding) % 4 != 0:
                    vecs.append(None)
                    continue
                v = np.frombuffer(row.embedding, np.float32).copy()
                norm = float(np.linalg.norm(v))
                if v.size > 0 and norm > 1e-9:
                    v /= norm
                    vecs.append(v)
                    dim_counts[v.size] = dim_counts.get(v.size, 0) + 1
                else:
                    vecs.append(None)

            sims_map: dict[int, float] = {}
            outlier_ids: set[int] = set()
            if dim_counts:
                main_dim = max(dim_counts, key=dim_counts.get)  # type: ignore[arg-type]
                valid = [(row.id, v) for row, v in zip(rows, vecs) if v is not None and v.size == main_dim]
                if len(valid) >= 3:
                    mat = np.stack([v for _, v in valid])
                    centroid = mat.mean(axis=0)
                    c_norm = float(np.linalg.norm(centroid))
                    if c_norm > 1e-9:
                        centroid /= c_norm
                        sims = mat @ centroid
                        med = float(np.median(sims))
                        for (rid, _), sv in zip(valid, sims):
                            sv_f = float(sv)
                            sims_map[rid] = sv_f
                            if len(valid) >= 4 and (sv_f < 0.50 or (med - sv_f) > 0.20):
                                outlier_ids.add(rid)

            return [
                {
                    "id": row.id,
                    "person_id": row.person_id,
                    "at": iso_utc(row.at),
                    "quality": round(float(row.quality), 2),
                    "centroid_sim": round(sims_map[row.id], 2) if row.id in sims_map else None,
                    "outlier": row.id in outlier_ids,
                    "image": row.image,
                }
                for row in rows
            ]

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
            # Telegram 配對：目標沒有配對時沿用來源的
            links = s.scalars(select(TelegramLink).where(TelegramLink.person_id.in_(source_ids))).all()
            if links and s.get(TelegramLink, target_id) is None:
                links.pop(0).person_id = target_id
            for link in links:
                s.delete(link)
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
            s.execute(delete(TelegramLink).where(TelegramLink.person_id == person_id))
            s.delete(person)
            s.commit()
        self.events.relink_face([person_id], None, None)
        return True

    def delete_sample(self, sample_id: int) -> bool:
        return len(self.delete_samples([sample_id])[0]) > 0

    def delete_samples(self, sample_ids: list[int]) -> tuple[list[int], set[int]]:
        """批次刪除樣本，回傳 (實際刪除的 sample_id 清單, 受影響的 person_id 集合)。"""
        unique_ids = list(dict.fromkeys(int(i) for i in sample_ids))
        if not unique_ids:
            return [], set()
        deleted: list[int] = []
        affected: set[int] = set()
        with self._lock, self._session() as s:
            rows = s.scalars(select(FaceSample).where(FaceSample.id.in_(unique_ids))).all()
            for row in rows:
                affected.add(row.person_id)
                deleted.append(row.id)
                self._unlink(row.image)
                s.delete(row)
            s.flush()
            for pid in affected:
                src = s.get(FacePerson, pid)
                if src is not None:
                    src.last_seen = s.scalar(select(func.max(FaceSample.at)).where(FaceSample.person_id == pid))
            s.commit()
        return deleted, affected

    def split_samples(self, sample_ids: list[int], name: str | None = None) -> tuple[dict | None, set[int]]:
        """把指定樣本抽離成新人員（dismerge），回傳 (新人員資訊, 受影響的 person_id 集合)。"""
        unique_ids = list(dict.fromkeys(int(i) for i in sample_ids))
        if not unique_ids:
            return None, set()
        clean_name = (name or "").strip() or None
        with self._lock, self._session() as s:
            rows = s.scalars(select(FaceSample).where(FaceSample.id.in_(unique_ids))).all()
            if not rows:
                return None, set()
            source_ids = {r.person_id for r in rows}
            # 若所有選取樣本都來自同一人，且剛好把該人所有樣本全抽空，等同於單純改名，避免產生空殼人員
            if len(source_ids) == 1:
                only_pid = next(iter(source_ids))
                total_cnt = s.scalar(select(func.count()).where(FaceSample.person_id == only_pid)) or 0
                if len(rows) >= total_cnt:
                    return None, set()

            times = [r.at for r in rows if r.at is not None]
            now_dt = _now_naive()
            new_person = FacePerson(
                name=clean_name,
                created_at=min(times) if times else now_dt,
                last_seen=max(times) if times else now_dt,
            )
            s.add(new_person)
            s.flush()
            new_person.code = f"P{new_person.id:03d}"

            for row in rows:
                row.person_id = new_person.id

            # 更新來源人員的 last_seen
            s.flush()
            for pid in source_ids:
                src = s.get(FacePerson, pid)
                if src is not None:
                    src.last_seen = s.scalar(select(func.max(FaceSample.at)).where(FaceSample.person_id == pid))

            s.commit()
            info = {
                "id": new_person.id,
                "code": new_person.code,
                "name": new_person.name,
                "display": new_person.display,
                "moved": len(rows),
            }
            return info, source_ids | {new_person.id}

    def move_samples(self, sample_ids: list[int], target_id: int) -> tuple[int, set[int]]:
        """把指定樣本移到另一個既有人員，回傳 (實際移動張數, 受影響的 person_id 集合)。"""
        unique_ids = list(dict.fromkeys(int(i) for i in sample_ids))
        if not unique_ids:
            return 0, set()
        with self._lock, self._session() as s:
            target = s.get(FacePerson, target_id)
            if target is None:
                return 0, set()
            rows = s.scalars(
                select(FaceSample).where(
                    FaceSample.id.in_(unique_ids),
                    FaceSample.person_id != target_id,
                )
            ).all()
            if not rows:
                return 0, set()

            source_ids = {r.person_id for r in rows}
            moved_times = [r.at for r in rows if r.at is not None]
            for row in rows:
                row.person_id = target_id

            if moved_times:
                latest_moved = max(moved_times)
                if target.last_seen is None or latest_moved > target.last_seen:
                    target.last_seen = latest_moved

            s.flush()
            for pid in source_ids:
                src = s.get(FacePerson, pid)
                if src is not None:
                    src.last_seen = s.scalar(select(func.max(FaceSample.at)).where(FaceSample.person_id == pid))

            s.commit()
            return len(rows), source_ids | {target_id}

    def _unlink(self, rel: str) -> None:
        path = self.face_dir / rel
        path.unlink(missing_ok=True)

    @staticmethod
    def now() -> datetime:
        return _now_naive()
