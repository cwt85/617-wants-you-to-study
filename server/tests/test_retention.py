"""資料保留與自動清理測試：截圖 30 天（含 _2.jpg 與空目錄）、事件 90 天、不刪進行中事件與人臉樣本。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from vision.events import EventStore


def test_cleanup_snapshots_events_and_orphans(tmp_path):
    store = EventStore(tmp_path / "data")
    img = np.full((60, 80, 3), 100, dtype=np.uint8)
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)

    # 1) 100 天前已結束事件 → 應連同事件與截圖一併刪除
    ts_100 = (now - timedelta(days=100)).timestamp()
    snap_100 = store.save_snapshot(img, ts_100, "B0_1")
    ev_100 = store.open_behavior(
        start=ts_100, person_no=1, person_name=None, behavior="B0",
        duration=20, confidence=0.85, description="滑手機", snapshot=snap_100,
    )
    store.update_behavior(ev_100, end=ts_100 + 20)

    # 2) 100 天前「進行中」事件（ended_at=None）→ 不刪事件本身，但過期截圖會被清為 None
    ev_ongoing = store.open_behavior(
        start=ts_100, person_no=2, person_name=None, behavior="B0",
        duration=20, confidence=0.85, description="滑手機", snapshot=None,
    )

    # 3) 40 天前事件與雙圖闖空門 → 保留事件，刪除截圖（含 _2.jpg）並清空 DB snapshot
    ts_40 = (now - timedelta(days=40)).timestamp()
    snap_40 = store.save_snapshot(img, ts_40, "B0_3")
    ev_40 = store.open_behavior(
        start=ts_40, person_no=3, person_name=None, behavior="B0",
        duration=15, confidence=0.85, description="躺著", snapshot=snap_40,
    )
    store.update_behavior(ev_40, end=ts_40 + 15)

    z_snap1 = store.save_snapshot(img, ts_40, "intrusion_4")
    z_snap2 = store.save_snapshot(img, ts_40, "intrusion_4_2")
    z_id = store.add_zone_event(ts=ts_40, person_no=4, person_name=None, direction="in", intrusion=True, snapshot=z_snap1)
    assert z_id > 0

    # 4) 5 天前事件與截圖 → 完整保留
    ts_5 = (now - timedelta(days=5)).timestamp()
    snap_5 = store.save_snapshot(img, ts_5, "B0_5")
    ev_5 = store.open_behavior(
        start=ts_5, person_no=5, person_name=None, behavior="B0",
        duration=15, confidence=0.85, description="滑手機", snapshot=snap_5,
    )
    store.update_behavior(ev_5, end=ts_5 + 15)

    # 建一個 faces 目錄確認不被動到
    face_file = tmp_path / "data" / "faces" / "keep.jpg"
    face_file.parent.mkdir(parents=True, exist_ok=True)
    face_file.write_bytes(b"face")

    stats = store.cleanup(snapshot_days=30, event_days=90, now=now)
    assert stats["deleted_events"] == 1
    assert stats["deleted_snapshots"] >= 4

    # 檢查行為事件狀態
    _, rows = store.list_behaviors(limit=20)
    by_id = {r["id"]: r for r in rows}
    assert ev_100 not in by_id
    assert ev_ongoing in by_id
    assert ev_40 in by_id and by_id[ev_40]["snapshot"] is None
    assert ev_5 in by_id and by_id[ev_5]["snapshot"] == snap_5

    # 檢查實體檔案
    assert store.snapshot_path(snap_100) is None
    assert store.snapshot_path(snap_40) is None
    assert store.snapshot_path(z_snap1) is None
    assert store.snapshot_path(z_snap2) is None
    assert store.snapshot_path(snap_5) is not None
    assert face_file.exists()


def test_cleanup_disabled_when_zero_or_none(tmp_path):
    store = EventStore(tmp_path / "data")
    img = np.full((60, 80, 3), 100, dtype=np.uint8)
    old = datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc)
    snap = store.save_snapshot(img, old.timestamp(), "B0_1")
    ev = store.open_behavior(
        start=old.timestamp(), person_no=1, person_name=None, behavior="B0",
        duration=10, confidence=0.85, description=None, snapshot=snap,
    )
    store.update_behavior(ev, end=old.timestamp() + 10)
    stats = store.cleanup(snapshot_days=0, event_days=None, now=datetime(2026, 12, 17, tzinfo=timezone.utc))
    assert stats == {"deleted_events": 0, "deleted_snapshots": 0}
    assert store.snapshot_path(snap) is not None


def test_cleanup_deletes_person_no_2_second_intrusion_photo(tmp_path):
    """2 號人的闖空門主圖檔名結尾本來就是 _2（intrusion_2.jpg），清理事件時仍必須把副圖 intrusion_2_2.jpg 一併刪除。"""
    store = EventStore(tmp_path / "data")
    img = np.full((60, 80, 3), 100, dtype=np.uint8)
    now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    ts_old = (now - timedelta(days=100)).timestamp()
    s1 = store.save_snapshot(img, ts_old, "intrusion_2")
    s2 = store.save_snapshot(img, ts_old, "intrusion_2_2")
    store.add_zone_event(ts=ts_old, person_no=2, person_name=None, direction="in", intrusion=True, snapshot=s1)
    # 只設 event_days、不設 snapshot_days，確保不是靠日期夾掃尾而是精準刪掉 _2 副圖
    stats = store.cleanup(snapshot_days=None, event_days=90, now=now)
    assert stats["deleted_events"] == 1
    assert stats["deleted_snapshots"] == 2
    assert store.snapshot_path(s1) is None
    assert store.snapshot_path(s2) is None
