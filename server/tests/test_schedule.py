"""排程與休息時段測試：邊界時間、休息時段收尾、進出計數 24 小時不中斷。"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from conftest import person, upright

from config import Config
from vision.events import EventStore
from vision.pipeline import Pipeline
from vision.schedule import is_monitoring_time, validate_schedule
from vision.types import Frame
from vision.vlm import VlmResult

TPE = ZoneInfo("Asia/Taipei")


def ts_at(year, month, day, hour, minute):
    return datetime(year, month, day, hour, minute, tzinfo=TPE).timestamp()


def test_schedule_boundaries():
    cfg = {
        "enabled": True,
        "days": [1, 2, 3, 4, 5],
        "start": "09:00",
        "end": "22:00",
        "breaks": [{"start": "12:00", "end": "13:30"}],
    }
    # 2026-12-14 是週一
    assert is_monitoring_time(ts_at(2026, 12, 14, 8, 59), cfg) == (False, "off_hours")
    assert is_monitoring_time(ts_at(2026, 12, 14, 9, 0), cfg) == (True, None)
    assert is_monitoring_time(ts_at(2026, 12, 14, 12, 0), cfg) == (False, "break")
    assert is_monitoring_time(ts_at(2026, 12, 14, 13, 29), cfg) == (False, "break")
    assert is_monitoring_time(ts_at(2026, 12, 14, 13, 30), cfg) == (True, None)
    assert is_monitoring_time(ts_at(2026, 12, 14, 22, 0), cfg) == (False, "off_hours")
    # 2026-12-19 是週六
    assert is_monitoring_time(ts_at(2026, 12, 19, 10, 0), cfg) == (False, "off_hours")
    # 停用時 24 小時啟用
    assert is_monitoring_time(ts_at(2026, 12, 19, 3, 0), {**cfg, "enabled": False}) == (True, None)


def test_schedule_validation():
    assert validate_schedule({"enabled": True, "days": [1, 5], "start": "09:00", "end": "22:00", "breaks": []}) is None
    assert validate_schedule({"start": "22:00", "end": "09:00"}) is not None
    assert validate_schedule({"days": [0, 8]}) is not None
    assert validate_schedule({"enabled": True, "days": []}) is not None
    assert validate_schedule({"enabled": "false"}) is not None
    assert validate_schedule({"breaks": [{"start": "13:30", "end": "12:00"}]}) is not None


def test_pipeline_break_pauses_slacking_but_keeps_zones(tmp_path):
    """進入休息時段時自動收尾摸魚事件且不再打 VLM，但進場計數仍照常工作。"""
    cfg = Config(tmp_path / "cfg.yaml")
    cfg.update({
        "vlm": {"enabled": True, "interval_seconds": 8},
        "faces": {"enabled": False},
        "analysis": {"min_brightness": 0, "idle_fps": 0},
        "behaviors": {"B0_slacking": 10},
        "zones": {"entrance": [[0.0, 0.0], [0.25, 0.0], [0.25, 1.0], [0.0, 1.0]]},
        "schedule": {
            "enabled": True,
            "days": [1, 2, 3, 4, 5],
            "start": "09:00",
            "end": "22:00",
            "breaks": [{"start": "12:00", "end": "13:30"}],
        },
    })
    store = EventStore(tmp_path / "data")
    boxes = [(50.0, 100.0, 110.0, 300.0)]  # 開門時在門邊出現

    class FakeDet:
        def detect_people(self, frame):
            return [person(upright(), track_id=1, number=None, box=boxes[0])]

        def detect_objects(self, frame):
            return []

        def reset_tracking(self):
            pass

    pipe = Pipeline(cfg, store, detector=FakeDet())
    pipe.door_sensor.update = lambda *a: True  # type: ignore[method-assign]
    vlm_calls = 0

    def fake_submit(*args, **kwargs):
        nonlocal vlm_calls
        vlm_calls += 1
        return True

    pipe.vlm.maybe_submit = fake_submit  # type: ignore[method-assign]
    img = np.full((360, 480, 3), 120, dtype=np.uint8)

    # 11:59 監控時段內：正常呼叫 VLM
    t_work = ts_at(2026, 12, 14, 11, 59)
    pipe.vlm._results[1] = VlmResult("phone", "滑手機", timestamp=t_work)
    pipe.process(Frame(image=img, timestamp=t_work))
    assert vlm_calls == 1 and pipe.state()["monitoring_active"] is True

    # 12:00 進入休息時段：不再打 VLM，但從門邊走進室內仍要計數進場 (+1)
    t_break = ts_at(2026, 12, 14, 12, 0)
    boxes[0] = (300.0, 100.0, 360.0, 300.0)
    pipe.process(Frame(image=img, timestamp=t_break))
    assert vlm_calls == 1
    assert pipe.state()["monitoring_active"] is False
    assert pipe.state()["schedule_reason"] == "break"
    assert pipe.counter.count_in == 1
