"""系統自檢與異常／恢復通知（HA）。"""

from __future__ import annotations

from types import SimpleNamespace

from vision.health import HealthMonitor
from vision.zones import DoorApiSwipeSource, IntrusionDetector, ZoneEvent


class FakeNotifier:
    def __init__(self):
        self.enabled = True
        self.consecutive_failures = 0
        self.last_error = None
        self.messages: list[tuple[str, bool]] = []

    def send_text(self, text: str, *, admin: bool = False) -> None:
        self.messages.append((text, admin))


def make_fake_pipeline(tmp_path):
    cfg = SimpleNamespace(
        get=lambda key, default=None: {
            "source.type": "mjpeg",
        }.get(key, default),
        data_dir=lambda: tmp_path,
    )
    return SimpleNamespace(
        cfg=cfg,
        running=True,
        source=SimpleNamespace(finished=False),
        _stopped_intentionally=False,
        _started_mono=0.0,
        _last_frame_mono=100.0,
        _consecutive_errors=0,
        last_error=None,
        vlm=SimpleNamespace(enabled=True, consecutive_failures=0, consecutive_empty=0, last_error=None),
        intrusion=SimpleNamespace(source=None),
        notifier=FakeNotifier(),
    )


def test_health_monitor_debounce_alert_and_recovery(tmp_path):
    p = make_fake_pipeline(tmp_path)
    hm = HealthMonitor(
        p,
        {
            "enabled": True,
            "startup_grace_seconds": 30,
            "stream_stall_seconds": 60,
            "remind_minutes": 60,
            "min_disk_free_gb": 0,
        },
    )
    hm._started_mono = 0.0

    # 1) 啟動寬限內不誤報
    p._last_frame_mono = 0.0
    hm.check_once(now_mono=20.0)
    assert p.notifier.messages == []

    # 2) 短暫斷線 30 秒後恢復 → 不發異常也不發恢復
    p._last_frame_mono = 100.0
    hm.check_once(now_mono=130.0)
    assert p.notifier.messages == []

    # 3) 持續停格 65 秒 → 發 1 次異常通知給 admin
    hm.check_once(now_mono=165.0)
    assert len(p.notifier.messages) == 1
    assert "[系統異常] source" in p.notifier.messages[0][0]
    assert p.notifier.messages[0][1] is True

    # 4) 10 分鐘後仍停格 → 尚未滿 remind_minutes (60m)，不洗版
    hm.check_once(now_mono=765.0)
    assert len(p.notifier.messages) == 1

    # 5) 串流恢復 → 發 1 次恢復通知
    p._last_frame_mono = 800.0
    hm.check_once(now_mono=805.0)
    assert len(p.notifier.messages) == 2
    assert "[系統恢復] source" in p.notifier.messages[1][0]


def test_health_monitor_vlm_failure_and_door_api_fail_safe(tmp_path):
    p = make_fake_pipeline(tmp_path)
    hm = HealthMonitor(p, {"enabled": True, "startup_grace_seconds": 0, "min_disk_free_gb": 0})
    hm._started_mono = 0.0

    # VLM 連敗 2 次尚不告警，第 3 次告警
    p.vlm.consecutive_failures = 2
    hm.check_once(now_mono=105.0)
    assert p.notifier.messages == []

    p.vlm.consecutive_failures = 3
    p.vlm.last_error = "ConnectionError: HTTPConnectionPool(host='10.99.88.77', port=8000): fail"
    p.vlm.last_error_code = "ConnectionError"
    hm.check_once(now_mono=110.0)
    assert len(p.notifier.messages) == 1 and "[系統異常] vlm" in p.notifier.messages[0][0]
    # 確認外送通知不洩漏內網 IP 或完整 URL
    assert "10.99.88.77" not in p.notifier.messages[0][0]
    assert "ConnectionError" in p.notifier.messages[0][0]

    # 門禁 API 單次失敗即暫緩（不拿舊快取誤判）＋ 恢復後若仍在查詢視窗內則正常判定，超出視窗則略過不誤報
    class FlakyDoorClient:
        configured = True
        fail = True

        def recent_unlock_status(self, seconds: int = 120):
            if self.fail:
                raise RuntimeError("HTTP 500")
            return False, []

    client = FlakyDoorClient()
    src = DoorApiSwipeSource(client, cache_seconds=0, window_seconds=120)
    det = IntrusionDetector(src, window_before=60, window_after=10)
    det.add_entry(ZoneEvent("in", 1, 100.0))
    assert det.check(115.0) == []  # 第 1 次失敗即暫緩並保留待重試
    assert len(det.pending_entries) == 1
    client.fail = False
    res = det.check(120.0)  # 恢復時 (120 - (100 - 60)) = 80s <= 120s 視窗 → 正常判定為未刷卡
    assert [e.number for e in res] == [1]

    # 若門禁斷線太久，恢復時進場前窗已超出 API 120s 查詢上限 → 略過不誤報闖空門
    client.fail = True
    det.add_entry(ZoneEvent("in", 2, 200.0))
    assert det.check(215.0) == []
    client.fail = False
    # t=310 時，200 - 60 = 140，距離 310 已 170s > 120s，無法安全回溯 → 不誤判
    assert det.check(310.0) == []

    # 未設定 admin_chat_id 時，TelegramNotifier.send_text(admin=True) 不應退回一般學生群組
    from vision.alerts import TelegramNotifier

    sent = []
    n = TelegramNotifier(True, "tok", "student-group", admin_chat_id=None)
    n._post_text = lambda cid, txt: sent.append((cid, txt))  # type: ignore[method-assign]
    n.send_text("secret health alert", admin=True)
    n.shutdown()
    assert sent == []

    # 停用磁碟檢查（min_disk_free_gb=0）時，原本 failing 的 disk 應清回 ok
    hm._states["disk"] = hm._states.get("disk") or hm._states.setdefault("disk", type(hm._states["vlm"])())
    hm._states["disk"].failing = True
    hm.check_once(now_mono=120.0)
    assert hm.snapshot()["disk"]["status"] == "ok"
