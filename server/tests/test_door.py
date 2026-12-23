"""門禁用戶端：換 token、續用、失效重登與登入失敗的間隔。"""

import pytest

from vision import door
from vision.door import DoorClient
from vision.zones import DoorApiSwipeSource, IntrusionDetector, ZoneEvent


class Resp:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code, self._payload = status, payload or {}

    def json(self):
        return self._payload


class FakeDoor:
    def __init__(self, monkeypatch):
        self.now, self.logins, self.valid = 1000.0, 0, set()
        self.login_status, self.query_status, self.unlock_status, self.unlocks = 200, 200, 200, []
        monkeypatch.setattr(door.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(door.requests, "post", self.post)
        monkeypatch.setattr(door.requests, "get", self.get)

    def post(self, url, data, headers=None, **_):
        if url == "http://door:8000/api/door/unlock":
            if headers["Authorization"] not in self.valid:
                return Resp(401)
            self.unlocks.append(data["reason"])
            return Resp(self.unlock_status)
        self.logins += 1
        assert url == "http://door:8000/auth/token" and data == {"username": "monitor", "password": "s"}
        if self.login_status != 200:
            return Resp(self.login_status)
        self.valid = {f"Bearer t{self.logins}"}
        return Resp(200, {"access_token": f"t{self.logins}", "expires_in": 3600})

    def get(self, url, headers, **_):
        if headers["Authorization"] not in self.valid:
            return Resp(401)
        return Resp(self.query_status, {"door_unlocked": False, "unlocks": [
            {"id": None, "source": "remote_unlock", "at": "1970-01-01T08:01:40+08:00"},
            {"id": 7, "source": "rfid", "at": "1970-01-01T00:01:35Z"},
        ]})


@pytest.fixture
def fake(monkeypatch):
    return FakeDoor(monkeypatch)


def make() -> DoorClient:
    return DoorClient("http://door:8000/", "monitor", "s")


def test_token_is_reused_then_renewed_before_expiry(fake):
    c = make()
    assert c.recent_unlock_status() == (False, [95.0, 100.0])
    fake.now += 3000
    c.recent_unlock_status()
    assert fake.logins == 1
    fake.now += 560  # 離過期不到一分鐘
    c.recent_unlock_status()
    assert fake.logins == 2


def test_revoked_token_logs_in_again(fake):
    c = make()
    c.recent_unlock_status()
    fake.valid = set()
    assert c.recent_unlock_status()[1] == [95.0, 100.0]
    assert fake.logins == 2


def test_failed_login_waits_before_retry(fake):
    c = make()
    fake.login_status = 401
    for _ in range(5):
        with pytest.raises(RuntimeError, match="HTTP 401"):
            c.recent_unlock_status()
    assert fake.logins == 1
    fake.login_status, fake.now = 200, fake.now + 61
    assert c.recent_unlock_status()[1]


def test_forbidden_account_is_an_error_not_an_empty_result(fake):
    c = make()
    fake.query_status = 403
    with pytest.raises(RuntimeError, match="HTTP 403"):
        c.recent_unlock_status()


def test_missing_account_behaves_like_not_connected(fake):
    source = DoorApiSwipeSource(DoorClient("http://door:8000", None, None), cache_seconds=0)
    d = IntrusionDetector(source, window_before=60, window_after=10)
    d.add_entry(ZoneEvent("in", 1, 100.0))
    assert [e.number for e in d.check(111.0)] == [1]
    assert not source.connected and not source.is_unavailable() and fake.logins == 0


def test_unlock_reports_reason_and_refusal(fake):
    c = make()
    c.unlock("手勢開門：王大明")
    assert fake.unlocks == ["手勢開門：王大明"]
    fake.unlock_status = 403
    with pytest.raises(RuntimeError, match="沒有開放"):
        c.unlock()
    assert fake.logins == 1
