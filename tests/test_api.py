import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.generate import Answer


class FakeAssistant:
    def __init__(self):
        self.roles: list[str] = []

    def ask(self, question: str, role: str) -> Answer:
        self.roles.append(role)
        return Answer("Cancel within 72 hours [1].", False)


@pytest.fixture
def client(monkeypatch):
    fake = FakeAssistant()
    monkeypatch.setattr(main, "build_assistant", lambda _settings: fake)
    with TestClient(main.app) as c:
        yield c, fake


def test_health(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"


def test_missing_or_wrong_key_is_rejected(client):
    c, _ = client
    assert c.post("/ask", json={"question": "hello?"}).status_code == 422
    r = c.post("/ask", json={"question": "hello?"}, headers={"X-API-Key": "nope"})
    assert r.status_code == 401


@pytest.mark.parametrize("key_attr, role", [("client_api_key", "client"),
                                            ("staff_api_key", "staff")])
def test_role_comes_from_api_key(client, key_attr, role):
    c, fake = client
    r = c.post("/ask", json={"question": "How long to cancel?"},
               headers={"X-API-Key": getattr(settings, key_attr)})
    assert r.status_code == 200
    assert fake.roles == [role]


def test_client_cannot_choose_its_own_role(client):
    c, fake = client
    c.post("/ask", json={"question": "fees?", "role": "staff"},
           headers={"X-API-Key": settings.client_api_key})
    assert fake.roles == ["client"]


def test_root_serves_demo_page(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "MyInvois Assistant" in r.text


def test_demo_endpoint_is_off_by_default(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(settings, "demo_mode", False)
    assert c.post("/demo/ask", json={"question": "hello?"}).status_code == 404


def test_demo_endpoint_uses_chosen_role_and_rate_limits(client, monkeypatch):
    from app.ratelimit import RateLimiter

    c, fake = client
    monkeypatch.setattr(settings, "demo_mode", True)
    monkeypatch.setattr(main, "limiter", RateLimiter(per_minute=1, per_day=10, global_per_day=10))
    r = c.post("/demo/ask", json={"question": "fees?", "role": "staff"})
    assert r.status_code == 200 and fake.roles == ["staff"]
    assert c.post("/demo/ask", json={"question": "fees?"}).status_code == 429


def test_demo_rejects_unknown_role(client, monkeypatch):
    c, _ = client
    monkeypatch.setattr(settings, "demo_mode", True)
    assert c.post("/demo/ask", json={"question": "fees?", "role": "admin"}).status_code == 422
