from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_analyze_returns_ticket(fake_llm, llm_answer):
    fake_llm(llm_answer)
    response = client.post("/analyze", json={"text": "Не работает VPN"})
    assert response.status_code == 200
    ticket = response.json()
    assert ticket["category"] == "Network / VPN"
    assert ticket["assignment_group"] == "Сетевая поддержка"


def test_analyze_rejects_empty_text():
    response = client.post("/analyze", json={"text": "   "})
    assert response.status_code == 422
