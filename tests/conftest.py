import json

import pytest

import assistant


@pytest.fixture(autouse=True)
def temp_files(tmp_path, monkeypatch):
    # tests never write to the real log, tickets or feedback files
    monkeypatch.setattr(assistant, "LOG_FILE", tmp_path / "requests.jsonl")
    monkeypatch.setattr(assistant, "TICKETS_FILE", tmp_path / "tickets.jsonl")
    monkeypatch.setattr(assistant, "FEEDBACK_FILE", tmp_path / "feedback.jsonl")


@pytest.fixture
def llm_answer():
    """A model answer with small spelling differences the schema must fix."""
    return {
        "summary": "Не работает VPN",
        "category": "network/vpn",
        "type": "инцидент",
        "priority": "средний",
        "priority_reason": "Затронут один сотрудник.",
        "signals": {"affected": "one", "workaround": True, "critical_service": "maybe"},
        "recommendations": "Проверить настройки VPN-клиента",
        "reasoning": "В тексте упомянут VPN.",
        "needs_clarification": False,
        "clarifying_questions": [],
        "confidence": 85,
    }


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the real LLM: answers are given in order, an exception is raised."""
    sent = []

    def install(*answers):
        answers = list(answers)

        def call_llm(messages):
            sent.append(messages[-1]["content"])
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
            return text, (1000, 200)

        monkeypatch.setattr(assistant, "call_llm", call_llm)
        return sent

    return install
