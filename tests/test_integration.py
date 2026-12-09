import os

import pytest

import assistant
from run_tests import TESTS

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("LLM_API_KEY"), reason="нужен ключ API в .env"),
]


@pytest.mark.parametrize("test", TESTS, ids=[t["id"] for t in TESTS])
def test_official_request_with_real_llm(test):
    ticket, info = assistant.analyze(test["text"], source="test")
    assert "fallback" not in ticket.flags, info["error"]
    assert ticket.category == test["category"]
    assert ticket.priority in test["priority"]
