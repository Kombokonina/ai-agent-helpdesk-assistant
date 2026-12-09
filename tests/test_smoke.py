from streamlit.testing.v1 import AppTest


def test_app_starts_with_all_tabs():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Новое обращение", "Тесты", "Аналитика"]


def test_app_turns_a_request_into_a_ticket(fake_llm, llm_answer):
    fake_llm(llm_answer)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.selectbox[0].select("T2 · Не работает подключение к VPN.").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value.startswith("HD-")
