import json
import os
from pathlib import Path
from typing import get_args

import pandas as pd
import streamlit as st

import analytics
from assistant import MODEL, OUTAGE_WINDOW_MIN, analyze, save_feedback, send_to_helpdesk
from run_tests import EDGE_TESTS, TESTS, run_one, save_results
from schemas import Category, Priority

st.set_page_config(page_title="AI HelpDesk Assistant", page_icon="🛠️", layout="wide")

ICONS = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
RESULTS = Path("results/test_results.json")
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO") == "1"  # public link: no test runs, to save the API limit
EVAL_REPORT = Path("results/eval_report.md")
CATEGORIES = list(get_args(Category))
PRIORITIES = list(get_args(Priority))

if "history" not in st.session_state:
    st.session_state.history = []


def show_ticket(ticket, info):
    st.subheader(f"{ticket.ticket_id} · {ticket.summary}")
    left, right = st.columns(2)
    left.markdown(
        f"**Категория:** {ticket.category}  \n"
        f"**Тип:** {ticket.type}  \n"
        f"**Группа:** {ticket.assignment_group}"
    )
    right.markdown(
        f"**Приоритет:** {ICONS[ticket.priority]} {ticket.priority}  \n"
        f"**Статус:** {ticket.status}  \n"
        f"**Уверенность:** {ticket.confidence:.0%}"
    )
    st.info(f"**Почему такой приоритет:** {ticket.priority_reason}")
    st.markdown("**Первые шаги:**\n" + "\n".join(f"- {s}" for s in ticket.recommendations))
    if ticket.clarifying_questions:
        questions = "\n".join(f"- {q}" for q in ticket.clarifying_questions)
        st.markdown("**Уточняющие вопросы:**\n" + questions)
    st.markdown(f"**Обоснование:** {ticket.reasoning}")

    if info["hidden"]:
        st.warning("Перед отправкой в LLM скрыто: " + ", ".join(info["hidden"]))
    if "possible_prompt_injection" in ticket.flags:
        st.warning("В тексте есть попытка изменить инструкции. Она обработана как обычный текст.")
    if "possible_mass_outage" in ticket.flags:
        st.error(
            f"Похоже на массовый сбой: {info.get('similar_incidents', 0)} инцидентов "
            f"«{ticket.category}» за {OUTAGE_WINDOW_MIN} минут. Стоит поднять приоритет, "
            "связать заявки в одну проблему (Problem) и оповестить сотрудников."
        )
    if info["error"]:
        st.error(f"LLM недоступна, создана резервная заявка для ручной обработки. {info['error']}")
    st.caption(
        f"Модель: {MODEL} · время ответа: {info['latency_s']} с · попыток: {info['attempts']}"
    )

    data = ticket.model_dump_json(indent=2)
    col1, col2 = st.columns(2)
    if col1.button("Отправить в HelpDesk (mock)"):
        send_to_helpdesk(ticket)
        st.success(f"Заявка {ticket.ticket_id} сохранена в data/tickets.jsonl")
    col2.download_button(
        "Скачать JSON", data, file_name=f"{ticket.ticket_id}.json", mime="application/json"
    )
    with st.expander("JSON заявки", expanded=True):
        st.code(data, language="json")

    with st.expander("Оценка специалиста"):
        st.caption(
            "Если ассистент ошибся, выберите верные значения. Оценки пополняют эталонный набор."
        )
        key = ticket.ticket_id
        category = st.selectbox(
            "Верная категория", CATEGORIES, CATEGORIES.index(ticket.category), key=f"cat-{key}"
        )
        priority = st.selectbox(
            "Верный приоритет", PRIORITIES, PRIORITIES.index(ticket.priority), key=f"pri-{key}"
        )
        comment = st.text_input("Комментарий", key=f"com-{key}")
        if st.button("Сохранить оценку", key=f"fb-{key}"):
            save_feedback(ticket, info["text"], category, priority, comment)
            st.success("Оценка сохранена в data/feedback.jsonl")


st.title("🛠️ AI HelpDesk Assistant")
st.caption(
    "Анализ обращения в IT-поддержку с помощью LLM: категория, приоритет, "
    "первые шаги и JSON-карточка заявки."
)

tab_new, tab_tests, tab_analytics = st.tabs(["Новое обращение", "Тесты", "Аналитика"])

with tab_new:
    examples = {"— свой текст —": ""} | {
        f"{t['id']} · {t['text']}": t["text"] for t in TESTS + EDGE_TESTS
    }
    example = st.selectbox("Пример обращения", list(examples))
    text = st.text_area(
        "Текст обращения",
        value=examples[example],
        height=120,
        max_chars=2000,
    )
    if st.button("Анализировать", type="primary"):
        if not text.strip():
            st.warning("Введите текст обращения.")
        else:
            with st.spinner("Анализирую обращение..."):
                ticket, info = analyze(text)
            st.session_state.last = (ticket, info)
            st.session_state.history.append(ticket)
    if "last" in st.session_state:
        show_ticket(*st.session_state.last)

with tab_tests:
    st.write("5 обращений из задания и 7 сложных случаев. Результаты сохраняются в папку results.")
    if PUBLIC_DEMO:
        st.caption(
            "В публичной демо-версии запуск тестов выключен, чтобы не тратить лимит API. "
            "Ниже — сохранённые результаты. Локально: python run_tests.py"
        )
    elif st.button("Запустить тесты"):
        tests = TESTS + EDGE_TESTS
        bar = st.progress(0.0)
        rows = []
        for i, test in enumerate(tests, start=1):
            rows.append(run_one(test))
            bar.progress(i / len(tests), text=f"{i}/{len(tests)}: {test['id']}")
        save_results(rows)
    if RESULTS.exists():
        rows = json.loads(RESULTS.read_text(encoding="utf-8"))
        table = pd.DataFrame(rows).drop(columns=["ticket"])
        st.metric("Категория верна", f"{int(table['category_ok'].sum())} из {len(table)}")
        st.dataframe(table, hide_index=True)
    if EVAL_REPORT.exists():
        with st.expander("Оценка качества на размеченном наборе (evaluate.py)"):
            st.markdown(EVAL_REPORT.read_text(encoding="utf-8"))

with st.sidebar:
    st.header("История")
    if not st.session_state.history:
        st.caption("Пока пусто")
    for t in reversed(st.session_state.history):
        st.write(f"{ICONS[t.priority]} {t.ticket_id} · {t.category}")

with tab_analytics:
    analytics.render()
