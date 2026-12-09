import json
from pathlib import Path

import pandas as pd
import streamlit as st

from assistant import MODEL, analyze, send_to_helpdesk
from run_tests import EDGE_TESTS, TESTS, run_one, save_results

st.set_page_config(page_title="AI HelpDesk Assistant", page_icon="🛠️", layout="wide")

ICONS = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
RESULTS = Path("results/test_results.json")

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
    if info["error"]:
        st.error(f"LLM недоступна, создана резервная заявка для ручной обработки. {info['error']}")
    st.caption(f"Модель: {MODEL} · время ответа: {info['latency_s']} с · попыток: {info['attempts']}")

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


st.title("🛠️ AI HelpDesk Assistant")
st.caption(
    "Анализ обращения в IT-поддержку с помощью LLM: категория, приоритет, "
    "первые шаги и JSON-карточка заявки."
)

tab_new, tab_tests = st.tabs(["Новое обращение", "Тесты"])

with tab_new:
    examples = ["— свой текст —"] + [t["text"] for t in TESTS + EDGE_TESTS]
    example = st.selectbox("Пример обращения", examples)
    text = st.text_area(
        "Текст обращения",
        value="" if example == examples[0] else example,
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
    if st.button("Запустить тесты"):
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

with st.sidebar:
    st.header("История")
    if not st.session_state.history:
        st.caption("Пока пусто")
    for t in reversed(st.session_state.history):
        st.write(f"{ICONS[t.priority]} {t.ticket_id} · {t.category}")
