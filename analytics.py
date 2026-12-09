import json
from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from assistant import FEEDBACK_FILE, LOG_FILE, OUTAGE_THRESHOLD, OUTAGE_WINDOW_MIN
from schemas import ASSIGNMENT_GROUPS

EVAL_RESULTS = Path("results/eval_results.csv")
CATEGORIES = list(ASSIGNMENT_GROUPS)
PRIORITIES = ["Critical", "High", "Medium", "Low"]
TYPES = ["Incident", "Service Request", "Consultation"]
DAYS_PER_MONTH = 30
HOURS_PER_FTE = 168  # working hours of one full-time specialist in a month
BAR_COLOR = "#338ced"  # one blue that stays readable on light and dark backgrounds

# Demo topics: category, short summary, type, priority, share of all requests
DEMO_TOPICS = [
    ("Active Directory", "Сброс пароля", "Service Request", "Medium", 11),
    ("Active Directory", "Блокировка учётной записи", "Incident", "High", 7),
    ("Active Directory", "Доступ к общей папке", "Service Request", "Low", 4),
    ("Active Directory", "Учётная запись нового сотрудника", "Service Request", "Low", 2),
    ("Email / Outlook", "Outlook не отправляет письма", "Incident", "Medium", 5),
    ("Email / Outlook", "Не приходят письма", "Incident", "High", 3),
    ("Email / Outlook", "Почта на телефоне", "Consultation", "Low", 4),
    ("Email / Outlook", "Переполнен почтовый ящик", "Incident", "Medium", 3),
    ("Network / VPN", "Не подключается VPN", "Incident", "High", 8),
    ("Network / VPN", "Медленный Wi-Fi", "Incident", "Medium", 4),
    ("Network / VPN", "Инструкция по VPN", "Consultation", "Low", 4),
    ("Network / VPN", "Нет интернета в офисе", "Incident", "Critical", 1),
    ("Microsoft 365 / Teams", "Нет звука в Teams", "Incident", "Medium", 5),
    ("Microsoft 365 / Teams", "Нет доступа к файлу в OneDrive", "Incident", "Medium", 3),
    ("Microsoft 365 / Teams", "Лицензия Office", "Service Request", "Low", 3),
    ("IT Services", "Ошибка в 1С", "Incident", "Medium", 5),
    ("IT Services", "CRM работает медленно", "Incident", "Medium", 3),
    ("IT Services", "Вопрос по отчёту в 1С", "Consultation", "Low", 3),
    ("IT Services", "Сбой биллинга", "Incident", "Critical", 1),
    ("Workstation", "Принтер не печатает", "Incident", "Medium", 6),
    ("Workstation", "Компьютер тормозит", "Incident", "Medium", 4),
    ("Workstation", "Установка программы", "Service Request", "Low", 3),
    ("Workstation", "Не включается компьютер", "Incident", "High", 2),
    ("Other", "Не IT-вопрос", "Consultation", "Low", 3),
    ("Other", "Неясное обращение", "Incident", "Medium", 2),
]


# ---------- data ----------


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # skip a broken line, keep the rest
    return pd.DataFrame(rows)


def prepare(log):
    """Add the columns the dashboard needs. Old log lines may miss some fields."""
    log = log.copy()
    for column in [
        "source",
        "summary",
        "type",
        "needs_clarification",
        "input_tokens",
        "output_tokens",
        "flags",
        "latency_s",
        "confidence",
        "text",
    ]:
        if column not in log:
            log[column] = None
    log["source"] = log["source"].fillna("unknown")
    log["time"] = pd.to_datetime(log["time"], errors="coerce")
    log["group"] = log["category"].map(ASSIGNMENT_GROUPS)
    log["urgent"] = log["priority"].isin(["High", "Critical"])
    log["fallback"] = log["flags"].apply(
        lambda flags: isinstance(flags, list) and "fallback" in flags
    )
    log["self_service"] = (log["type"] == "Consultation") | (
        (log["type"] == "Service Request") & (log["priority"] == "Low")
    )
    return log


def demo_log(n=600, seed=7):
    """Generated requests for 30 days, only to show how the dashboard works."""
    rng = np.random.default_rng(seed)
    weights = np.array([t[4] for t in DEMO_TOPICS], dtype=float)
    picks = rng.choice(len(DEMO_TOPICS), size=n, p=weights / weights.sum())
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=30)
    days = [
        d for d in range(30) if (start + timedelta(days=d)).weekday() < 5 or rng.random() < 0.25
    ]
    rows = []
    for i in picks:
        category, summary, kind, priority, _ = DEMO_TOPICS[i]
        unclear = summary == "Неясное обращение" or rng.random() < 0.03
        confidence = 0.3 if unclear else float(np.clip(rng.normal(0.9, 0.05), 0.5, 0.99))
        moment = start + timedelta(days=int(rng.choice(days)), hours=int(rng.integers(9, 19)))
        rows.append(
            {
                "time": moment.isoformat(),
                "source": "demo",
                "summary": summary,
                "text": summary,
                "category": category,
                "type": kind,
                "priority": priority,
                "needs_clarification": unclear,
                "confidence": round(confidence, 2),
                "flags": ["fallback"] if rng.random() < 0.005 else [],
                "attempts": 2 if rng.random() < 0.02 else 1,
                "latency_s": round(float(rng.lognormal(0.2, 0.35)), 2),
                "input_tokens": int(rng.normal(1650, 100)),
                "output_tokens": int(rng.normal(230, 50)),
            }
        )
    outage = start + timedelta(days=24, hours=10)
    while outage.weekday() >= 5:
        outage -= timedelta(days=1)
    for minute in range(0, 13, 1):
        rows.append(
            {
                **rows[0],
                "time": (outage + timedelta(minutes=minute)).isoformat(),
                "summary": "Не подключается VPN",
                "text": "Не подключается VPN",
                "category": "Network / VPN",
                "type": "Incident",
                "priority": "High",
                "needs_clarification": False,
                "flags": [],
            }
        )
    return prepare(pd.DataFrame(rows))


def outage_bursts(log, window_min=OUTAGE_WINDOW_MIN, threshold=OUTAGE_THRESHOLD):
    """Bursts of incidents in one category: at least `threshold` within `window_min` minutes."""
    incidents = log[
        (log["type"] == "Incident")
        & (log["category"] != "Other")
        & log["time"].notna()
        & ~log["source"].isin(["test", "eval"])
    ]
    bursts = []
    for category, part in incidents.groupby("category"):
        times = part["time"].sort_values().tolist()
        first = 0
        for last in range(len(times)):
            while times[last] - times[first] > pd.Timedelta(minutes=window_min):
                first += 1
            count = last - first + 1
            if count < threshold:
                continue
            if bursts and bursts[-1]["category"] == category and times[first] <= bursts[-1]["end"]:
                bursts[-1]["end"] = times[last]  # same burst continues
                bursts[-1]["count"] = max(bursts[-1]["count"], count)
            else:
                bursts.append(
                    {
                        "category": category,
                        "start": times[first],
                        "end": times[last],
                        "count": count,
                    }
                )
    return pd.DataFrame(bursts, columns=["category", "start", "end", "count"])


# ---------- metrics ----------


def share_known(log, column, mask=None):
    """Share of True in a column, counted only where the value is known."""
    known = log[column].notna()
    if not known.any():
        return None
    values = log.loc[known, column] if mask is None else mask[known]
    return float(values.astype(bool).mean())


def kpis(log):
    return {
        "count": len(log),
        "urgent": float(log["urgent"].mean()) if len(log) else None,
        "self_service": share_known(log, "type", log["self_service"]),
        "clarification": share_known(log, "needs_clarification"),
        "no_fallback": float(1 - log["fallback"].mean()) if len(log) else None,
        "p95": float(log["latency_s"].dropna().quantile(0.95))
        if log["latency_s"].notna().any()
        else None,
    }


def business_estimate(log, per_day, minutes, price_in, price_out):
    month = per_day * DAYS_PER_MONTH
    hours = month * minutes / 60
    with_tokens = log[pd.to_numeric(log["input_tokens"], errors="coerce").fillna(0) > 0]
    cost_per_ticket = None
    if len(with_tokens):
        cost_per_ticket = (
            with_tokens["input_tokens"].mean() * price_in
            + with_tokens["output_tokens"].mean() * price_out
        ) / 1_000_000
    self_service = share_known(log, "type", log["self_service"])
    return {
        "hours": hours,
        "fte": hours / HOURS_PER_FTE,
        "cost_month": cost_per_ticket * month if cost_per_ticket is not None else None,
        "cost_1000": cost_per_ticket * 1000 if cost_per_ticket is not None else None,
        "self_service_month": month * self_service if self_service is not None else None,
    }


def counts(log, column, order=None):
    table = log[column].value_counts().rename_axis(column).reset_index(name="count")
    table["share"] = table["count"] / table["count"].sum()
    if order:
        table = table.set_index(column).reindex(order, fill_value=0).reset_index()
    return table


def quality_by_category(log, eval_results, feedback):
    rows = []
    for category in CATEGORIES:
        part = log[log["category"] == category]
        row = {
            "Категория": category,
            "Заявок": len(part),
            "Уверенность": part["confidence"].mean() if len(part) else None,
            "Уточнения": share_known(part, "needs_clarification") if len(part) else None,
            "Эталон: категория": None,
            "Эталон: приоритет": None,
            "Специалисты": None,
        }
        if len(eval_results):
            gold = eval_results[eval_results["expected_category"] == category]
            if len(gold):
                row["Эталон: категория"] = (gold["category"] == gold["expected_category"]).mean()
                row["Эталон: приоритет"] = (gold["priority"] == gold["expected_priority"]).mean()
        if len(feedback):
            checked = feedback[feedback["predicted_category"] == category]
            if len(checked):
                row["Специалисты"] = checked["correct"].astype(bool).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def top_summaries(log, limit=10):
    named = log[log["summary"].notna()].copy()
    if named.empty:
        return named
    named["key"] = named["summary"].str.strip().str.lower()
    grouped = named.groupby("key").agg(
        summary=("summary", "first"), category=("category", "first"), count=("key", "size")
    )
    grouped = grouped.sort_values("count", ascending=False).head(limit)
    grouped["share"] = grouped["count"] / len(log)
    return grouped.reset_index(drop=True)


def insights(log, quality):
    """Plain-language conclusions for the business, built from the numbers."""
    lines = []
    if log.empty:
        return lines
    top = counts(log, "category").iloc[0]
    lines.append(
        f"Чаще всего обращаются по теме «{top['category']}» ({top['share']:.0%}). "
        "Сюда в первую очередь нужны статьи базы знаний и самообслуживание."
    )
    self_service = share_known(log, "type", log["self_service"])
    if self_service is not None:
        lines.append(
            f"{self_service:.0%} обращений — консультации и простые запросы. "
            "Их можно закрывать без специалиста: база знаний, ответ ассистента, портал самообслуживания."
        )
    urgent = log[log["urgent"]]
    if len(urgent):
        group = urgent["group"].value_counts().index[0]
        lines.append(
            f"Срочных заявок (High и Critical) {len(urgent) / len(log):.0%}. "
            f"Больше всего их у группы «{group}»: для неё важнее всего дежурства и быстрая эскалация."
        )
    clar = log[log["needs_clarification"].notna()]
    if len(clar) and clar["needs_clarification"].astype(bool).any():
        by_category = clar.groupby("category")["needs_clarification"].apply(
            lambda s: s.astype(bool).mean()
        )
        category = by_category.idxmax()
        lines.append(
            f"Уточнения чаще всего нужны в категории «{category}» ({by_category.max():.0%}). "
            "Стоит добавить в форму обращения подсказку, что указать."
        )
    gold = quality.dropna(subset=["Эталон: категория"])
    if len(gold):
        both = gold[["Эталон: категория", "Эталон: приоритет"]].min(axis=1)
        weakest = gold.loc[both == both.min(), "Категория"].tolist()
        if both.min() < 1:
            lines.append(
                f"Слабее всего ассистент работает в категориях: {', '.join(weakest)} "
                f"({both.min():.0%} верно на эталонном наборе). "
                "Сюда нужны примеры в промпт и новые размеченные обращения для проверки."
            )
    bursts = outage_bursts(log)
    if len(bursts):
        top = bursts.sort_values("count", ascending=False).iloc[0]
        lines.append(
            f"Найдено возможных массовых сбоев: {len(bursts)}. Крупнейший — «{top['category']}», "
            f"до {top['count']} инцидентов за {OUTAGE_WINDOW_MIN} минут ({top['start']:%d.%m %H:%M}). "
            "Такие всплески стоит связывать в одну проблему и сразу оповещать сотрудников."
        )
    if len(log) < 100:
        lines.append(f"Данных пока мало ({len(log)} обращений), выводы предварительные.")
    return lines


# ---------- charts ----------


def bar_chart(table, label, label_title, keep_order=False):
    """Horizontal bars in one color. The count is part of the row label,
    because axis labels follow the app theme and chart text does not."""
    table = table.copy()
    table["row"] = table[label].astype(str) + "  ·  " + table["count"].astype(str)
    sort = list(table["row"]) if keep_order else "-x"
    chart = (
        alt.Chart(table)
        .mark_bar(color=BAR_COLOR, size=18, cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "row:N",
                sort=sort,
                title=None,
                axis=alt.Axis(labelLimit=300, ticks=False, domain=False),
            ),
            x=alt.X("count:Q", title=None, axis=None),
            tooltip=[
                alt.Tooltip(f"{label}:N", title=label_title),
                alt.Tooltip("count:Q", title="Обращений"),
                alt.Tooltip("share:Q", title="Доля", format=".0%"),
            ],
        )
    )
    return chart.properties(height=alt.Step(30))


def daily_chart(log):
    daily = (
        log.dropna(subset=["time"]).groupby(log["time"].dt.date).size().reset_index(name="count")
    )
    daily.columns = ["day", "count"]
    return (
        alt.Chart(daily)
        .mark_bar(color=BAR_COLOR, size=14, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "day:T",
                title=None,
                axis=alt.Axis(
                    format="%d.%m", grid=False, ticks=False, labelOverlap=True, labelAngle=0
                ),
            ),
            y=alt.Y("count:Q", title=None, axis=alt.Axis(tickCount=4, domain=False, ticks=False)),
            tooltip=[
                alt.Tooltip("day:T", title="День", format="%d.%m.%Y"),
                alt.Tooltip("count:Q", title="Обращений"),
            ],
        )
        .properties(height=220, padding={"left": 5, "right": 25, "top": 5, "bottom": 5})
    )


def percent(value):
    return "нет данных" if value is None or pd.isna(value) else f"{value:.0%}"


# ---------- page ----------


def render():
    real = read_jsonl(LOG_FILE)
    source = st.radio(
        "Данные",
        ["Журнал обращений", "Демо-данные"],
        horizontal=True,
        index=0 if len(real) else 1,
        help="Журнал — реальные обращения из logs/requests.jsonl. Демо-данные сгенерированы, чтобы показать дашборд.",
    )
    if source == "Демо-данные":
        log = demo_log()
        st.warning(
            f"Демо-данные: {len(log)} обращений за 30 дней, сгенерированы для показа. "
            "Это не реальная статистика."
        )
    else:
        if real.empty:
            st.info("Журнал пуст. Обработайте несколько обращений или выберите демо-данные.")
            return
        log = prepare(real)
        sources = log["source"].value_counts().to_dict()
        include_tests = st.checkbox(
            "Учитывать тестовые запуски (run_tests.py, evaluate.py)",
            value=True,
            help="Для бизнес-выводов тестовые запросы лучше исключить.",
        )
        if not include_tests:
            log = log[~log["source"].isin(["test", "eval"])]
        st.caption("Источники в журнале: " + ", ".join(f"{k} — {v}" for k, v in sources.items()))
        if log.empty:
            st.info("После фильтра не осталось обращений.")
            return

    eval_results = pd.read_csv(EVAL_RESULTS) if EVAL_RESULTS.exists() else pd.DataFrame()
    feedback = read_jsonl(FEEDBACK_FILE)
    quality = quality_by_category(log, eval_results, feedback)
    k = kpis(log)

    cols = st.columns(3)
    cols[0].metric("Обращений", f"{k['count']:,}".replace(",", " "), border=True)
    cols[1].metric("Срочные", percent(k["urgent"]), border=True, help="Доля заявок High и Critical")
    cols[2].metric(
        "Можно решить без специалиста",
        percent(k["self_service"]),
        border=True,
        help="Консультации и простые запросы с приоритетом Low",
    )
    cols = st.columns(3)
    cols[0].metric("Нужны уточнения", percent(k["clarification"]), border=True)
    cols[1].metric(
        "Разобрано без сбоев",
        percent(k["no_fallback"]),
        border=True,
        help="Доля обращений без резервной заявки",
    )
    cols[2].metric(
        "Время ответа p95",
        "нет данных" if k["p95"] is None else f"{k['p95']:.1f} с",
        border=True,
        help="95% ответов быстрее этого времени",
    )

    st.subheader("Выводы")
    for line in insights(log, quality):
        st.markdown(f"- {line}")

    st.subheader("Что спрашивают")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Обращения по категориям**")
        st.altair_chart(
            bar_chart(counts(log, "category"), "category", "Категория"), width="stretch"
        )
    with right:
        st.markdown("**По приоритету**")
        st.altair_chart(
            bar_chart(
                counts(log, "priority", PRIORITIES), "priority", "Приоритет", keep_order=True
            ),
            width="stretch",
        )
        typed = log[log["type"].notna()]
        if len(typed):
            st.markdown("**По типу**")
            st.altair_chart(
                bar_chart(counts(typed, "type", TYPES), "type", "Тип", keep_order=True),
                width="stretch",
            )

    top = top_summaries(log)
    st.markdown("**Частые обращения** (по краткому описанию из карточки)")
    if len(top) and top["count"].max() > 1:
        top["share"] = top["share"] * 100
        st.dataframe(
            top[["summary", "category", "count", "share"]],
            hide_index=True,
            column_config={
                "summary": "Обращение",
                "category": "Категория",
                "count": "Сколько раз",
                "share": st.column_config.NumberColumn("Доля", format="%.0f%%"),
            },
        )
    else:
        st.caption(
            "Повторяющихся описаний пока нет. Для точных тем нужна подкатегория "
            "в карточке заявки (следующий шаг)."
        )

    if log["time"].dt.date.nunique() >= 3:
        st.markdown("**Обращения по дням**")
        st.altair_chart(daily_chart(log), width="stretch")

    st.subheader("Нагрузка на группы поддержки")
    groups = counts(log, "group")
    urgent = log[log["urgent"]].groupby("group").size()
    groups["urgent"] = groups["group"].map(urgent).fillna(0).astype(int)
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(bar_chart(groups, "group", "Группа"), width="stretch")
    with right:
        st.dataframe(
            groups[["group", "count", "urgent"]],
            hide_index=True,
            column_config={"group": "Группа", "count": "Заявок", "urgent": "Срочных"},
        )

    st.subheader("Возможные массовые сбои")
    st.caption(
        f"Всплеск — не меньше {OUTAGE_THRESHOLD} инцидентов одной категории за {OUTAGE_WINDOW_MIN} минут. "
        "Карточка новой заявки в такой момент сразу предупреждает специалиста."
    )
    bursts = outage_bursts(log)
    if len(bursts):
        st.dataframe(
            bursts,
            hide_index=True,
            column_config={
                "category": "Категория",
                "start": st.column_config.DatetimeColumn("Начало", format="DD.MM HH:mm"),
                "end": st.column_config.DatetimeColumn("Последний инцидент", format="DD.MM HH:mm"),
                "count": "Инцидентов за окно",
            },
        )
    else:
        st.caption("Всплесков не найдено.")

    st.subheader("Где ассистент ошибается")
    st.caption(
        "Уверенность — средняя самооценка модели, уточнения — доля заявок, где ассистент попросил "
        "уточнить (по выбранным данным). «Эталон» — доля верных ответов в реальном прогоне evaluate.py "
        "на 28 размеченных обращениях. «Специалисты» — доля заявок, где специалист согласился с ассистентом."
    )
    table = quality.dropna(axis=1, how="all").copy()
    ratio_columns = [c for c in table.columns if c not in ("Категория", "Заявок")]
    table[ratio_columns] = table[ratio_columns] * 100
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            name: st.column_config.ProgressColumn(
                name,
                format="%.0f%%",
                min_value=0,
                max_value=100,
                color=BAR_COLOR,
                width="small",
            )
            for name in ratio_columns
        },
    )
    if len(eval_results):
        wrong = eval_results[
            (eval_results["category"] != eval_results["expected_category"])
            | (eval_results["priority"] != eval_results["expected_priority"])
        ]
        if len(wrong):
            st.markdown("**Ошибки на эталонном наборе**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Обращение": wrong["text"],
                        "Категория: ожидалось → получено": wrong["expected_category"]
                        + " → "
                        + wrong["category"],
                        "Приоритет: ожидалось → получено": wrong["expected_priority"]
                        + " → "
                        + wrong["priority"],
                    }
                ),
                hide_index=True,
            )
    unclear = log["needs_clarification"].fillna(False).astype(bool)
    review = log[(log["confidence"] < 0.6) | unclear]
    if len(review):
        st.markdown("**На проверку человеку** (уверенность ниже 60% или нужны уточнения)")
        recent = review.sort_values("time", ascending=False).head(10).copy()
        recent["confidence"] = recent["confidence"] * 100
        st.dataframe(
            recent[["time", "text", "category", "priority", "confidence"]],
            hide_index=True,
            column_config={
                "time": st.column_config.DatetimeColumn("Время", format="DD.MM HH:mm"),
                "text": "Обращение",
                "category": "Категория",
                "priority": "Приоритет",
                "confidence": st.column_config.NumberColumn("Уверенность", format="%.0f%%"),
            },
        )

    st.subheader("Бизнес-эффект: оценка")
    st.caption(
        "Оценка на ваших допущениях. Пока специалист подтверждает каждую заявку, экономия меньше."
    )
    inputs = st.columns(4)
    per_day = inputs[0].number_input("Обращений в день", 1, 100_000, 1000, step=100)
    minutes = inputs[1].number_input(
        "Минут на ручную сортировку одной заявки", 0.5, 30.0, 3.0, step=0.5
    )
    price_in = inputs[2].number_input(
        "Цена 1 млн входных токенов, $",
        0.0,
        100.0,
        0.15,
        step=0.05,
        help="По умолчанию — цена Groq для gpt-oss-120b, проверьте актуальную",
    )
    price_out = inputs[3].number_input(
        "Цена 1 млн выходных токенов, $", 0.0, 100.0, 0.60, step=0.05
    )
    effect = business_estimate(log, per_day, minutes, price_in, price_out)
    tiles = st.columns(4)
    tiles[0].metric(
        "Часов сортировки в месяц",
        f"{effect['hours']:,.0f}".replace(",", " "),
        border=True,
        help="Время первой линии на ручную сортировку, которое можно передать ассистенту",
    )
    tiles[1].metric(
        "Это ставок первой линии",
        f"{effect['fte']:.1f}",
        border=True,
        help=f"Одна ставка — {HOURS_PER_FTE} рабочих часов в месяц",
    )
    tiles[2].metric(
        "Стоимость LLM в месяц",
        "нет данных" if effect["cost_month"] is None else f"${effect['cost_month']:,.0f}",
        border=True,
        help="По среднему числу токенов на заявку из журнала"
        + ("" if effect["cost_1000"] is None else f"; ${effect['cost_1000']:.2f} за 1 000 заявок"),
    )
    tiles[3].metric(
        "Самообслуживание в месяц",
        "нет данных"
        if effect["self_service_month"] is None
        else f"{effect['self_service_month']:,.0f}".replace(",", " "),
        border=True,
        help="Консультации и простые запросы, которые можно закрыть без специалиста",
    )
