import sys
from pathlib import Path

import pandas as pd

from assistant import MODEL, analyze

LEVELS = ["Low", "Medium", "High", "Critical"]
SHORT = {
    "Active Directory": "AD",
    "Email / Outlook": "Email",
    "Network / VPN": "Network",
    "Microsoft 365 / Teams": "M365",
    "IT Services": "IT Services",
    "Workstation": "Workstation",
    "Other": "Other",
}


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(data):
    rows = []
    for i, item in enumerate(data.itertuples(), start=1):
        ticket, info = analyze(item.text, source="eval")
        rows.append(
            {
                "text": item.text,
                "expected_category": item.category,
                "category": ticket.category,
                "expected_priority": item.priority,
                "priority": ticket.priority,
                "confidence": ticket.confidence,
                "attempts": info["attempts"],
                "fallback": "fallback" in ticket.flags,
                "latency_s": info["latency_s"],
                "input_tokens": info["input_tokens"],
                "output_tokens": info["output_tokens"],
            }
        )
        print(f"{i}/{len(data)}  {ticket.category} | {ticket.priority} | {info['latency_s']} с")
    return pd.DataFrame(rows)


def confusion(results, expected, predicted, labels, names=None):
    table = pd.crosstab(results[expected], results[predicted])
    table = table.reindex(index=labels, columns=labels, fill_value=0)
    if names:
        table = table.rename(index=names, columns=names)
    table.index.name = "ожидалось \\ получено"
    return md_table(table.reset_index())


def make_report(results):
    n = len(results)
    level = {p: i for i, p in enumerate(LEVELS)}
    gap = (results["priority"].map(level) - results["expected_priority"].map(level)).abs()
    results["category_ok"] = results["category"] == results["expected_category"]
    results["priority_ok"] = gap == 0
    results["priority_near"] = gap <= 1

    def share(mask):
        return f"{int(mask.sum())} из {n} ({mask.mean():.0%})"

    latency = results["latency_s"]
    summary = pd.DataFrame(
        [
            ("Категория верна", share(results["category_ok"])),
            ("Приоритет совпал", share(results["priority_ok"])),
            ("Приоритет с ошибкой не больше одного уровня", share(results["priority_near"])),
            (
                "Корректный JSON с первой попытки",
                share((results["attempts"] == 1) & ~results["fallback"]),
            ),
            ("Резервные заявки (fallback)", share(results["fallback"])),
            (
                "Время ответа: среднее / p95",
                f"{latency.mean():.1f} с / {latency.quantile(0.95):.1f} с",
            ),
            (
                "Токенов на заявку: вход / выход",
                f"{results['input_tokens'].mean():.0f} / {results['output_tokens'].mean():.0f}",
            ),
        ],
        columns=["Метрика", "Значение"],
    )

    errors = results[~results["category_ok"] | ~results["priority_ok"]]
    errors = errors[["text", "expected_category", "category", "expected_priority", "priority"]]
    errors.columns = [
        "Обращение",
        "Категория: ожидалось",
        "Категория: получено",
        "Приоритет: ожидалось",
        "Приоритет: получено",
    ]

    return "\n".join(
        [
            "# Оценка качества на размеченном наборе",
            "",
            f"Модель: `{MODEL}`. Набор `eval_set.csv`: {n} обращений, по 4 на каждую категорию, "
            "все уровни приоритета, есть обращения на английском и казахском. Разметка сделана вручную "
            "по правилам из задания. Набор не пересекается с тестами и few-shot примерами.",
            "",
            md_table(summary),
            "",
            "Приоритет отчасти субъективен (например, Low или Medium для мелкой проблемы с обходным путём), "
            "поэтому отдельно показана доля ответов с ошибкой не больше одного уровня. "
            "Время ответа включает ожидание при лимитах бесплатного тарифа.",
            "",
            "## Матрица ошибок: категории",
            "",
            confusion(results, "expected_category", "category", list(SHORT), SHORT),
            "",
            "## Матрица ошибок: приоритеты",
            "",
            confusion(results, "expected_priority", "priority", LEVELS),
            "",
            "## Расхождения с разметкой",
            "",
            md_table(errors) if len(errors) else "Расхождений нет.",
            "",
        ]
    )


if __name__ == "__main__":
    # python evaluate.py --tag gpt-oss-20b  ->  results/eval_report_gpt-oss-20b.md
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    suffix = f"_{tag}" if tag else ""
    data = pd.read_csv("eval_set.csv")
    results = run(data)
    report = make_report(results)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/eval_report{suffix}.md").write_text(report, encoding="utf-8")
    results.to_csv(f"results/eval_results{suffix}.csv", index=False, encoding="utf-8-sig")
    print()
    print(report)
