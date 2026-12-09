import pandas as pd

import analytics


def make_log():
    return analytics.prepare(
        pd.DataFrame(
            [
                {
                    "time": "2026-12-01T10:00:00",
                    "category": "Network / VPN",
                    "type": "Incident",
                    "priority": "High",
                    "needs_clarification": False,
                    "confidence": 0.9,
                    "flags": [],
                    "latency_s": 1.0,
                    "input_tokens": 1600,
                    "output_tokens": 200,
                    "summary": "Не работает VPN",
                },
                {
                    "time": "2026-12-01T11:00:00",
                    "category": "Network / VPN",
                    "type": "Consultation",
                    "priority": "Low",
                    "needs_clarification": False,
                    "confidence": 0.95,
                    "flags": [],
                    "latency_s": 2.0,
                    "input_tokens": 1600,
                    "output_tokens": 200,
                    "summary": "Не работает VPN",
                },
                {
                    "time": "2026-12-02T12:00:00",
                    "category": "Other",
                    "type": "Incident",
                    "priority": "Medium",
                    "needs_clarification": True,
                    "confidence": 0.2,
                    "flags": ["fallback"],
                    "latency_s": 3.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "summary": "Неясное обращение",
                },
                # an old log line without the new fields
                {
                    "time": "2026-12-02T13:00:00",
                    "category": "Email / Outlook",
                    "priority": "Medium",
                    "confidence": 0.8,
                    "flags": [],
                    "latency_s": 1.5,
                },
            ]
        )
    )


def test_kpis():
    k = analytics.kpis(make_log())
    assert k["count"] == 4
    assert k["urgent"] == 0.25
    assert abs(k["self_service"] - 1 / 3) < 1e-9  # counted only where the type is known
    assert abs(k["clarification"] - 1 / 3) < 1e-9
    assert k["no_fallback"] == 0.75


def test_business_estimate():
    effect = analytics.business_estimate(
        make_log(), per_day=1000, minutes=3, price_in=0.15, price_out=0.60
    )
    assert effect["hours"] == 1500
    assert abs(effect["fte"] - 1500 / 168) < 1e-9
    per_ticket = (1600 * 0.15 + 200 * 0.60) / 1_000_000  # rows without tokens are skipped
    assert abs(effect["cost_month"] - per_ticket * 30_000) < 1e-9


def test_quality_uses_eval_and_feedback():
    gold = pd.DataFrame(
        [
            {
                "expected_category": "Network / VPN",
                "category": "Network / VPN",
                "expected_priority": "High",
                "priority": "Medium",
            },
        ]
    )
    feedback = pd.DataFrame([{"predicted_category": "Network / VPN", "correct": True}])
    quality = analytics.quality_by_category(make_log(), gold, feedback).set_index("Категория")
    assert quality.loc["Network / VPN", "Эталон: категория"] == 1.0
    assert quality.loc["Network / VPN", "Эталон: приоритет"] == 0.0
    assert quality.loc["Network / VPN", "Специалисты"] == 1.0


def test_top_summaries_and_insights():
    log = make_log()
    top = analytics.top_summaries(log)
    assert top.iloc[0]["summary"] == "Не работает VPN"
    assert top.iloc[0]["count"] == 2
    lines = analytics.insights(
        log, analytics.quality_by_category(log, pd.DataFrame(), pd.DataFrame())
    )
    assert any("Network / VPN" in line for line in lines)


def test_demo_log_is_marked_and_complete():
    demo = analytics.demo_log(n=200)
    assert len(demo) >= 200
    assert set(demo["source"]) == {"demo"}
    assert set(demo["category"]) <= set(analytics.CATEGORIES)


def test_broken_log_line_is_skipped(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"category": "Other"}\nnot json\n', encoding="utf-8")
    assert len(analytics.read_jsonl(path)) == 1


def test_outage_bursts_found_and_merged():
    times = pd.date_range("2026-12-01 10:00", periods=7, freq="2min")
    log = analytics.prepare(
        pd.DataFrame(
            {
                "time": [t.isoformat() for t in times],
                "category": "Network / VPN",
                "type": "Incident",
                "priority": "High",
                "flags": [[]] * 7,
            }
        )
    )
    bursts = analytics.outage_bursts(log)
    assert len(bursts) == 1
    assert bursts.iloc[0]["count"] == 7


def test_demo_log_has_an_outage():
    assert len(analytics.outage_bursts(analytics.demo_log())) >= 1
