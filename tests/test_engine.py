"""engine.py — mapping and recording invariants (2026-12)."""
import csv

import engine

MKT = [{"label": "<=47", "lo": None, "hi": 47, "price": 0.02}, {"label": "48-49", "lo": 48, "hi": 49, "price": 0.40},
       {"label": "50-51", "lo": 50, "hi": 51, "price": 0.50}, {"label": ">=52", "lo": 52, "hi": None, "price": 0.08}]


def test_align_sums_every_degree_into_exactly_one_bucket():
    probs = {"46-47": 0.05, "47-48": 0.10, "48-49": 0.20, "49-50": 0.25, "50-51": 0.20, "51-52": 0.10, "52-53": 0.07, "53-54": 0.03}
    a = engine.align(probs, MKT)
    assert abs(sum(a.values()) - 1.0) < 1e-3
    assert a == {"<=47": 0.15, "48-49": 0.45, "50-51": 0.30, ">=52": 0.10}


def test_align_handles_below_zero():
    a = engine.align({"-3--2": 0.5, "-2--1": 0.5}, [{"label": "<=-3", "lo": None, "hi": -3, "price": None},
                                                    {"label": "-2--1", "lo": -2, "hi": -1, "price": None}])
    assert a["<=-3"] == 0.5


def test_log_is_append_only_with_a_stable_header(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "log_path", lambda city: tmp_path / "log.csv")
    engine.append("nyc", [{"ts_utc": "t1", "city": "nyc", "target_date": "2026-12-02", "pick": "50-51"}])
    engine.append("nyc", [{"ts_utc": "t2", "city": "nyc", "target_date": "2026-12-02", "pick": "48-49"}])
    rows = list(csv.DictReader((tmp_path / "log.csv").open()))
    assert [r["ts_utc"] for r in rows] == ["t1", "t2"] and list(rows[0]) == engine.LOG_COLS


ROW = {"city": "nyc", "target_date": "2026-12-03", "lead": "day_before", "version": "v17_consensus",
       "point_f": 54.7, "pick": "54-55", "pick_prob": 0.48, "runner_up": "56-57", "runner_up_prob": 0.3,
       "nws": 55.0, "accuweather": 55.0, "prices": '{"54-55": 0.32}',
       "bucket_probs_1f": {"54-55": 0.25, "55-56": 0.23}}


def test_publish_overwrites_only_decision_fields_when_the_row_exists(monkeypatch):
    calls = []
    monkeypatch.setattr(engine, "_sb", lambda m, q, body, prefer: calls.append((m, q, body)) or [{"id": 1}])
    assert engine.publish(dict(ROW)) == "updated"
    (method, query, body), = calls
    assert method == "PATCH" and "idempotency_key=eq.nyc%3Abcp_v1%3A2026-12-03%3A" in query
    assert body["ml_f"] == 54.7 and body["ml_bucket"] == "54-55" and body["ml_version"] == "v17_consensus"
    assert body["nws_d1"] == 55.0 and "nws_d0" not in body
    # Never touches what the legacy writer owns: the station snapshot, the first call, the scores.
    assert not {"atm_snapshot", "ml_bucket_canonical", "ml_f_canonical", "ml_result", "kalshi_market_snapshot"} & set(body)


def test_publish_creates_the_row_when_the_legacy_writer_did_not(monkeypatch):
    calls = []
    monkeypatch.setattr(engine, "_sb", lambda m, q, body, prefer: calls.append((m, body)) or [])
    assert engine.publish(dict(ROW)) == "created"
    assert [c[0] for c in calls] == ["PATCH", "POST"]
    full = calls[1][1]
    assert full["lead_used"] == "today_for_tomorrow" and full["city"] == "nyc" and full["target_date"] == "2026-12-03"
    assert full["idempotency_key"].startswith("nyc:bcp_v1:2026-12-03:") and full["kalshi_market_snapshot"]


def test_publish_without_a_listed_market_uses_the_degree_label(monkeypatch):
    calls = []
    monkeypatch.setattr(engine, "_sb", lambda m, q, body, prefer: calls.append(body) or [{"id": 1}])
    row = {**ROW, "pick": None, "pick_prob": None, "runner_up": None, "runner_up_prob": None, "prices": None}
    engine.publish(row)
    assert calls[0]["ml_bucket"] == "55-56" and calls[0]["ml_confidence"] == 0.23


def test_confidence_cap_keeps_a_distribution():
    capped = engine.cap_confidence({"46-47": 0.88, "48-49": 0.10, "50-51": 0.02}, 0.75)
    assert capped["46-47"] == 0.75 and abs(sum(capped.values()) - 1.0) < 1e-3
    assert capped["48-49"] > 0.10 and abs(capped["48-49"] / capped["50-51"] - 5) < 0.05    # shared in proportion
    same = {"46-47": 0.6, "48-49": 0.4}
    assert engine.cap_confidence(same, 0.75) is same


def test_a_switch_needs_a_twenty_point_lead():
    assert engine.SWITCH_MARGIN == 0.20
