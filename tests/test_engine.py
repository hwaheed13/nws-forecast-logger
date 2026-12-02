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
