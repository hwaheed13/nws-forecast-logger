#!/usr/bin/env python3
"""
production_report.py — THE moat measurement.

Compares the production ML model's logged predictions (predictions_ledger.csv,
exported nightly from Supabase) against the public benchmarks it must beat:
NWS day-before, AccuWeather day-before. All errors are measured against the
OFFICIAL CLI actual highs in the NWS forecast log — the number the market
settles on.

CV metrics in model_metadata_v16.json estimate the moat; this report measures
it. If ml_mae is not clearly below nws_mae here, the moat does not exist in
production, whatever CV says.

Usage:
    python production_report.py            # both cities, 30/90/all-day windows
    python production_report.py --city nyc
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from city_config import CITIES, get_city_config
from nwslogger.data.truth import load_official_actuals


def load_day_before_forecasts(csv_path: str, date_col: str, ts_col: str,
                              value_col: str, type_col: str | None = None) -> dict[str, float]:
    """Latest forecast whose timestamp's calendar date == target_date - 1."""
    best: dict[str, tuple[str, float]] = {}
    p = Path(csv_path)
    if not p.exists():
        return {}
    with p.open() as f:
        for r in csv.DictReader(f):
            if type_col and r.get(type_col) != "forecast":
                continue
            d, ts, v = r.get(date_col), r.get(ts_col, ""), r.get(value_col)
            if not d or not ts or not v:
                continue
            try:
                target = datetime.strptime(str(d)[:10], "%Y-%m-%d")
                ts_day = str(ts)[:10]
                if datetime.strptime(ts_day, "%Y-%m-%d") != target - timedelta(days=1):
                    continue
                fv = float(v)
            except (ValueError, TypeError):
                continue
            if d not in best or ts > best[d][0]:
                best[d] = (ts, fv)
    return {d: v for d, (_, v) in best.items()}


def _parity_from_label(label: str):
    """Low-edge parity of a 2°F Kalshi range label ("48-49" → 0); None otherwise."""
    try:
        if label and "-" in label and not label.startswith(("<=", ">=")):
            lo, hi = label.split("-")
            if int(hi) - int(lo) == 1:
                return int(lo) % 2
    except ValueError:
        pass
    return None


def load_ledger(prefix: str) -> dict[str, dict]:
    """Night-before (canonical) production predictions keyed by target_date."""
    p = Path(f"{prefix}predictions_ledger.csv")
    out: dict[str, dict] = {}
    if not p.exists():
        return out
    with p.open() as f:
        for r in csv.DictReader(f):
            d = r.get("target_date")
            if not d:
                continue
            # Prefer the canonical (first-of-day) prediction — the honest
            # night-before call, comparable to a day-before public forecast.
            row = out.setdefault(d, {})
            mlf = r.get("ml_f_canonical") or r.get("ml_f")
            if mlf:
                row.setdefault("ml_f", mlf)
            if r.get("ml_f"):
                row["ml_latest"] = r["ml_f"]      # final same-day call
            if r.get("ml_bucket_canonical"):
                row.setdefault("ml_bucket", r["ml_bucket_canonical"])
            if r.get("ml_version"):
                row["ml_version"] = r["ml_version"]
            # The day's real Kalshi grid: any listed 2°F range fixes the parity.
            for lab in (r.get("kalshi_buckets") or "").split("|") + [r.get("ml_bucket") or ""]:
                par = _parity_from_label(lab)
                if par is not None:
                    row.setdefault("parity", par)
                    break
    return out


def load_backtest(prefix: str) -> dict[str, float]:
    """v17 walk-forward predictions (consensus_model.py) keyed by date."""
    p = Path(f"{prefix}consensus_backtest.csv")
    if not p.exists():
        return {}
    with p.open() as f:
        return {r["date"]: float(r["stack"]) for r in csv.DictReader(f) if r.get("stack")}


_ENGINE_PARITY: dict[str, int] = {}


def load_engine_calls(prefix: str) -> tuple[dict[str, float], dict[str, float]]:
    """(first call, last call) point estimate per target date from *engine_log.csv."""
    first: dict[str, float] = {}
    last: dict[str, float] = {}
    p = Path(f"{prefix}engine_log.csv")
    if p.exists():
        with p.open() as f:
            for r in csv.DictReader(f):
                try:
                    v = float(r["point_f"])
                except (KeyError, ValueError, TypeError):
                    continue
                first.setdefault(r["target_date"], v)
                last[r["target_date"]] = v
                par = _parity_from_label(r.get("pick") or "")
                if par is None:
                    for lab in (json.loads(r["probs"]) if r.get("probs") else {}):
                        par = _parity_from_label(lab)
                        if par is not None:
                            break
                if par is not None:
                    _ENGINE_PARITY.setdefault(r["target_date"], par)
    return first, last


def mae(pairs: list[tuple[float, float]]) -> float | None:
    return round(sum(abs(a - b) for a, b in pairs) / len(pairs), 2) if pairs else None


def same_bucket(pred: float, actual: float, parity: int | None) -> float:
    """1/0 if the rounded forecast lands in the settled 2°F bucket. With the
    day's grid unknown, the mean over both possible grids."""
    p, a = int(pred + 0.5) if pred >= 0 else round(pred), int(actual + 0.5)
    pars = (parity,) if parity is not None else (0, 1)
    return sum((p - k) // 2 == (a - k) // 2 for k in pars) / len(pars)


def contender_stats(dates, preds: dict, actuals: dict, ledger: dict) -> dict:
    ds = [d for d in dates if d in preds]
    if not ds:
        return {"n": 0, "mae": None, "bucket_hit": None}
    return {
        "n": len(ds),
        "mae": mae([(preds[d], actuals[d]) for d in ds]),
        "bucket_hit": round(sum(same_bucket(preds[d], actuals[d],
                                            (ledger.get(d) or {}).get("parity"))
                                for d in ds) / len(ds), 3),
    }


def build_scoreboard(city: str, windows=(30, 90, None)) -> dict:
    """Everything the report and the dashboard show, in one structure.

    Like-for-like: within a window every contender is scored on the SAME days
    (days where production ML, NWS d-1 and AccuWeather d-1 all exist), on the
    official CLI high, on that day's real Kalshi 2°F grid.
    """
    cfg = get_city_config(city)
    prefix = cfg["model_prefix"]
    actuals = load_official_actuals(cfg["nws_csv"])
    nws_db = load_day_before_forecasts(cfg["nws_csv"], "target_date", "timestamp",
                                       "predicted_high", type_col="forecast_or_actual")
    accu_db = load_day_before_forecasts(cfg["accu_csv"], "target_date", "timestamp",
                                        "predicted_high")
    ledger = load_ledger(prefix)
    ml = {}
    for d, row in ledger.items():
        try:
            ml[d] = float(row["ml_f"])
        except (KeyError, ValueError, TypeError):
            pass
    bt = load_backtest(prefix)
    # The ledger is exported from Supabase once a night, so yesterday would be
    # missing until the following night. The engine's own log is committed
    # every 10 minutes: use its first and last call of the day to fill gaps.
    _ENGINE_PARITY.clear()
    eng_first, eng_last = load_engine_calls(prefix)
    for d, par in _ENGINE_PARITY.items():
        ledger.setdefault(d, {}).setdefault("parity", par)
    for d, v in eng_first.items():
        if d not in ml:
            ml[d] = v
            ledger.setdefault(d, {}).setdefault("ml_version", "v17")
    ml_final = {}
    for d, row in ledger.items():
        try:
            ml_final[d] = float(row["ml_latest"])
        except (KeyError, ValueError, TypeError):
            pass
    for d, v in eng_last.items():
        ml_final.setdefault(d, v)
        ledger.setdefault(d, {}).setdefault("ml_latest", v)

    today = datetime.now()
    out = {"city": city, "label": cfg["label"], "generated": today.strftime("%Y-%m-%d"),
           "windows": {}, "daily": []}
    for w in windows:
        lo = (today - timedelta(days=w)).strftime("%Y-%m-%d") if w else "0000"
        common = [d for d in actuals if d >= lo and d in ml and d in nws_db and d in accu_db]
        key = f"last_{w}d" if w else "all"
        out["windows"][key] = {
            "n_common_days": len(common),
            "production_ml": contender_stats(common, ml, actuals, ledger),
            # Final same-day call: converges on the thermometer, so it is NOT
            # the skill measure — shown only so users can see both.
            "production_ml_final": contender_stats([d for d in common if d in ml_final],
                                                   ml_final, actuals, ledger),
            "nws_day_before": contender_stats(common, nws_db, actuals, ledger),
            "accuweather_day_before": contender_stats(common, accu_db, actuals, ledger),
            # v17 is a walk-forward BACKTEST until it has its own ledger days.
            "v17_backtest": contender_stats([d for d in common if d in bt], bt, actuals, ledger),
        }
    for d in sorted(actuals)[-180:]:
        par = (ledger.get(d) or {}).get("parity")
        row = {"date": d, "actual": actuals[d], "parity": par,
               "ml_version": (ledger.get(d) or {}).get("ml_version")}
        try:
            latest = float((ledger.get(d) or {}).get("ml_latest"))
            row["ml_latest"] = round(latest, 1)
            row["ml_latest_hit"] = same_bucket(latest, actuals[d], par)
        except (TypeError, ValueError):
            pass
        for name, src in (("ml", ml), ("nws", nws_db), ("accu", accu_db), ("v17_bt", bt)):
            if d in src:
                row[name] = round(src[d], 1)
                row[name + "_hit"] = same_bucket(src[d], actuals[d], par)
        out["daily"].append(row)
    return out


def report_city(city: str, windows=(30, 90, None)) -> dict:
    sb = build_scoreboard(city, windows)
    print(f"\n{'═' * 78}\n{sb['label']} — production accuracy vs OFFICIAL actuals "
          f"(same days for every column)\n{'═' * 78}")
    print(f"  {'window':<10}{'days':>5} │{'ML prod':>9}{'NWS d-1':>9}{'Accu d-1':>9}{'v17 bt':>8}"
          f" │{'ML prod':>9}{'NWS d-1':>9}{'Accu d-1':>9}{'v17 bt':>8}")
    print(f"  {'':<10}{'':>5} │{'— MAE °F —':^35} │{'— Kalshi bucket hit —':^35}")

    def f(v, pct=False):
        return "—" if v is None else (f"{100 * v:.0f}%" if pct else f"{v:.2f}")

    for key, wdw in sb["windows"].items():
        cs = [wdw[k] for k in ("production_ml", "nws_day_before",
                               "accuweather_day_before", "v17_backtest")]
        print(f"  {key:<10}{wdw['n_common_days']:>5} │"
              + "".join(f"{f(c['mae']):>{w}}" for c, w in zip(cs, (9, 9, 9, 8))) + " │"
              + "".join(f"{f(c['bucket_hit'], True):>{w}}" for c, w in zip(cs, (9, 9, 9, 8))))
    print("  ML prod = canonical (first-of-day) production call from the ledger. "
          "v17 bt = walk-forward\n  backtest of consensus_model.py on those same days "
          "(becomes 'ML prod' once it has served them).")
    return sb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None, choices=list(CITIES.keys()))
    ap.add_argument("--json", action="store_true",
                    help="also write {prefix}scoreboard.json for the dashboard")
    args = ap.parse_args()
    for c in ([args.city] if args.city else list(CITIES.keys())):
        sb = report_city(c)
        if args.json:
            import json
            out = Path(f"{get_city_config(c)['model_prefix']}scoreboard.json")
            out.write_text(json.dumps(sb, indent=1))
            print(f"  → wrote {out}")
