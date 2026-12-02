#!/usr/bin/env python3
"""
engine.py — the whole prediction path in one small, readable file.

    collect → predict → map to Kalshi → record

WHY THIS EXISTS (2026-12)
  prediction_writer.py is ~9,500 lines of holds, floors, caps and freezes
  written around models that are no longer served. The two models that ARE
  served (consensus_model, intraday_model) are small; the code between them
  and the published pick should be too, so that what is published is exactly
  what was measured in the walk-forward tests.

STATUS: SHADOW MODE
  This runs beside prediction_writer on every cycle and appends one row per
  city/day to {prefix}engine_log.csv. It does not write to Supabase and the
  dashboard does not read it yet. Once its log has matched or beaten the
  production ledger for a week (compare with `python engine.py --compare`),
  it takes over the write and prediction_writer is retired.

  The log is also the tamper-evident public record: append-only, committed to
  git by the workflow, one timestamped row per call.

Usage:
    python engine.py --city nyc            # predict today + tomorrow, append to the log
    python engine.py --city nyc --dry-run  # print, write nothing
    python engine.py --compare             # engine log vs production ledger vs actuals
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import consensus_model
import intraday_model
from city_config import CITIES, get_city_config
from nwslogger.score.settle import bucket_contains, round_half_up

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
LOG_COLS = ["ts_utc", "city", "target_date", "lead", "version", "point_f", "pick", "pick_prob",
            "runner_up", "runner_up_prob", "market_leader", "market_price_of_pick", "edge",
            "nws", "accuweather", "obs_max", "n_models", "probs", "prices"]


# ───────────────────────── collect ─────────────────────────

def latest_forecast(csv_path: str, target_date: str) -> Optional[float]:
    """Newest logged forecast for target_date (the logs are append-only)."""
    p = Path(csv_path)
    if not p.exists():
        return None
    best = None
    with p.open() as f:
        for r in csv.DictReader(f):
            if r.get("forecast_or_actual", "forecast") != "forecast":
                continue
            if (r.get("target_date") or "")[:10] != target_date or not r.get("predicted_high"):
                continue
            try:
                best = float(r["predicted_high"])       # later rows overwrite earlier ones
            except ValueError:
                pass
    return best


def kalshi_market(city: str, target_date: str) -> list[dict]:
    """[{label, lo, hi, price}] sorted cold → warm. lo/hi None = open-ended. [] if unlisted."""
    series = get_city_config(city)["kalshi_series"]
    d = datetime.strptime(target_date, "%Y-%m-%d")
    ticker = f"{series}-{d:%y}{d:%b}".upper() + f"{d:%d}"
    try:
        req = urllib.request.Request(f"{KALSHI_API}/markets?event_ticker={ticker}",
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            markets = json.loads(r.read().decode("utf-8")).get("markets", [])
    except Exception as e:
        print(f"⚠️ Kalshi fetch failed for {ticker}: {e}")
        return []
    out = []
    for m in markets:
        st, fl, cap = str(m.get("strike_type") or "").lower(), m.get("floor_strike"), m.get("cap_strike")
        if st == "between" and fl is not None and cap is not None:
            lo, hi = int(math.floor(float(fl))), int(math.floor(float(cap)))
        elif st == "less" and cap is not None:
            lo, hi = None, int(math.ceil(float(cap))) - 1
        elif st == "greater" and fl is not None:
            lo, hi = int(math.floor(float(fl))) + 1, None
        else:
            continue
        bid, ask = _price(m.get("yes_bid_dollars")), _price(m.get("yes_ask_dollars"))
        price = (bid + ask) / 2 if bid is not None and ask is not None else (bid if bid is not None else ask)
        label = f"<={hi}" if lo is None else f">={lo}" if hi is None else f"{lo}-{hi}"
        out.append({"label": label, "lo": lo, "hi": hi, "price": price})
    return sorted(out, key=lambda b: -1e9 if b["lo"] is None else b["lo"])


def _price(raw) -> Optional[float]:
    try:
        v = float(raw)
        return v / 100 if 1 < v <= 100 else v if 0 <= v <= 1 else None
    except (TypeError, ValueError):
        return None


# ───────────────────────── predict + map ─────────────────────────

def align(probs_1f: dict[str, float], market: list[dict]) -> dict[str, float]:
    """Sum P(high == N) (stored under 'N-(N+1)') into each market bucket."""
    ints = {}
    for k, p in probs_1f.items():
        m = re.match(r"^(-?\d+)-", k)
        if m:
            ints[int(m.group(1))] = p
    total = sum(ints.values()) or 1.0
    return {b["label"]: round(sum(p for t, p in ints.items() if bucket_contains(b["label"], t)) / total, 4)
            for b in market}


def predict_day(city: str, target_date: str, is_today: bool) -> Optional[dict]:
    cfg = get_city_config(city)
    nws = latest_forecast(cfg["nws_csv"], target_date)
    accu = latest_forecast(cfg["accu_csv"], target_date)
    cons = consensus_model.predict(city, target_date, nws=nws, accu=accu)
    if cons is None:
        return None
    best, lead = cons, "day_before"
    if is_today:
        try:
            intra = intraday_model.predict(city, target_date, P=cons["center"], sd=cons["spread_sd"])
        except Exception as e:
            print(f"⚠️ [{city}] same-day model unavailable: {e}")
            intra = None
        if intra is not None:
            best, lead = intra, "same_day"
    row = {"city": city, "target_date": target_date, "lead": lead, "version": best["version"],
           "point_f": best["center"], "nws": nws, "accuweather": accu,
           "obs_max": best.get("obs_max"), "n_models": cons["n_models"]}

    market = kalshi_market(city, target_date)
    if market:
        aligned = align(best["bucket_probs_1f"], market)
        ranked = sorted(aligned.items(), key=lambda kv: -kv[1])
        trading = any((b["price"] or 0) > 0 for b in market)
        prices = {b["label"]: b["price"] for b in market} if trading else {}
        pick, prob = ranked[0]
        if prob <= 0:                                   # no mass in any listed bucket
            t = round_half_up(best["center"])
            pick = next((b["label"] for b in market if bucket_contains(b["label"], t)), pick)
            prob = aligned.get(pick, 0.0)
        row.update({
            "pick": pick, "pick_prob": prob,
            "runner_up": ranked[1][0] if len(ranked) > 1 else None,
            "runner_up_prob": ranked[1][1] if len(ranked) > 1 else None,
            "market_leader": max(prices, key=lambda k: prices[k] or 0) if prices else None,
            "market_price_of_pick": prices.get(pick),
            "edge": round(prob - prices[pick], 4) if prices.get(pick) is not None else None,
            "probs": json.dumps(aligned), "prices": json.dumps(prices) if prices else None,
        })
    return row


# ───────────────────────── record ─────────────────────────

def log_path(city: str) -> Path:
    return Path(f"{get_city_config(city)['model_prefix']}engine_log.csv")


def append(city: str, rows: list[dict]) -> None:
    path = log_path(city)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in LOG_COLS})


def run(city: str, dry_run: bool = False) -> list[dict]:
    today = intraday_model.lst_now(city).date()          # the climate-report day
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for target, is_today in ((today, True), (today + timedelta(days=1), False)):
        try:
            r = predict_day(city, target.isoformat(), is_today)
        except Exception as e:
            print(f"⚠️ [{city}] {target}: {e}")
            r = None
        if r is None:
            print(f"⏸️ [{city}] {target}: no prediction this cycle (inputs unavailable)")
            continue
        r["ts_utc"] = ts
        rows.append(r)
        print(f"🎯 [{city}] {target} {r['lead']:<10} {r['version']}: {r['point_f']}°F → "
              f"{r.get('pick') or 'market not listed'}"
              + (f" ({r['pick_prob']:.0%}" + (f" vs {r['market_price_of_pick']:.0%} market" if r.get("market_price_of_pick") is not None else "") + ")" if r.get("pick") else ""))
    if rows and not dry_run:
        append(city, rows)
    return rows


# ───────────────────────── compare (shadow → takeover gate) ─────────────────────────

def compare() -> None:
    """First call of each day: engine log vs production ledger, on days both have."""
    from nwslogger.data.truth import load_official_actuals
    for city in CITIES:
        cfg = get_city_config(city)
        actual = load_official_actuals(cfg["nws_csv"])
        eng: dict[str, dict] = {}
        if log_path(city).exists():
            with log_path(city).open() as f:
                for r in csv.DictReader(f):
                    if r.get("pick"):
                        eng.setdefault(r["target_date"], r)          # first call of the day
        prod: dict[str, dict] = {}
        ledger = Path(f"{cfg['model_prefix']}predictions_ledger.csv")
        if ledger.exists():
            with ledger.open() as f:
                for r in csv.DictReader(f):
                    if r.get("ml_bucket_canonical"):
                        prod[r["target_date"]] = r
        days = sorted(d for d in eng if d in prod and d in actual)
        if not days:
            print(f"{cfg['label']}: no settled days in both logs yet.")
            continue
        hit = lambda label, d: bool(bucket_contains(label, round_half_up(actual[d])))
        e = sum(hit(eng[d]["pick"], d) for d in days)
        p = sum(hit(prod[d]["ml_bucket_canonical"], d) for d in days)
        print(f"{cfg['label']}: {len(days)} settled days — engine first call {e}/{len(days)} "
              f"({e / len(days):.0%}) · production first call {p}/{len(days)} ({p / len(days):.0%})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=list(CITIES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare()
        return 0
    for c in ([args.city] if args.city else list(CITIES)):
        run(c, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
