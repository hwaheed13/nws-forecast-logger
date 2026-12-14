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

STATUS: AUTHORITATIVE (2026-12-02)
  With --publish the engine writes the published call. It runs after
  prediction_writer in every workflow and overwrites the decision fields, so
  the legacy holds/floors/caps can no longer change what the models said. If
  the legacy writer produced no row, the engine creates one. A year of replay
  (273 / 268 days) and live cycle-by-cycle parity justified the switch.

  prediction_writer still runs for ONE job: collecting the station snapshot
  (atm_snapshot) shown on the Why tab, and scoring. When that collector is
  ported here, prediction_writer.py can be deleted.

  Every call is also appended to {prefix}engine_log.csv — the append-only,
  git-committed public record.

Usage:
    python engine.py --publish             # both cities: predict, log, publish
    python engine.py --city nyc            # predict today + tomorrow, append to the log only
    python engine.py --city nyc --dry-run  # print, write nothing
    python engine.py --compare             # engine log vs production ledger vs actuals
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import consensus_model
import intraday_model
from city_config import CITIES, get_city_config
from nwslogger.score.settle import bucket_contains, round_half_up

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
LOG_COLS = ["ts_utc", "city", "target_date", "lead", "version", "point_f", "pick", "pick_prob",
            "runner_up", "runner_up_prob", "market_leader", "market_price_of_pick", "edge",
            "nws", "accuweather", "obs_max", "n_models", "probs", "prices"]


# ───────────────────────── collect ─────────────────────────

def overnight_accu_row(r: dict) -> bool:
    """AccuWeather rows stamped before 4 AM were logged against the wrong day
    (see accuweather_logger.py, fixed 2026-12-14). The log is append-only, so
    they stay in it; nothing should read them."""
    if (r.get("source") or "") != "AccuWeather":
        return False
    ts = (r.get("timestamp") or "").strip()
    return len(ts) >= 13 and ts[11:13].isdigit() and int(ts[11:13]) < 4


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
            if overnight_accu_row(r):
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


def cap_confidence(aligned: dict[str, float], cap: float) -> dict[str, float]:
    """Hold the top bucket at `cap`, handing the excess to the others in proportion."""
    top = max(aligned, key=aligned.get)
    if aligned[top] <= cap:
        return aligned
    rest = sum(v for k, v in aligned.items() if k != top)
    extra = aligned[top] - cap
    return {k: (cap if k == top else round(v + (extra * v / rest if rest > 0 else extra / max(len(aligned) - 1, 1)), 4))
            for k, v in aligned.items()}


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
    row = {"bucket_probs_1f": best["bucket_probs_1f"],
           "city": city, "target_date": target_date, "lead": lead, "version": best["version"],
           "point_f": best["center"], "nws": nws, "accuweather": accu,
           "obs_max": best.get("obs_max"), "n_models": cons["n_models"]}

    market = kalshi_market(city, target_date)
    if market:
        aligned = align(best["bucket_probs_1f"], market)
        if lead == "same_day" and best.get("dsm_max") is None and best.get("hour_lst", 24) < 16:
            aligned = cap_confidence(aligned, CONFIDENCE_CAP)
        ranked = sorted(aligned.items(), key=lambda kv: -kv[1])
        trading = any((b["price"] or 0) > 0 for b in market)
        prices = {b["label"]: b["price"] for b in market} if trading else {}
        pick, prob = ranked[0]
        # Don't flap. On 2026-12-02 the New York pick changed five times in two
        # hours while the point sat on a bucket edge (49.3–49.9°F). A new bucket
        # must lead the one we last published by a clear margin before the pick moves.
        prev = last_pick(city, target_date)
        if prev and prev != pick and prev in aligned and prob - aligned[prev] < SWITCH_MARGIN:
            pick, prob = prev, aligned[prev]
            ranked = [(pick, prob)] + [kv for kv in ranked if kv[0] != pick]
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


# ───────────────────────── publish (the dashboard reads this) ─────────────────────────

def _sb(method: str, query: str, body: dict, prefer: str) -> list:
    url, key = os.environ.get("SUPABASE_URL", "").rstrip("/"), os.environ.get("SUPABASE_SERVICE_ROLE", "")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_ROLE not set")
    req = urllib.request.Request(
        f"{url}/rest/v1/prediction_logs{query}", data=json.dumps(body).encode("utf-8"), method=method,
        headers={"Content-Type": "application/json", "apikey": key,
                 "Authorization": f"Bearer {key}", "Prefer": prefer})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            text = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"supabase {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}") from e
    return json.loads(text) if text.strip() else []


def publish(row: dict) -> str:
    """Make this call the published one.

    The row key is the legacy writer's ({city}:bcp_v1:{date}:{3-hour bucket}),
    so there is exactly one row per bucket whoever wrote it. If the legacy
    writer already created the row this cycle (it still collects the station
    snapshot shown on the Why tab), only the DECISION fields are overwritten —
    the engine has the final say and none of the legacy holds, floors or caps
    can change what the models said. If the row does not exist, the engine
    creates it, so the dashboard keeps updating without the legacy writer.
    """
    city, target = row["city"], row["target_date"]
    tz = ZoneInfo(get_city_config(city)["timezone"])
    now = datetime.now(tz)
    bucket_hour = (now.hour // 3) * 3
    key = f"{city}:bcp_v1:{target}:{bucket_hour:02d}"
    today = row["lead"] == "same_day" or target == now.date().isoformat()
    point = float(row["point_f"])
    t = round_half_up(point)
    probs = row.get("bucket_probs_1f") or {}
    pick = row.get("pick") or f"{t}-{t + 1}"                 # market not listed → 1°F label
    decision = {
        "ml_f": point, "prediction_value": point,
        "ml_bucket": pick,
        "ml_confidence": row.get("pick_prob") if row.get("pick") else probs.get(f"{t}-{t + 1}", 0.0),
        "ml_bucket_probs": probs, "ml_version": row["version"],
        "model_name": row["version"], "version": row["version"],
        "ml_bucket_2": row.get("runner_up"), "ml_bucket_2_prob": row.get("runner_up_prob"),
        "timestamp": now.isoformat(), "timestamp_et": now.isoformat(),
    }
    if row.get("nws") is not None:
        decision["nws_d0" if today else "nws_d1"] = row["nws"]
    if row.get("accuweather") is not None:
        decision["accuweather"] = row["accuweather"]
    updated = _sb("PATCH", f"?idempotency_key=eq.{urllib.parse.quote(key)}", decision, "return=representation")
    if updated:
        return "updated"
    full = {
        **decision, "idempotency_key": key, "city": city, "target_date": target,
        "lead_used": "today_for_today" if today else "today_for_tomorrow",
        "snapshot_hour": bucket_hour, "source_card": "engine",
        "recommendation": "engine — legacy writer produced no row this cycle",
    }
    if row.get("prices"):
        full["kalshi_market_snapshot"] = row["prices"]
    _sb("POST", "?on_conflict=idempotency_key", full, "resolution=merge-duplicates,return=minimal")
    return "created"


# ───────────────────────── record ─────────────────────────

# Probability lead a new bucket needs before the pick changes. Replayed over a
# year of days: at 10 points the pick left the winning bucket and came back on
# 34% of New York days (30% in LA); at 20 points that falls to 24% (18%) with
# the same share of the day spent on the winner. One switch in three abandons
# the winner, so a switch has to be earned.
SWITCH_MARGIN = 0.20
# While the high is still to come the model's 80–90% calls only won 65–75% of
# the time in replay. Until the station's own running maximum (DSM) is in, or
# 4 PM standard time, no bucket is shown above this.
CONFIDENCE_CAP = 0.75
TIMELINE_DAYS = 4


def _log_rows(city: str, tail: int = 4000) -> list[dict]:
    path = log_path(city)
    if not path.exists():
        return []
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return rows[-tail:]


def last_pick(city: str, target_date: str) -> Optional[str]:
    for r in reversed(_log_rows(city)):
        if r.get("target_date") == target_date and r.get("pick"):
            return r["pick"]
    return None


def write_timeline(city: str) -> None:
    """{prefix}pick_timeline.json — for each recent day, every time the pick
    changed (plus the latest call). The dashboard uses it to say honestly how
    much of the day the model was on the winning bucket and when it got there."""
    days: dict[str, list[dict]] = {}
    for r in _log_rows(city):
        if not r.get("pick"):
            continue
        seq = days.setdefault(r["target_date"], [])
        entry = {"t": r["ts_utc"], "pick": r["pick"], "prob": float(r["pick_prob"] or 0),
                 "point": float(r["point_f"]), "lead": r["lead"],
                 "obs_max": float(r["obs_max"]) if r.get("obs_max") else None,
                 "market_leader": r.get("market_leader") or None}
        if not seq or seq[-1]["pick"] != entry["pick"]:
            seq.append(entry)
        else:
            seq[-1]["last_t"] = r["ts_utc"]            # still holding this pick
    keep = sorted(days)[-TIMELINE_DAYS:]
    Path(f"{get_city_config(city)['model_prefix']}pick_timeline.json").write_text(
        json.dumps({"city": city, "days": {d: days[d] for d in keep}}, indent=1))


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


def run(city: str, dry_run: bool = False, publish_rows: bool = False, log_rows: bool = True) -> list[dict]:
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
        if log_rows:
            append(city, rows)
            write_timeline(city)
        if publish_rows:
            for r in rows:
                try:
                    print(f"📤 [{city}] {r['target_date']}: {publish(r)} in prediction_logs")
                except Exception as e:           # the legacy writer's row stays in place
                    print(f"::warning::[{city}] {r['target_date']} publish failed: {e}")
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
    ap.add_argument("--no-log", action="store_true",
                    help="publish only; do not append to the engine log (the fast in-between runs)")
    ap.add_argument("--publish", action="store_true",
                    help="also write the call to Supabase prediction_logs (what the dashboard reads)")
    args = ap.parse_args()
    if args.compare:
        compare()
        return 0
    for c in ([args.city] if args.city else list(CITIES)):
        run(c, args.dry_run, args.publish, not args.no_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
