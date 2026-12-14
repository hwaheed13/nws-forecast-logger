#!/usr/bin/env python3
"""
market_test.py — the only test of the moat that counts: the model against Kalshi.

Beating NWS and AccuWeather is necessary but not the point. The market price
already contains everything public plus whatever the best traders know. This
module compares, on the SAME settled days at the SAME hours, the same-day
model's walk-forward pick with the market's favourite, and prices the result
of buying the model's pick whenever it claimed an edge.

It runs inside the nightly same-day training (intraday_model.train), using
that run's walk-forward predictions, and writes {prefix}market_test.json for
the dashboard. Hourly prices come from Kalshi's public candlestick endpoint,
which only covers recently settled markets — so they are cached in
{prefix}kalshi_candles.csv and the window grows by a day every night.

First run, 2026-12-04, 68 days: model 70% vs market 79% (NYC), 70% vs 84%
(LAX); following the model's "edges" lost about 5¢ per $1 contract.
"""
from __future__ import annotations

import csv
import json
import math
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from city_config import get_city_config

API = "https://api.elections.kalshi.com/trade-api/v2"
HOURS = (8, 10, 12, 13, 14, 15, 16)       # local standard time
EDGE = 0.05                               # model probability − ask needed to "trade"
MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
COLS = ["date", "lo", "hi", "result", "ts", "bid", "ask"]


def _paths(city: str) -> dict:
    p = get_city_config(city)["model_prefix"]
    return {"candles": Path(f"{p}kalshi_candles.csv"), "out": Path(f"{p}market_test.json")}


def _get(url: str, tries: int = 5) -> dict:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(2 * (i + 1))
    return {}


def update_candles(city: str, max_new_days: int = 80) -> pd.DataFrame:
    """Add hourly bid/ask for settled days not yet cached."""
    path = _paths(city)["candles"]
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    done = set(have["date"].astype(str))
    series = get_city_config(city)["kalshi_series"]
    markets, cur = [], ""
    while True:
        r = _get(f"{API}/markets?series_ticker={series}&status=settled&limit=1000" + (f"&cursor={cur}" if cur else ""))
        markets += r.get("markets", [])
        cur = r.get("cursor") or ""
        if not cur or not r.get("markets"):
            break
    rows, new_days = [], set()
    for m in markets:
        code = m["event_ticker"].split("-")[1]
        try:
            d = date(2000 + int(code[:2]), MONTHS[code[2:5]], int(code[5:]))
        except (KeyError, ValueError):
            continue
        if d.isoformat() in done:
            continue
        if d.isoformat() not in new_days and len(new_days) >= max_new_days:
            continue
        st, fl, cap = m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike")
        if st == "between" and fl is not None and cap is not None:
            lo, hi = int(math.floor(fl)), int(math.floor(cap))
        elif st == "less" and cap is not None:
            lo, hi = "", int(math.ceil(cap)) - 1
        elif st == "greater" and fl is not None:
            lo, hi = int(math.floor(fl)) + 1, ""
        else:
            continue
        new_days.add(d.isoformat())
        start = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) - 14 * 3600
        c = _get(f"{API}/series/{series}/markets/{m['ticker']}/candlesticks"
                 f"?start_ts={start}&end_ts={start + 52 * 3600}&period_interval=60").get("candlesticks", [])
        for k in c:
            rows.append([d.isoformat(), lo, hi, m.get("result"), k["end_period_ts"],
                         (k.get("yes_bid") or {}).get("close_dollars"), (k.get("yes_ask") or {}).get("close_dollars")])
        time.sleep(0.15)
    if rows:
        have = pd.concat([have, pd.DataFrame(rows, columns=COLS)]).sort_values(["date", "ts"])
        have.to_csv(path, index=False)
    return have


def _contains(lo, hi, t) -> bool:
    return (pd.isna(lo) or t >= lo) and (pd.isna(hi) or t <= hi)


def evaluate(city: str, T: pd.DataFrame, utc_offset: int, int_probs) -> dict:
    """T = intraday walk-forward rows (date, h, pred, actual, mx). Same days, same hours."""
    C = update_candles(city)
    if C.empty or T.empty:
        return {}
    C = C.copy()
    C["date"] = pd.to_datetime(C["date"])
    for c in ("lo", "hi", "bid", "ask"):
        C[c] = pd.to_numeric(C[c], errors="coerce")
    C["lst"] = pd.to_datetime(C["ts"], unit="s") + pd.Timedelta(hours=utc_offset)
    by_day = {d: g for d, g in C.groupby("date")}
    out = []
    for h in HOURS:
        x = T[T["h"] == h]
        if len(x) < 30:
            continue
        r = (x["actual"] - x["pred"]).values
        z = np.sort(r - np.median(r)).tolist()
        for _, q in x.iterrows():
            g = by_day.get(q["date"])
            if g is None:
                continue
            c = g[g["lst"] == q["date"] + pd.Timedelta(hours=h)]
            if len(c) < 5:
                continue
            mid = (c["ask"] + c["bid"]) / 2
            if mid.isna().all() or mid.max() <= 0.02:
                continue                                  # market not trading yet
            pr = int_probs(z, q["pred"], q["mx"])
            mp = np.array([sum(p for t, p in pr.items() if _contains(lo, hi, t)) for lo, hi in zip(c["lo"], c["hi"])])
            a = int(q["actual"])
            win = np.array([_contains(lo, hi, a) for lo, hi in zip(c["lo"], c["hi"])])
            i, k = int(mp.argmax()), int(mid.values.argmax())
            ask = float(c["ask"].values[i]) if pd.notna(c["ask"].values[i]) else np.nan
            fee = math.ceil(7 * ask * (1 - ask)) / 100 if 0 < ask < 1 else 0.0
            out.append({"h": h, "date": q["date"], "model": bool(win[i]), "market": bool(win[k]),
                        "agree": i == k, "edge": float(mp[i]) - ask if pd.notna(ask) else np.nan,
                        "ask": ask, "pnl": (1.0 if win[i] else 0.0) - ask - fee if pd.notna(ask) else np.nan})
    R = pd.DataFrame(out)
    if R.empty:
        return {}
    trades = R[(R["edge"] >= EDGE) & (R["ask"] > 0.02) & (R["ask"] < 0.98)]
    dis = R[~R["agree"]]
    res = {
        "city": city, "generated": datetime.utcnow().strftime("%Y-%m-%d"),
        "days": int(R["date"].nunique()),
        "from": R["date"].min().strftime("%Y-%m-%d"), "to": R["date"].max().strftime("%Y-%m-%d"),
        "model_hit": round(float(R["model"].mean()), 3), "market_hit": round(float(R["market"].mean()), 3),
        "disagree_n": int(len(dis)),
        "disagree_model_right": round(float(dis["model"].mean()), 3) if len(dis) else None,
        "disagree_market_right": round(float(dis["market"].mean()), 3) if len(dis) else None,
        "trades": int(len(trades)),
        "pnl_per_contract": round(float(trades["pnl"].mean()), 3) if len(trades) else None,
        "edge_threshold": EDGE,
        "by_hour": [{"hour": int(h), "n": int(len(g)), "model_hit": round(float(g["model"].mean()), 3),
                     "market_hit": round(float(g["market"].mean()), 3)} for h, g in R.groupby("h")],
    }
    res["verdict"] = ("ahead" if res["model_hit"] > res["market_hit"] + 0.02 and (res["pnl_per_contract"] or 0) > 0
                      else "behind" if res["model_hit"] < res["market_hit"] - 0.02 else "level")
    _paths(city)["out"].write_text(json.dumps(res, indent=1))
    print(f"📈 [{city}] market test, {res['days']} days: model {res['model_hit']:.0%} vs market {res['market_hit']:.0%} "
          f"→ {res['verdict']}; {res['trades']} 'edge' trades, {res['pnl_per_contract']} per $1 contract")
    return res
