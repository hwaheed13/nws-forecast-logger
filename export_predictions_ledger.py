#!/usr/bin/env python3
"""
export_predictions_ledger.py — Export production ML predictions from Supabase
prediction_logs into a git-tracked CSV so real-world performance is auditable
from the repo alone.

Why this exists (2026-07-25 audit):
  The local snapshot logger died 2025-12-18. From the repo alone there was NO
  recoverable record of what the production model actually predicted for any
  later date (and none ever for LAX) — the "moat" was only ever a CV number.
  This ledger makes production performance measurable: one row per
  (city, target_date), appended nightly by the lightweight retrain workflow.

  On the last measurable local sample (NYC Oct–Dec 2025, 67 days), the ML
  night-before LOST to both NWS and AccuWeather day-before by ~0.18°F MAE.
  Whether that's still true post-v16 is exactly what this file answers —
  see production_report.py.

Usage:
    python export_predictions_ledger.py --city nyc
    python export_predictions_ledger.py --city lax
Requires SUPABASE_URL + SUPABASE_SERVICE_ROLE env vars.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import requests

from city_config import get_city_config

from nwslogger.data.truth import load_official_actuals
from nwslogger.score.settle import (
    find_kalshi_bucket_for_temp, score_bucket, snapshot_parity,
)

# Curated, stable column order. Anything Supabase doesn't have stays blank —
# never crash the export on schema drift.
LEDGER_COLS = [
    "city", "target_date", "is_canonical",
    "ml_f", "ml_bucket", "ml_confidence", "ml_version",
    "ml_f_canonical", "ml_bucket_canonical",
    "ml_result", "ml_result_canonical", "bucket_rank_hit",
    "ml_bucket_2", "ml_bucket_2_prob",
    "ml_actual_high", "nws_last", "accu_last",
    "created_at", "updated_at",
    # Added 2026-12: self-contained scoring (see build_ledger).
    "kalshi_buckets", "winning_bucket", "market_prob_at_prediction", "n_snapshots",
]


def _ts(r: dict) -> str:
    return str(r.get("timestamp") or r.get("updated_at") or r.get("created_at") or "")


def _snapshot(r: dict) -> dict:
    raw = r.get("kalshi_market_snapshot")
    if not raw:
        return {}
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def build_ledger(rows: list[dict], actuals: dict[str, float]) -> list[dict]:
    """Collapse prediction_logs snapshots into ONE scored row per target date.

    prediction_logs holds ~8 three-hourly rows per (date, lead). The old export
    kept an arbitrary one of them per (date, is_canonical) — Supabase returned
    them ordered by target_date only — so the ledger showed whichever sibling
    happened to sort last: usually one that scoring had not patched (NYC: 2
    scored days of ~210) and sometimes one with no canonical fields at all.

    Here every field is coalesced across the date's rows, and WIN/MISS is
    recomputed from the OFFICIAL actual so the ledger never depends on which
    row a scoring job happened to patch:
      latest     = newest same-day row that has a prediction
      canonical  = EARLIEST recorded canonical call (first-of-day; immutable)
      market     = the most complete Kalshi snapshot seen for the date
    """
    by_date: dict[str, list[dict]] = {}
    for r in rows:
        d = str(r.get("target_date") or "")[:10]
        # Skip bookkeeping sentinels (e.g. ensemble_weights rows at 9999-12-31).
        if d.startswith("20"):
            by_date.setdefault(d, []).append(r)

    out = []
    for d in sorted(by_date):
        grp = sorted(by_date[d], key=_ts)
        with_ml = [r for r in grp if r.get("ml_f") is not None]
        d0 = [r for r in with_ml if r.get("lead_used") == "today_for_today"]
        latest = (d0 or with_ml or grp)[-1]

        canon = next((r for r in grp if r.get("ml_f_canonical") is not None
                      and r.get("ml_bucket_canonical")), None)
        mkt = max((_snapshot(r) for r in grp), key=len, default={})

        row = {c: latest.get(c) for c in LEDGER_COLS}
        row.update({
            "target_date": d, "is_canonical": True, "n_snapshots": len(grp),
            "created_at": _ts(grp[0]), "updated_at": _ts(grp[-1]),
            "kalshi_buckets": "|".join(mkt.keys()),
        })
        for c in ("nws_last", "accu_last", "ml_bucket_2", "ml_bucket_2_prob"):
            if row.get(c) is None:
                row[c] = next((r.get(c) for r in reversed(grp) if r.get(c) is not None), None)

        canon_bucket = canon_f = None
        if canon:
            canon_f = canon.get("ml_f_canonical")
            canon_bucket = canon.get("ml_bucket_canonical")
            # Legacy canonical labels are raw 1°F model bins ("65-66" = high
            # 65). Normalise to the Kalshi bucket the center actually maps to.
            if mkt and canon_bucket not in mkt:
                mapped = find_kalshi_bucket_for_temp(float(canon_f), mkt)
                if mapped is None and snapshot_parity(mkt) is not None:
                    par = snapshot_parity(mkt)
                    lo = int((int(float(canon_f) + 0.5) - par) // 2 * 2 + par)
                    mapped = f"{lo}-{lo + 1}"
                canon_bucket = mapped or canon_bucket
            row["ml_f_canonical"], row["ml_bucket_canonical"] = canon_f, canon_bucket
            row["market_prob_at_prediction"] = canon.get("market_prob_at_prediction")

        actual = actuals.get(d)
        if actual is None and latest.get("ml_actual_high") is not None:
            actual = float(latest["ml_actual_high"])
        row["ml_actual_high"] = actual
        row["ml_result"] = row["ml_result_canonical"] = row["bucket_rank_hit"] = None
        row["winning_bucket"] = None
        if actual is not None:
            a_int = int(float(actual) + 0.5)
            if mkt:
                row["winning_bucket"] = find_kalshi_bucket_for_temp(a_int, mkt)
            if latest.get("ml_bucket"):
                win = score_bucket(latest["ml_bucket"], a_int, mkt,
                                   ml_center=latest.get("ml_f"))
                row["ml_result"] = "WIN" if win else "MISS"
                b2 = row.get("ml_bucket_2")
                row["bucket_rank_hit"] = 1 if win else (
                    2 if b2 and score_bucket(b2, a_int, mkt) else 0)
            if canon_bucket:
                cwin = score_bucket(canon_bucket, a_int, mkt,
                                    ml_center=float(canon_f) if canon_f is not None else None)
                row["ml_result_canonical"] = "WIN" if cwin else "MISS"
        out.append(row)
    return out


PAGE = 1000


def fetch_all_rows(city: str) -> list[dict]:
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE") or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        print("⚠️ Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE — cannot export ledger")
        return []
    rows: list[dict] = []
    offset = 0
    while True:
        resp = requests.get(
            f"{url}/rest/v1/prediction_logs"
            f"?city=eq.{city}&select=*&order=target_date.asc,timestamp.asc",
            headers={
                "apikey": key, "Authorization": f"Bearer {key}",
                "Range-Unit": "items", "Range": f"{offset}-{offset + PAGE - 1}",
            },
            timeout=30,
        )
        if resp.status_code not in (200, 206):
            print(f"⚠️ Supabase fetch failed ({resp.status_code}): {resp.text[:200]}")
            return rows
        batch = resp.json() or []
        rows.extend(batch)
        if len(batch) < PAGE:
            return rows
        offset += PAGE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="nyc", choices=["nyc", "lax"])
    args = ap.parse_args()

    cfg = get_city_config(args.city)
    out_path = Path(f"{cfg['model_prefix']}predictions_ledger.csv")

    rows = fetch_all_rows(args.city)
    if not rows:
        print(f"No rows exported for {args.city} — leaving {out_path} untouched")
        # Missing creds/network must not delete history already committed.
        return 0

    ledger = build_ledger(rows, load_official_actuals(cfg["nws_csv"]))
    if not ledger:
        print(f"No dated rows for {args.city} — leaving {out_path} untouched")
        return 0

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS, extrasaction="ignore")
        w.writeheader()
        for row in ledger:
            row["city"] = args.city
            w.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in LEDGER_COLS})

    n_scored = sum(1 for r in ledger if r.get("ml_result_canonical"))
    print(f"✅ Wrote {out_path}: {len(ledger)} dates ({n_scored} canonical-scored) "
          f"from {ledger[0]['target_date']} → {ledger[-1]['target_date']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
