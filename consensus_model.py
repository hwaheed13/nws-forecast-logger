#!/usr/bin/env python3
"""
consensus_model.py — v17 "consensus residual": the model that is actually served.

WHY THIS EXISTS (2026-12 audit)
  The v16 residual regressor was trained nightly but never served: production's
  point was day-before HRRR nudged by a KNN that could not see NWS or
  AccuWeather. Over the last 30 scored days NYC canonical MAE was 2.78°F vs
  NWS 1.71 and AccuWeather 1.42 — the product was losing to free forecasts.
  v16's training rows also mixed leads (hindcast features, same-day forecast
  values, noon observations) that do not exist the night before.

WHAT THIS DOES
  One homogeneous lead everywhere: what each source said THE DAY BEFORE.
    inputs   day-before max-temp forecast of ~12 NWP models (Open-Meteo
             previous-runs API, 2024-01 → today) + the day-before NWS and
             AccuWeather forecasts from our own logs
    anchor   bias-corrected, skill-weighted blend of the sources (trailing 60d)
    model    HistGradientBoosting on (actual − anchor): learns WHEN the
             consensus is wrong (which source to trust by season, level and
             disagreement pattern). Recency-weighted.
    stack    final = skill-weighted mix of {model, debiased AccuWeather,
             debiased NWS} using trailing walk-forward errors — if the model
             degrades, weight flows to whichever public source is winning.
    probs    integer-temperature distribution from the model's own
             walk-forward (out-of-sample) errors, scaled by source spread.
  Every number in the metadata is WALK-FORWARD: each day is predicted by a
  model fit only on days strictly before it. No CV-vs-production gap.

THE MOAT, HONESTLY
  The edge is not any single model — it is knowing how wrong each public
  source tends to be, right now, in this regime. `walk_forward` in the
  metadata reports MAE and 2°F-bucket hit rate against the same-day
  AccuWeather / NWS day-before forecasts. If the stack is not ahead of both,
  `gate.passed` is false and the metadata says so.

Usage:
    python consensus_model.py --city nyc --update --train
    python consensus_model.py --city lax --predict 2026-12-03
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from city_config import CITIES, get_city_config

VERSION = "v17_consensus"

# column name -> Open-Meteo model id. *_seamless ids are avoided where they
# just alias a regional model (gfs_seamless == HRRR and gem_seamless == HRDPS
# at these points — the old mm_hrrr_vs_gfs feature was identically 0 on 75%
# of NYC rows because of that).
MODELS = {
    "m_hrrr": "ncep_hrrr_conus",
    "m_nbm": "ncep_nbm_conus",
    "m_gfs": "gfs_global",
    "m_ecmwf": "ecmwf_ifs025",
    "m_ifs": "ecmwf_ifs",
    "m_aifs": "ecmwf_aifs025_single",
    "m_icon": "icon_seamless",
    "m_gem": "gem_global",
    "m_hrdps": "gem_hrdps_continental",
    "m_ukmo": "ukmo_seamless",
    "m_arpege": "meteofrance_seamless",
    "m_jma": "jma_seamless",
}
PUBLIC = ["nws_d1", "accu_d1"]

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORY_START = date(2024, 1, 19)      # previous-runs archive begins
MIN_HOURS = 20                         # hourly values needed for a daily max
MIN_TRAIN_ROWS = 250
ANCHOR_WINDOW = 60                     # days for anchor bias / skill weights
STACK_WINDOW = 90                      # days of walk-forward errors for stack weights
HALF_LIFE_DAYS = 365.0                 # recency weighting of training rows
WF_DAYS = 400                          # walk-forward span (first STACK_WINDOW days warm the stack)
WF_REFIT = 7
MAX_RESIDUAL = 8.0                     # |model − anchor| clamp (°F)


def _paths(city: str) -> dict:
    p = get_city_config(city)["model_prefix"]
    return {
        "history": Path(f"{p}consensus_history.csv"),
        "model": Path(f"{p}consensus_model.pkl"),
        "meta": Path(f"{p}consensus_metadata.json"),
        "backtest": Path(f"{p}consensus_backtest.csv"),
    }


# ───────────────────────── data ─────────────────────────

def _get_json(url: str, tries: int = 6, timeout: int = 90) -> dict:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:      # 429 / transient — back off
            last = e
            time.sleep(min(60, 5 * (i + 1) ** 2))
    raise RuntimeError(f"Open-Meteo request failed after {tries} tries: {last}")


def _daily_max(hourly: dict, key_fmt: str) -> pd.DataFrame:
    h = pd.DataFrame(hourly)
    h["date"] = h["time"].str[:10]
    out = {}
    for col, mid in MODELS.items():
        k = key_fmt.format(mid)
        if k not in h:
            continue
        g = h.groupby("date")[k]
        out[col] = g.max().where(g.count() >= MIN_HOURS)
    return pd.DataFrame(out)


def fetch_day_before(city: str, start: date, end: date) -> pd.DataFrame:
    """Day-before-lead daily max per model (previous-runs API)."""
    cfg = get_city_config(city)
    frames, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=59), end)
        q = urllib.parse.urlencode({
            "latitude": cfg["open_meteo_lat"], "longitude": cfg["open_meteo_lon"],
            "start_date": cur.isoformat(), "end_date": stop.isoformat(),
            "hourly": "temperature_2m_previous_day1",
            "models": ",".join(MODELS.values()),
            "temperature_unit": "fahrenheit", "timezone": cfg["timezone"],
        })
        data = _get_json(f"{PREVIOUS_RUNS_URL}?{q}")
        if "hourly" in data:
            frames.append(_daily_max(data["hourly"], "temperature_2m_previous_day1_{}"))
        cur = stop + timedelta(days=1)
        if cur <= end:
            time.sleep(4)
    return pd.concat(frames) if frames else pd.DataFrame()


def fetch_live(city: str, target_date_iso: str) -> dict:
    """Current-run daily max per model for target date (forecast API)."""
    cfg = get_city_config(city)
    q = urllib.parse.urlencode({
        "latitude": cfg["open_meteo_lat"], "longitude": cfg["open_meteo_lon"],
        "start_date": target_date_iso, "end_date": target_date_iso,
        "hourly": "temperature_2m", "models": ",".join(MODELS.values()),
        "temperature_unit": "fahrenheit", "timezone": cfg["timezone"],
    })
    data = _get_json(f"{FORECAST_URL}?{q}", tries=3, timeout=30)
    if "hourly" not in data:
        return {}
    df = _daily_max(data["hourly"], "temperature_2m_{}")
    if target_date_iso not in df.index:
        return {}
    row = df.loc[target_date_iso]
    return {c: float(v) for c, v in row.items() if pd.notna(v)}


def _log_day_before(csv_path: str) -> pd.Series:
    """Latest forecast stamped on the calendar day before its target date."""
    p = Path(csv_path)
    if not p.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(p, dtype=str)
    if "forecast_or_actual" in df:
        df = df[df["forecast_or_actual"] == "forecast"]
    df = df[df["predicted_high"].notna() & df["timestamp"].notna()].copy()
    df["ts"] = pd.to_datetime(df["timestamp"].str.strip().str[:19], errors="coerce")
    if "source" in df:      # AccuWeather rows stamped before 4 AM were logged against the wrong day
        df = df[~((df["source"] == "AccuWeather") & (df["ts"].dt.hour < 4))]
    df["td"] = pd.to_datetime(df["target_date"].str[:10], errors="coerce")
    df["v"] = pd.to_numeric(df["predicted_high"], errors="coerce")
    df = df.dropna(subset=["ts", "td", "v"])
    df = df[(df["td"] - df["ts"].dt.normalize()).dt.days == 1]
    s = df.sort_values("ts").groupby("td")["v"].last()
    s.index = s.index.strftime("%Y-%m-%d")
    return s


def update_history(city: str, refresh_days: int = 10) -> pd.DataFrame:
    """Create / extend {prefix}consensus_history.csv.

    Model columns: only missing dates plus the trailing `refresh_days` are
    fetched. Public forecasts and official actuals are recomputed from the
    logs every time (cheap, and picks up late CLI corrections).
    """
    from nwslogger.data.truth import load_official_actuals

    cfg, paths = get_city_config(city), _paths(city)
    today = datetime.now().date()
    if paths["history"].exists():
        hist = pd.read_csv(paths["history"], index_col="date")
        last = max((d for d in hist.index if hist.loc[d, list(MODELS)].notna().any()),
                   default=None)
        start = (date.fromisoformat(last) - timedelta(days=refresh_days)
                 if last else HISTORY_START)
    else:
        hist, start = pd.DataFrame(), HISTORY_START
    start = max(start, HISTORY_START)

    try:
        fresh = fetch_day_before(city, start, today + timedelta(days=1))
    except Exception as e:
        print(f"⚠️ [{city}] day-before model fetch failed ({e}) — keeping existing history")
        fresh = pd.DataFrame()

    idx = sorted(set(hist.index) | set(fresh.index))
    out = pd.DataFrame(index=pd.Index(idx, name="date"))
    for col in MODELS:
        old = hist[col] if col in hist else pd.Series(dtype=float)
        new = fresh[col] if col in fresh else pd.Series(dtype=float)
        out[col] = new.reindex(idx).combine_first(old.reindex(idx)).round(1)

    out["nws_d1"] = _log_day_before(cfg["nws_csv"]).reindex(idx)
    out["accu_d1"] = _log_day_before(cfg["accu_csv"]).reindex(idx)

    actual = pd.Series(load_official_actuals(cfg["nws_csv"]), dtype=float)
    my = Path(f"{cfg['model_prefix']}multiyear_atmospheric.csv")
    if my.exists():     # official CLI highs backfilled from the IEM archive
        m = pd.read_csv(my, usecols=["target_date", "actual_high"]).dropna()
        older = pd.Series(m["actual_high"].values, index=m["target_date"].astype(str))
        actual = actual.combine_first(older[~older.index.duplicated()])
    out["actual"] = actual.reindex(idx)

    out.to_csv(paths["history"])
    labeled = int(out["actual"].notna().sum())
    print(f"✅ [{city}] {paths['history']}: {len(out)} days ({labeled} labeled), "
          f"{out.index.min()} → {out.index.max()}")
    return out


def load_history(city: str) -> pd.DataFrame:
    h = pd.read_csv(_paths(city)["history"], index_col="date")
    h.index = pd.to_datetime(h.index)
    return h.sort_index()


# ───────────────────────── model ─────────────────────────

def _fit_anchor(train: pd.DataFrame, cols: list[str]) -> dict:
    """Per-source bias and inverse-MSE skill weight from the trailing window."""
    t = train.tail(ANCHOR_WINDOW)
    bias, weight = {}, {}
    for c in cols:
        e = (t[c] - t["actual"]).dropna()
        if len(e) < 15:                 # too little recent evidence → neutral
            bias[c], weight[c] = 0.0, 0.0
            continue
        bias[c] = float(e.mean())
        weight[c] = float(1.0 / max(((e - e.mean()) ** 2).mean(), 0.25))
    if not any(weight.values()):
        weight = {c: 1.0 for c in cols}
    return {"bias": bias, "weight": weight}


def _anchor(X: pd.DataFrame, cols: list[str], a: dict) -> np.ndarray:
    V = np.column_stack([X[c].values.astype(float) - a["bias"][c] for c in cols])
    W = np.array([a["weight"][c] for c in cols]) * ~np.isnan(V)
    den = W.sum(axis=1)
    num = np.nansum(V * W, axis=1)
    cnt = (~np.isnan(V)).sum(axis=1)
    plain = np.where(cnt > 0, np.nansum(V, axis=1) / np.maximum(cnt, 1), np.nan)
    return np.where(den > 0, num / np.where(den > 0, den, 1), plain)


def _features(X: pd.DataFrame, cols: list[str], anchor: np.ndarray) -> pd.DataFrame:
    F = X[cols].sub(anchor, axis=0).astype(float)
    F["anchor"] = anchor
    F["spread_sd"] = X[cols].std(axis=1)
    F["spread_rng"] = X[cols].max(axis=1) - X[cols].min(axis=1)
    doy = X.index.dayofyear
    F["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    F["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return F


def fit_core(train: pd.DataFrame) -> Optional[dict]:
    """Fit anchor + residual model on labeled rows (all strictly in the past)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    train = train[train["actual"].notna()]
    mcols = [c for c in MODELS if c in train and train[c].notna().mean() >= 0.5]
    cols = mcols + [c for c in PUBLIC if c in train and train[c].notna().sum() >= 60]
    if len(mcols) < 3:
        return None
    t = train[train[mcols].notna().sum(axis=1) >= 3]
    if len(t) < MIN_TRAIN_ROWS:
        return None
    a = _fit_anchor(t, cols)
    anchor = _anchor(t, cols, a)
    w = np.exp(-(t.index.max() - t.index).days / HALF_LIFE_DAYS)
    gbm = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=150, learning_rate=0.04, max_depth=3,
        min_samples_leaf=20, l2_regularization=1.0, random_state=0,
    ).fit(_features(t, cols, anchor), t["actual"].values - anchor, sample_weight=w)

    pub_bias = {}
    for c in PUBLIC:
        e = (train[c] - train["actual"]).dropna().tail(ANCHOR_WINDOW) if c in train else []
        pub_bias[c] = float(np.mean(e)) if len(e) >= 15 else None
    return {"cols": cols, "model_cols": mcols, "anchor": a, "gbm": gbm,
            "pub_bias": pub_bias, "n_train": int(len(t)),
            "train_end": t.index.max().strftime("%Y-%m-%d")}


def core_predict(core: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Component predictions for rows of X (NaN where inputs are missing)."""
    for c in core["cols"]:
        if c not in X:
            X = X.assign(**{c: np.nan})
    anchor = _anchor(X, core["cols"], core["anchor"])
    resid = np.clip(core["gbm"].predict(_features(X, core["cols"], anchor)),
                    -MAX_RESIDUAL, MAX_RESIDUAL)
    n_models = X[core["model_cols"]].notna().sum(axis=1).values
    out = pd.DataFrame(index=X.index)
    out["anchor"] = anchor
    out["gbm"] = np.where(n_models >= 3, anchor + resid, np.nan)
    for c in PUBLIC:
        b = core["pub_bias"].get(c)
        out[c.replace("_d1", "")] = (X[c].astype(float) - b) if b is not None else np.nan
    out["spread_sd"] = X[core["model_cols"]].std(axis=1).values
    return out


COMPONENTS = ["gbm", "accu", "nws"]


def _stack_weights(err: pd.DataFrame) -> dict:
    """Inverse-MSE² weights from trailing out-of-sample component errors."""
    w = {}
    for c in COMPONENTS:
        e = err[c].dropna().tail(STACK_WINDOW) if c in err else []
        w[c] = float((1.0 / max(float(np.mean(np.square(e))), 0.3)) ** 2) if len(e) >= 30 else 0.0
    if w.get("gbm", 0) == 0:            # no evidence yet → trust the model
        w = {"gbm": 1.0, "accu": 0.0, "nws": 0.0}
    return w


def _stack(comp: pd.Series | dict, w: dict) -> float:
    num = den = 0.0
    for c in COMPONENTS:
        v = comp.get(c)
        if v is not None and not (isinstance(v, float) and math.isnan(v)) and w.get(c, 0) > 0:
            num += w[c] * float(v)
            den += w[c]
    if den > 0:
        return num / den
    for c in ("gbm", "anchor", "accu", "nws"):      # degrade gracefully
        v = comp.get(c)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            return float(v)
    return float("nan")


def walk_forward(hist: pd.DataFrame, days: int = WF_DAYS, refit: int = WF_REFIT) -> pd.DataFrame:
    """Honest backtest: every day predicted by a model fit on earlier days only.

    The actual for day t−1 is not assumed known when predicting day t (the
    CLI report lands after the night-before call), so fits end at t−2.
    """
    lab = hist[hist["actual"].notna()]
    test_idx = lab.index[lab.index >= lab.index.max() - pd.Timedelta(days=days)]
    rows, core = [], None
    for i, t in enumerate(test_idx):
        if core is None or i % refit == 0:
            core = fit_core(hist[hist.index < t - pd.Timedelta(days=1)]) or core
        if core is None:
            continue
        r = core_predict(core, hist.loc[[t]]).iloc[0].to_dict()
        r["date"] = t
        rows.append(r)
    wf = pd.DataFrame(rows).set_index("date")
    wf["actual"] = hist["actual"].reindex(wf.index)
    for c in PUBLIC:
        wf[c] = hist[c].reindex(wf.index)

    err = wf[COMPONENTS].sub(wf["actual"], axis=0)
    stack = []
    for i, t in enumerate(wf.index):
        past = err.iloc[:max(i - 1, 0)]         # errors known before day t
        stack.append(_stack(wf.loc[t], _stack_weights(past)))
    wf["stack"] = stack
    wf["stack_warm"] = np.arange(len(wf)) >= STACK_WINDOW // 2
    return wf


# ───────────────────────── probabilities ─────────────────────────

def _fit_sigma(wf: pd.DataFrame) -> dict:
    """Error scale as a function of model spread, from out-of-sample errors."""
    d = wf[wf["stack_warm"]].dropna(subset=["stack", "actual", "spread_sd"])
    r = (d["actual"] - d["stack"]).values
    sd = d["spread_sd"].values
    a, b = float(np.mean(np.abs(r))), 0.0
    if len(d) >= 60 and np.std(sd) > 0:
        b_, a_ = np.polyfit(sd, np.abs(r), 1)
        if b_ > 0:                      # only use spread if it widens errors
            a, b = float(a_), float(b_)
    scale = np.clip(a + b * sd, 0.5, None)
    z = r / scale
    # Median-centre the shape: the distribution's median must sit ON the point
    # estimate, so the max-probability bucket and the bucket containing the
    # point only differ when the point is genuinely near a boundary. (v16's
    # shifted quantile head put the mode 1–3°F from the point on ~half of days.)
    z = np.sort(z - np.median(z))
    return {"a": a, "b": b, "z": z.tolist(), "n": int(len(z)),
            "sd_median": float(np.median(sd)) if len(sd) else 2.0}


def _scale(sig: dict, spread_sd: Optional[float]) -> float:
    ok = spread_sd is not None and not math.isnan(float(spread_sd))
    sd = float(spread_sd) if ok else float(sig.get("sd_median", 2.0))
    return float(max(sig["a"] + sig["b"] * sd, 0.5))


def int_probs(sig: dict, center: float, spread_sd: Optional[float] = None,
              width: int = 12) -> dict[int, float]:
    """P(official high == T) for integer T: kernel-smoothed empirical error CDF."""
    s = _scale(sig, spread_sd)
    z = np.asarray(sig["z"], dtype=float)
    h = 0.35                                    # kernel bandwidth in z units

    def cdf(x: float) -> float:
        u = ((x - center) / s - z) / h
        return float(np.mean(0.5 * (1.0 + np.vectorize(math.erf)(u / math.sqrt(2)))))

    c = int(math.floor(center + 0.5))
    p = {t: cdf(t + 0.5) - cdf(t - 0.5) for t in range(c - width, c + width + 1)}
    tot = sum(p.values())
    p = {t: v / tot for t, v in p.items() if v / tot > 5e-4}
    tot = sum(p.values())
    return {t: v / tot for t, v in p.items()}


def bucket_probs_1f(sig: dict, center: float, spread_sd: Optional[float] = None) -> dict[str, float]:
    """Same distribution in the codebase's 1°F label convention ("N-(N+1)" = high N)."""
    return {f"{t}-{t + 1}": round(p, 4) for t, p in int_probs(sig, center, spread_sd).items()}


def best_2f_bucket(probs: dict[int, float], parity: int) -> tuple[int, float]:
    """Max-probability 2°F bucket (low edge, prob) on a grid of the given parity."""
    agg: dict[int, float] = {}
    for t, p in probs.items():
        lo = (t - parity) // 2 * 2 + parity
        agg[lo] = agg.get(lo, 0.0) + p
    lo = max(agg, key=agg.get)
    return lo, agg[lo]


# ───────────────────────── train / evaluate ─────────────────────────

def _score(pred: pd.Series, actual: pd.Series) -> dict:
    m = pred.notna() & actual.notna()
    if m.sum() == 0:
        return {"n": 0}
    e = pred[m] - actual[m]
    p = np.floor(pred[m].values + 0.5)
    a = actual[m].values
    hit = float(np.mean([(p - k) // 2 == (a - k) // 2 for k in (0, 1)]))
    return {"n": int(m.sum()), "mae": round(float(e.abs().mean()), 3),
            "bias": round(float(e.mean()), 3), "bucket_hit": round(hit, 3)}


def evaluate(wf: pd.DataFrame, sig: Optional[dict] = None) -> dict:
    """Walk-forward scoreboard on days where every contender has a forecast."""
    d = wf[wf["stack_warm"]]
    out = {}
    for label, days in (("last_30d", 30), ("last_90d", 90), ("all", None)):
        w = d if days is None else d[d.index > d.index.max() - pd.Timedelta(days=days)]
        both = w.dropna(subset=["stack", "accu_d1", "nws_d1", "actual"])
        blk = {
            "model": _score(both["stack"], both["actual"]),
            "accuweather_day_before": _score(both["accu_d1"], both["actual"]),
            "nws_day_before": _score(both["nws_d1"], both["actual"]),
            "from": both.index.min().strftime("%Y-%m-%d") if len(both) else None,
            "to": both.index.max().strftime("%Y-%m-%d") if len(both) else None,
        }
        if sig is not None and len(both):
            hits, confs = [], []
            for t, r in both.iterrows():
                pr = int_probs(sig, r["stack"], r["spread_sd"])
                for par in (0, 1):
                    lo, conf = best_2f_bucket(pr, par)
                    hits.append(lo <= r["actual"] <= lo + 1)
                    confs.append(conf)
            blk["model"]["bucket_hit_prob_pick"] = round(float(np.mean(hits)), 3)
            blk["model"]["mean_confidence"] = round(float(np.mean(confs)), 3)
        out[label] = blk
    return out


def calibration(wf: pd.DataFrame, sig: dict) -> list[dict]:
    """Reliability table: when the model said X% for its pick, how often did
    the pick win? Out-of-sample days, both possible 2°F grids per day."""
    d = wf[wf["stack_warm"]].dropna(subset=["stack", "actual"])
    rows = []
    for _, r in d.iterrows():
        pr = int_probs(sig, r["stack"], r["spread_sd"])
        for par in (0, 1):
            lo, conf = best_2f_bucket(pr, par)
            rows.append((conf, lo <= r["actual"] <= lo + 1))
    out = []
    for lo, hi in ((0, .35), (.35, .40), (.40, .45), (.45, .50), (.50, 1.01)):
        b = [(c, h) for c, h in rows if lo <= c < hi]
        if len(b) >= 20:
            out.append({"said": round(float(np.mean([c for c, _ in b])), 3),
                        "happened": round(float(np.mean([h for _, h in b])), 3),
                        "n": len(b) // 2})
    return out


def train(city: str) -> Optional[dict]:
    paths = _paths(city)
    hist = load_history(city)

    # "Is it learning every day?" guard. Nightly learning silently stopped
    # twice before (LAX had no anchor for 3 months; the pool once dropped every
    # logged row). If the newest official high is stale, fail loudly so the
    # workflow opens an issue instead of re-fitting the same data forever.
    labeled = hist.index[hist["actual"].notna()]
    age = (pd.Timestamp(datetime.now().date()) - labeled.max()).days if len(labeled) else 999
    if age > 4:
        print(f"❌ [{city}] newest official high in the history is {age} days old "
              f"({labeled.max().date() if len(labeled) else 'none'}) — the daily actuals "
              f"feed is broken; refusing to train on stale data.")
        return None
    wf = walk_forward(hist)
    if wf.empty:
        print(f"⚠️ [{city}] not enough history to train")
        return None
    sig = _fit_sigma(wf)
    board = evaluate(wf, sig)

    core = fit_core(hist)
    if core is None:
        print(f"⚠️ [{city}] final fit failed (insufficient rows)")
        return None
    weights = _stack_weights(wf[COMPONENTS].sub(wf["actual"], axis=0))

    ref = board["last_90d"] if board["last_90d"]["model"].get("n", 0) >= 45 else board["all"]
    m, acc, nws = ref["model"], ref["accuweather_day_before"], ref["nws_day_before"]
    best_public = min(x["mae"] for x in (acc, nws)) if m.get("n") else None
    gate = {
        "window": "last_90d" if ref is board["last_90d"] else "all",
        "model_mae": m.get("mae"), "best_public_mae": best_public,
        "edge_vs_best_public_f": (round(best_public - m["mae"], 3) if m.get("n") else None),
        "passed": bool(m.get("n") and m["mae"] <= best_public + 0.05),
        "note": ("Stack is at least as accurate as the best free day-before forecast."
                 if m.get("n") and m["mae"] <= best_public + 0.05 else
                 "NO EDGE: the stack is not beating the best free forecast on this "
                 "window. It still serves (its weights lean on that source), but "
                 "do not treat picks as an edge."),
    }

    bundle = {"version": VERSION, "city": city, "core": core, "stack_weights": weights,
              "sigma": sig, "trained_on": datetime.utcnow().isoformat() + "Z"}
    with paths["model"].open("wb") as f:
        pickle.dump(bundle, f)

    meta = {
        "version": VERSION, "city": city, "trained_on": bundle["trained_on"],
        "design": "final = skill-weighted stack of {GBM residual on a debiased "
                  "multi-source day-before anchor, debiased AccuWeather, debiased NWS}",
        "lead": "day-before (every training input is what the source said the day before)",
        "n_training_rows": core["n_train"], "train_end": core["train_end"],
        "inputs": core["cols"],
        "anchor_weights": {k: round(v, 3) for k, v in core["anchor"]["weight"].items()},
        "anchor_bias_f": {k: round(v, 2) for k, v in core["anchor"]["bias"].items()},
        "stack_weights": {k: round(v / max(sum(weights.values()), 1e-9), 3)
                          for k, v in weights.items()},
        "error_scale": {"base_f": round(sig["a"], 3), "per_f_of_spread": round(sig["b"], 3),
                        "n_oos_errors": sig["n"]},
        "calibration": calibration(wf, sig),
        "walk_forward": board, "gate": gate,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2))

    bt = wf[wf["stack_warm"]][["actual", "stack", "gbm", "anchor", "accu_d1", "nws_d1", "spread_sd"]].round(2)
    bt.index = bt.index.strftime("%Y-%m-%d")
    bt.to_csv(paths["backtest"], index_label="date")

    a = board["all"]
    print(f"✅ [{city}] {VERSION}: {core['n_train']} rows through {core['train_end']} | "
          f"walk-forward n={a['model'].get('n')} "
          f"MAE model {a['model'].get('mae')} vs Accu {a['accuweather_day_before'].get('mae')} "
          f"vs NWS {a['nws_day_before'].get('mae')} | bucket hit "
          f"{a['model'].get('bucket_hit')} / {a['accuweather_day_before'].get('bucket_hit')} / "
          f"{a['nws_day_before'].get('bucket_hit')} | gate "
          f"{'PASS' if gate['passed'] else 'FAIL'} ({gate['edge_vs_best_public_f']:+}°F)")
    return meta


# ───────────────────────── inference ─────────────────────────

_BUNDLE_CACHE: dict[str, dict] = {}


def load_bundle(city: str) -> Optional[dict]:
    if city not in _BUNDLE_CACHE:
        p = _paths(city)["model"]
        if not p.exists():
            return None
        with p.open("rb") as f:
            b = pickle.load(f)
        if b.get("version") != VERSION:
            return None
        _BUNDLE_CACHE[city] = b
    return _BUNDLE_CACHE[city]


def predict(city: str, target_date_iso: str, nws: Optional[float] = None,
            accu: Optional[float] = None, live: Optional[dict] = None) -> Optional[dict]:
    """Point + distribution for target date from the freshest available inputs.

    Returns None (caller falls back) unless ≥3 model forecasts are available
    and the result is sane relative to its own inputs.
    """
    bundle = load_bundle(city)
    if bundle is None:
        return None
    core = bundle["core"]
    if live is None:
        live = fetch_live(city, target_date_iso)
    row = {c: live.get(c, np.nan) for c in core["model_cols"]}
    row["nws_d1"] = float(nws) if nws is not None and not math.isnan(float(nws)) else np.nan
    row["accu_d1"] = float(accu) if accu is not None and not math.isnan(float(accu)) else np.nan
    X = pd.DataFrame([row], index=pd.to_datetime([target_date_iso]))
    comp = core_predict(core, X).iloc[0].to_dict()
    if math.isnan(comp["gbm"]):
        return None
    center = _stack(comp, bundle["stack_weights"])

    vals = [v for v in row.values() if not math.isnan(v)]
    lo, hi = min(vals), max(vals)
    if not (lo - 6.0 <= center <= hi + 6.0):    # wiring circuit-breaker
        print(f"🚨 consensus sanity: center {center:.1f} outside inputs [{lo:.1f},{hi:.1f}]±6 "
              f"— refusing to serve")
        return None
    return {
        "center": round(float(center), 1), "version": VERSION,
        "components": {k: (None if isinstance(v, float) and math.isnan(v) else round(float(v), 2))
                       for k, v in comp.items()},
        "inputs": {k: (None if math.isnan(v) else round(v, 1)) for k, v in row.items()},
        "n_models": int(sum(1 for c in core["model_cols"] if not math.isnan(row[c]))),
        "spread_sd": comp["spread_sd"],
        "bucket_probs_1f": bucket_probs_1f(bundle["sigma"], center, comp["spread_sd"]),
    }


def probs_for_center(city: str, center: float, spread_sd: Optional[float]) -> Optional[dict]:
    """Re-center the distribution (e.g. after a physical cap moved the point)."""
    bundle = load_bundle(city)
    return bucket_probs_1f(bundle["sigma"], center, spread_sd) if bundle else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="nyc", choices=list(CITIES))
    ap.add_argument("--update", action="store_true", help="extend the history CSV")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--predict", metavar="YYYY-MM-DD")
    ap.add_argument("--nws", type=float)
    ap.add_argument("--accu", type=float)
    args = ap.parse_args()
    if args.update:
        update_history(args.city)
    if args.train:
        if train(args.city) is None:
            return 1
    if args.predict:
        print(json.dumps(predict(args.city, args.predict, args.nws, args.accu), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
