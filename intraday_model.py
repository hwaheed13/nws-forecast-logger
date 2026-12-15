#!/usr/bin/env python3
"""
intraday_model.py — the same-day model: update the pick as real readings arrive.

WHY THIS EXISTS (2026-12)
  The day-before model (consensus_model.py) tops out near 40–50% bucket hits:
  that is the limit of day-ahead forecast skill. The large, honest gain is on
  the day itself, from the station's own hourly reports — which this project
  has ~3 years of. Before this module the same-day number was the day-before
  model re-run with fresher forecasts plus hand-written floors.

WHAT IT DOES
  For any hour of the target day it predicts the official high from:
    - the day-before call P (out-of-sample, from consensus_model's walk-forward)
    - the station's hourly METARs so far: precise temperature (T-group),
      running max, heating rate, dew point, wind, sky cover, hour of the max
    - the station's exact 6-hour maximum reports (remark group 1sTTT)
  Target = official high − max(P, observed max so far); the result is floored
  at the observed max (the official high cannot be lower than what the
  station already recorded).

  Probabilities come from the model's own walk-forward errors AT THAT HOUR, so
  the distribution tightens through the day exactly as fast as it earned.

HONESTY RULES
  - Days are local STANDARD time, as the NWS climate report defines them.
  - A 6-hour max report is used only when its whole window lies inside the
    target day (the first report after midnight spans the previous evening).
  - Every training row's P is out-of-sample. Metrics are walk-forward.
  - Same parser for history and live (IEM ASOS feed) — no train/serve skew.

Usage:
    python intraday_model.py --city nyc --update --train
    python intraday_model.py --city lax --predict 2026-12-02 --p 67.1
"""
from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from city_config import CITIES, get_city_config

VERSION = "v17_intraday"
# station id on IEM, fixed standard-time UTC offset (hours)
STATIONS = {"nyc": ("NYC", -5), "lax": ("LAX", -8)}
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
HISTORY_START = date(2024, 1, 19)
# Checkpoints (local standard hour). From 1 AM, not 5: the day-before model
# used to hold the page until 5 AM with no floor from what the station had
# already read, then hand over with a jump (Dec 11: 49–50 → 51–52 at 5:08 AM
# on no new information). One model now owns the whole day.
HOURS = list(range(1, 24))
FEATURES = ["h", "P", "sd", "mx", "mxhr", "has6", "now", "mx_P", "now_P", "r1", "r3",
            "drop", "mn", "dew", "wspd", "sky", "wsin", "wcos", "mxh", "s", "c",
            # the day-before hourly forecast curve vs what is actually happening
            "fc_now", "fc_rem", "fc_max", "fc_hmax", "fc_cloud_rem", "fc_sol_rem",
            "obs_fc", "rem_gain", "proj_mx",
            # the station's own running daily maximum (DSM), issued mid-afternoon
            "has_dsm", "dsm_max", "dsm_gap", "dsm_age", "dsm_mxh"]
# LAMP: the weather service's own station forecast, re-issued EVERY HOUR from
# the latest observations (IEM keeps every run back to 2024). The day-before
# curve above is a day old by morning; this is not. Walk-forward, 365 days:
#   LAX 1–9 AM  bucket hit +3.8 pts (95% +1.3 to +6.3), error −0.12°F
#   LAX after 10 AM, and NYC at every hour: no measurable change
# so it is used where it earned its place. (On 2026-12-12 it said 48° for New
# York from 1 AM on and was right — but across a year it is no better there
# than the model already was. One good day is not evidence.)
LAMP_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
LAMP_CITIES = {"lax"}
LAMP_LAG_H = 1          # a run stamped HH:00Z is on the wire by ~HH:35Z; usable from HH+1
LAMP_RAW = ["lav_rem", "lav_hmax", "lav_cld", "lav_age", "lav_trend"]
LAMP_FEATURES = ["lav_rem", "lav_day", "lav_P", "lav_gain", "lav_fc", "lav_hmax", "lav_cld", "lav_age", "lav_trend"]
LAMP_SKY = {"CL": 0, "FW": 1, "SC": 2, "BK": 3, "OV": 4}
# FIVE-MINUTE STATION FEED (2026-12-15). The official high is the highest
# 5-minute mean of the station's one-minute temperatures, rounded: that rule
# reproduces the climate report on 98% (NYC) / 99% (LAX) of complete days.
# Hourly METARs miss the peaks between reports, so the model was under-reading
# the running maximum all afternoon. NOAA publishes each station's 5-minute
# mean in real time with no account (MADIS "hfmetar", whole °C, ~3–10 min
# late). LAX is in it; Central Park is NOT. History is rebuilt from the IEM
# one-minute archive, converted the way the feed reports (checked against the
# real feed on 2026-12-13: 89% of readings identical, same daily maximum).
# Walk-forward, LAX: 1 PM 70% → 72%, 2 PM 69% → 76%, 3 PM 69% → 75%.
# With true one-minute data (needs a paid/tokened feed, e.g. Synoptic) the
# same test gives LAX 2 PM 85% and NYC 3 PM 84% — that is the upgrade path.
FEED_CITIES = {"lax"}
FEED_LAT_MIN = 5
MIN1_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py"
MADIS_URL = "https://madis-data.ncep.noaa.gov/madisPublic1/data/LDAD/hfmetar/netCDF"
FEED_RAW = ["p_mx", "p_now", "p_s30", "p_s60", "p_since", "p_nmax", "p_top60"]
FEED_FEATURES = FEED_RAW + ["p_mx_metar", "p_now_mx", "mx_metar"]
AFOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
# Hourly forecast curve = mean of these models' day-before runs. Walk-forward
# gain from adding it (NYC): 10 AM MAE 1.32 → 1.11, bucket hit 47% → 52%.
CURVE_MODELS = ["gfs_global", "ecmwf_ifs025", "ncep_hrrr_conus", "icon_seamless", "ncep_nbm_conus"]
CURVE_VARS = {"T": "temperature_2m", "C": "cloud_cover", "R": "shortwave_radiation"}
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SKY = {"CLR": 0, "SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV ": 4, "VV": 4}
HALF_LIFE_DAYS = 365.0
WF_DAYS = 365
WF_REFIT = 14
MIN_ROWS = 2000


def _paths(city: str) -> dict:
    p = get_city_config(city)["model_prefix"]
    return {"history": Path(f"{p}intraday_history.csv"), "model": Path(f"{p}intraday_model.pkl"),
            "meta": Path(f"{p}intraday_metadata.json"),
            "curve": Path(f"{p}forecast_curve.csv"),
            "dsm": Path(f"{p}dsm_history.csv"),
            "lamp": Path(f"{p}lamp_history.csv"),
            "feed": Path(f"{p}feed_history.csv"),
            "cons_bt": Path(f"{p}consensus_backtest.csv"), "cons_hist": Path(f"{p}consensus_history.csv")}


def lst_now(city: str) -> datetime:
    """Current time in the city's local STANDARD time (naive)."""
    return (datetime.now(timezone.utc) + timedelta(hours=STATIONS[city][1])).replace(tzinfo=None)


# ───────────────────────── observations ─────────────────────────

def _c10_to_f(sign: str, digits: str) -> float:
    return ((-1 if sign == "1" else 1) * int(digits) / 10.0) * 9 / 5 + 32


def parse_metar(metar) -> tuple[float, float]:
    """(precise temperature °F from the T-group, 6-hour max °F from 1sTTT)."""
    if not isinstance(metar, str) or " RMK " not in metar:
        return (np.nan, np.nan)
    rmk = " " + metar.split(" RMK ", 1)[1] + " "
    t = re.search(r"\sT([01])(\d{3})[01]\d{3}\s", rmk)
    m = re.search(r"\s1([01])(\d{3})\s", rmk)
    return (_c10_to_f(*t.groups()) if t else np.nan, _c10_to_f(*m.groups()) if m else np.nan)


def fetch_obs(city: str, start: date, end: date, tries: int = 5) -> pd.DataFrame:
    """Hourly + special METARs in local standard time from the IEM ASOS feed."""
    st, off = STATIONS[city]
    tz = f"Etc/GMT{'+' if off < 0 else '-'}{abs(off)}"       # POSIX sign convention
    q = [("station", st)] + [("data", v) for v in ("tmpf", "dwpf", "sknt", "drct", "skyc1", "metar")] + [
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
        ("tz", tz), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"),
        ("trace", "T"), ("report_type", 3), ("report_type", 4)]
    url = f"{IEM_URL}?{urllib.parse.urlencode(q)}"
    text, last = "", None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "forecast-logger"})
            with urllib.request.urlopen(req, timeout=180) as r:
                text = r.read().decode("utf-8", "replace")
            if text.startswith("station"):
                break
            last = text[:80]
        except Exception as e:                      # rate limit / transient
            last = e
        time.sleep(20 * (i + 1))
    if not text.startswith("station"):
        raise RuntimeError(f"IEM ASOS fetch failed for {st}: {last}")
    o = pd.read_csv(io.StringIO(text), na_values="M")
    o["t"] = pd.to_datetime(o["valid"])
    for c in ("tmpf", "dwpf", "sknt", "drct"):
        o[c] = pd.to_numeric(o[c], errors="coerce")
    parsed = o["metar"].map(parse_metar)
    o["tmpf"] = pd.Series([p[0] for p in parsed], index=o.index).fillna(o["tmpf"])
    o["mx6"] = [p[1] for p in parsed]
    o["sky"] = o["skyc1"].map(lambda v: SKY.get(str(v).strip(), np.nan))
    o = o.dropna(subset=["tmpf"]).drop_duplicates("t").sort_values("t")
    o["date"] = o["t"].dt.normalize()
    o["hr"] = o["t"].dt.hour + o["t"].dt.minute / 60.0
    return o[["t", "date", "hr", "tmpf", "dwpf", "sknt", "drct", "sky", "mx6"]]


DSM_RE = re.compile(r"CXUS\d\d K\w{3} (\d\d)(\d\d)(\d\d)\s+(?:DSM\w{3}\s+)?K\w{3} DS (?:(\d{4}) )?(\d\d)/(\d\d) (-?\d{1,3})(\d{4})/")


def parse_dsm(text: str, year: int, month: int, utc_offset: int) -> list[dict]:
    """Daily Summary Messages → [{date, issued (LST), max_f, max_hr}].

    "KNYC DS 1500 02/12 491459/" = as of 3 PM on 2 Dec the day's maximum is
    49°F, reached at 14:59. It is the station's OWN running maximum in whole
    °F — the same number the climate report will carry unless it warms again.
    Only intermediate messages (with a local time) are kept; the after-midnight
    final arrives too late to be a prediction input.
    """
    out = []
    for m in DSM_RE.finditer(text or ""):
        dd, hh, mi, ltime, sd, sm, mx, mxt = m.groups()
        if not ltime:
            continue
        try:
            issued = datetime(year, month, int(dd), int(hh), int(mi)) + timedelta(hours=utc_offset)
            summary = date(issued.year, int(sm), int(sd))
        except ValueError:
            continue
        if summary != issued.date():
            continue
        out.append({"date": pd.Timestamp(summary), "issued": issued, "max_f": float(mx),
                    "max_hr": int(mxt[:2]) + int(mxt[2:]) / 60.0})
    return out


def fetch_dsm(city: str, start: date, end: date, tries: int = 4) -> pd.DataFrame:
    """Intermediate DSMs from the IEM text-product archive (empty if the station has none)."""
    if not get_city_config(city).get("has_dsm"):
        return pd.DataFrame(columns=["date", "issued", "max_f", "max_hr"])
    st, off = STATIONS[city]
    rows, cur = [], start.replace(day=1)
    while cur <= end:
        nxt = (cur.replace(day=28) + timedelta(days=5)).replace(day=1)
        url = f"{AFOS_URL}?pil=DSM{st}&sdate={max(cur, start)}T00:00Z&edate={min(nxt, end + timedelta(days=2))}T00:00Z&limit=9999&fmt=text"
        text = ""
        for i in range(tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "forecast-logger"}), timeout=60) as r:
                    text = r.read().decode("utf-8", "replace")
                break
            except Exception:
                time.sleep(10 * (i + 1))
        rows += parse_dsm(text, cur.year, cur.month, off)
        cur = nxt
        if cur <= end:
            time.sleep(2)
    df = pd.DataFrame(rows, columns=["date", "issued", "max_f", "max_hr"])
    return df.drop_duplicates(["issued"]).sort_values("issued") if len(df) else df


def dsm_features(dsm: Optional[pd.DataFrame], h: float, mxhr: float) -> dict:
    nan = {"has_dsm": 0.0, "dsm_max": np.nan, "dsm_gap": np.nan, "dsm_age": np.nan, "dsm_mxh": np.nan}
    if dsm is None or not len(dsm):
        return nan
    hr = dsm["issued"].dt.hour + dsm["issued"].dt.minute / 60.0
    ok = dsm[hr <= h]
    if not len(ok):
        return nan
    last = ok.iloc[-1]
    ih = last["issued"].hour + last["issued"].minute / 60.0
    return {"has_dsm": 1.0, "dsm_max": float(last["max_f"]), "dsm_gap": float(last["max_f"]) - mxhr,
            "dsm_age": float(h - ih), "dsm_mxh": float(last["max_hr"])}


def _lst_tz(city: str) -> str:
    off = STATIONS[city][1]
    return f"Etc/GMT{'+' if off < 0 else '-'}{abs(off)}"       # POSIX sign convention


def fetch_curve(city: str, start: date, end: date, live: bool = False) -> pd.DataFrame:
    """Hourly forecast curve per day in local standard time: T0..T23 (°F),
    C0..C23 (cloud %), R0..R23 (W/m²), each the mean across CURVE_MODELS.
    History uses the day-before runs; live uses the current runs."""
    cfg = get_city_config(city)
    sfx = "" if live else "_previous_day1"
    frames, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=44), end)
        q = urllib.parse.urlencode({
            "latitude": cfg["open_meteo_lat"], "longitude": cfg["open_meteo_lon"],
            "start_date": cur.isoformat(), "end_date": stop.isoformat(),
            "hourly": ",".join(v + sfx for v in CURVE_VARS.values()),
            "models": ",".join(CURVE_MODELS), "temperature_unit": "fahrenheit",
            "timezone": _lst_tz(city),
        })
        url = f"{FORECAST_URL if live else PREVIOUS_RUNS_URL}?{q}"
        data, last = None, None
        for i in range(3 if live else 8):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}),
                                            timeout=30 if live else 120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except Exception as e:
                last = e
                time.sleep(3 if live else min(60, 10 * (i + 1)))
        if data is None or "hourly" not in data:
            raise RuntimeError(f"Open-Meteo curve fetch failed: {last or (data or {}).get('reason')}")
        h = pd.DataFrame(data["hourly"])
        t = pd.to_datetime(h["time"])
        out = pd.DataFrame({"date": t.dt.normalize(), "hr": t.dt.hour})
        for k, v in CURVE_VARS.items():
            cols = [c for c in h.columns if c.startswith(f"{v}{sfx}_")]
            out[k] = h[cols].mean(axis=1) if cols else np.nan
        frames.append(out)
        cur = stop + timedelta(days=1)
        if cur <= end:
            time.sleep(4)
    long = pd.concat(frames)
    wide = long.pivot_table(index="date", columns="hr", values=list(CURVE_VARS), aggfunc="mean")
    wide.columns = [f"{k}{int(hr)}" for k, hr in wide.columns]
    return wide.round(1)


def curve_features(row: Optional[pd.Series], h: float) -> dict:
    """What the day-before forecast expects for the rest of the day."""
    nan = {"fc_now": np.nan, "fc_rem": np.nan, "fc_max": np.nan, "fc_hmax": np.nan,
           "fc_cloud_rem": np.nan, "fc_sol_rem": np.nan}
    if row is None:
        return nan
    hh = int(h)
    T = pd.Series({k: row.get(f"T{k}", np.nan) for k in range(24)}, dtype=float)
    if T.notna().sum() < 20:
        return nan
    rem = T[T.index >= hh]
    C = [row.get(f"C{k}", np.nan) for k in range(hh, 24)]
    R = [row.get(f"R{k}", np.nan) for k in range(hh, 24)]
    return {"fc_now": float(T.get(hh, np.nan)), "fc_rem": float(rem.max()), "fc_max": float(T.max()),
            "fc_hmax": float(T.idxmax()), "fc_cloud_rem": float(np.nanmean(C)) if np.isfinite(C).any() else np.nan,
            "fc_sol_rem": float(np.nansum(R)) if np.isfinite(R).any() else np.nan}


AWC_URL = "https://aviationweather.gov/api/data/metar"


def fetch_awc(city: str, hours: int = 30) -> pd.DataFrame:
    """The same METARs from aviationweather.gov, which publishes each report
    within a minute or two. The IEM feed showed every HH:51 report about 18
    minutes late (first seen on the HH+1:09 run); on 2026-12-12 that left a
    wrong pick on the page for 17 minutes after the station had read 48°F."""
    st, off = STATIONS[city]
    url = f"{AWC_URL}?ids=K{st}&hours={hours}&format=json"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "forecast-logger"}), timeout=20) as r:
        data = json.loads(r.read().decode("utf-8") or "[]")
    rows = []
    for x in data:
        raw = x.get("rawOb") or ""
        t_prec, mx6 = parse_metar(raw)
        temp = t_prec if pd.notna(t_prec) else (x["temp"] * 9 / 5 + 32 if x.get("temp") is not None else np.nan)
        if pd.isna(temp) or not x.get("obsTime"):
            continue
        t = datetime.utcfromtimestamp(int(x["obsTime"])) + timedelta(hours=off)
        sky = re.search(r"\b(CLR|SKC|FEW|SCT|BKN|OVC|VV)\d*", raw.split(" RMK ")[0])
        wdir = x.get("wdir")
        rows.append({"t": pd.Timestamp(t).floor("min"), "tmpf": float(temp),
                     "dwpf": x["dewp"] * 9 / 5 + 32 if x.get("dewp") is not None else np.nan,
                     "sknt": float(x["wspd"]) if x.get("wspd") is not None else np.nan,
                     "drct": float(wdir) if isinstance(wdir, (int, float)) else np.nan,
                     "sky": SKY.get(sky.group(1), np.nan) if sky else np.nan, "mx6": mx6})
    o = pd.DataFrame(rows, columns=["t", "tmpf", "dwpf", "sknt", "drct", "sky", "mx6"])
    if len(o):
        o = o.drop_duplicates("t").sort_values("t")
        o["date"] = o["t"].dt.normalize()
        o["hr"] = o["t"].dt.hour + o["t"].dt.minute / 60.0
    return o


def fetch_live_obs(city: str, target: date) -> pd.DataFrame:
    """Every report available right now for the target day: the fast feed
    first, the archive feed as backup, merged. Raises only if both fail."""
    frames, errors = [], []
    for name, fn in (("awc", lambda: fetch_awc(city)),
                     ("iem", lambda: fetch_obs(city, target, target + timedelta(days=1), tries=2))):
        try:
            f = fn()
            if len(f):
                frames.append(f.assign(t=f["t"].dt.floor("min")))
        except Exception as e:
            errors.append(f"{name}: {e}")
    if not frames:
        raise RuntimeError("no live observations — " + "; ".join(errors))
    o = pd.concat(frames).drop_duplicates("t", keep="first").sort_values("t")
    o["date"] = o["t"].dt.normalize()
    o["hr"] = o["t"].dt.hour + o["t"].dt.minute / 60.0
    return o


def day_features(g: pd.DataFrame, h: float, P: float, sd: float, doy: int,
                 curve: Optional[pd.Series] = None, dsm: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """Features from one day's observations up to local-standard hour h."""
    a = g[g["hr"] <= h]
    if len(a) < max(1, int(h * 0.6)):              # too many missing reports
        return None
    last = a.iloc[-1]

    def at(hh: float) -> float:
        b = a[a["hr"] <= hh]
        return float(b["tmpf"].iloc[-1]) if len(b) else np.nan

    # A 6-hour max report covers the previous six hours: only use it when the
    # whole window is inside this day.
    six = a.loc[a["hr"] >= 6.0, "mx6"].max()
    mxhr = float(a["tmpf"].max())
    mx = max(mxhr, float(six)) if pd.notna(six) else mxhr
    dz = dsm_features(dsm, h, mxhr)
    if dz["has_dsm"]:
        mx = max(mx, dz["dsm_max"])                # official running max: a hard floor
    drct = last["drct"]
    fc = curve_features(curve, h)
    now_f = float(last["tmpf"])
    rem_gain = fc["fc_rem"] - fc["fc_now"]
    fc.update({"obs_fc": now_f - fc["fc_now"], "rem_gain": rem_gain,
               "proj_mx": max(now_f + rem_gain, mx) - max(P, mx) if pd.notna(rem_gain) else np.nan})
    return {
        **fc, **dz,
        "h": float(h), "P": float(P), "sd": float(sd) if pd.notna(sd) else np.nan,
        "mx": mx, "mxhr": mxhr, "has6": float(pd.notna(six)), "now": float(last["tmpf"]),
        "mx_P": mx - P, "now_P": float(last["tmpf"]) - P,
        "r1": float(last["tmpf"]) - at(h - 1), "r3": float(last["tmpf"]) - at(h - 3),
        "drop": mx - float(last["tmpf"]), "mn": float(a["tmpf"].min()),
        "dew": float(last["dwpf"]) if pd.notna(last["dwpf"]) else np.nan,
        "wspd": float(last["sknt"]) if pd.notna(last["sknt"]) else np.nan,
        "sky": float(last["sky"]) if pd.notna(last["sky"]) else np.nan,
        "wsin": math.sin(math.radians(drct)) if pd.notna(drct) else np.nan,
        "wcos": math.cos(math.radians(drct)) if pd.notna(drct) else np.nan,
        "mxh": float(a.loc[a["tmpf"].idxmax(), "hr"]),
        "s": math.sin(2 * math.pi * doy / 365.25), "c": math.cos(2 * math.pi * doy / 365.25),
    }


# ───────────────────────── history ─────────────────────────

def _day_table(city: str, seed_csv: Optional[str] = None) -> pd.DataFrame:
    """date → (P out-of-sample, spread, official high)."""
    paths = _paths(city)
    frames = []
    if seed_csv and Path(seed_csv).exists():       # long walk-forward, one-off backfill
        s = pd.read_csv(seed_csv, index_col=0, parse_dates=True)
        frames.append(pd.DataFrame({"P": s["stack"].fillna(s["gbm"]), "sd": s["spread_sd"], "actual": s["actual"]}))
    if paths["cons_bt"].exists():                  # nightly walk-forward
        b = pd.read_csv(paths["cons_bt"], index_col=0, parse_dates=True)
        frames.append(pd.DataFrame({"P": b["stack"], "sd": b["spread_sd"], "actual": b["actual"]}))
    if not frames:
        return pd.DataFrame(columns=["P", "sd", "actual"])
    t = pd.concat(frames)
    t = t[~t.index.duplicated(keep="last")].sort_index()
    if paths["cons_hist"].exists():                # freshest official highs
        h = pd.read_csv(paths["cons_hist"], index_col="date", parse_dates=True)
        t["actual"] = h["actual"].reindex(t.index).combine_first(t["actual"])
    return t.dropna(subset=["P", "actual"])


def _to_feed_units(f):
    """A °F value as the public feed reports it: whole °C, shown back in °F."""
    return np.floor((np.asarray(f, dtype=float) - 32.0) / 1.8 + 0.5) * 1.8 + 32.0


def fetch_minute_archive(city: str, start: date, end: date, tries: int = 4) -> pd.DataFrame:
    """One-minute temperatures (IEM archive, a day or two behind) → the 5-minute series the
    public feed would have shown: columns date, m (minute of the local standard day), f."""
    station, off = STATIONS[city]
    parts, a = [], pd.Timestamp(start) - pd.Timedelta(hours=off)
    stop = pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(hours=off)
    while a < stop:
        b = min(a + pd.Timedelta(days=31), stop)
        for k in range(tries):
            try:
                q = urllib.parse.urlencode({"station": station, "vars": "tmpf", "sample": "1min", "what": "download",
                                            "delim": "comma", "sts": a.strftime("%Y-%m-%dT%H:%MZ"), "ets": b.strftime("%Y-%m-%dT%H:%MZ")})
                with urllib.request.urlopen(f"{MIN1_URL}?{q}", timeout=240) as r:
                    text = r.read().decode("utf-8", "replace")
                if text.startswith("station"):
                    parts.append(pd.read_csv(io.StringIO(text), usecols=["valid(UTC)", "tmpf"]))
                    break
            except Exception:
                pass
            time.sleep(3 * (k + 1))
        else:
            raise RuntimeError(f"one-minute archive fetch failed for {a.date()}")
        a = b
    M = pd.concat(parts) if parts else pd.DataFrame(columns=["valid(UTC)", "tmpf"])
    M.columns = ["t", "f"]
    return minutes_to_feed(M, off)


def minutes_to_feed(M: pd.DataFrame, utc_offset: int) -> pd.DataFrame:
    """One-minute rows (t UTC, f °F) → 5-minute means on the :00/:05 marks, in feed units."""
    M = M.copy()
    M["f"] = pd.to_numeric(M["f"], errors="coerce")
    M["l"] = pd.to_datetime(M["t"]) + pd.Timedelta(hours=utc_offset)
    M = M.dropna(subset=["f", "l"])
    out = []
    for d, g in M.groupby(M["l"].dt.normalize()):
        a = np.full(1440, np.nan)
        a[(g["l"].dt.hour * 60 + g["l"].dt.minute).values] = g["f"].values
        r5 = pd.Series(a).rolling(5, min_periods=5).mean().values
        idx = np.arange(0, 1440, 5)
        ok = np.isfinite(r5[idx])
        out.append(pd.DataFrame({"date": d, "m": idx[ok], "f": _to_feed_units(r5[idx][ok])}))
    return pd.concat(out) if out else pd.DataFrame(columns=["date", "m", "f"])


def fetch_feed_live(city: str, target: date, tries: int = 2) -> pd.DataFrame:
    """Today's 5-minute readings from NOAA's public feed: columns date, m, f. Empty if unavailable."""
    import gzip
    from scipy.io import netcdf_file
    station, off = STATIONS[city]
    sid = "K" + station
    start = pd.Timestamp(target) - pd.Timedelta(hours=off)                 # local standard midnight, in UTC
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    rows, hr = [], start
    while hr <= min(now, start + pd.Timedelta(hours=23)):
        url = f"{MADIS_URL}/{hr:%Y%m%d_%H}00.gz"
        for k in range(tries):
            try:
                with urllib.request.urlopen(url, timeout=40) as r:
                    nc = netcdf_file(io.BytesIO(gzip.decompress(r.read())), "r", mmap=False)
                ids = np.array([b"".join(x).decode("ascii", "replace").strip("\x00 ") for x in nc.variables["stationId"][:]])
                m = ids == sid
                tk = nc.variables["temperature"][:].astype(float)[m]
                ts = nc.variables["observationTime"][:].astype(float)[m]
                rows += [(a, b) for a, b in zip(ts, tk) if 180.0 < b < 340.0]
                break
            except Exception:
                time.sleep(1 + k)
        hr += pd.Timedelta(hours=1)
    if not rows:
        return pd.DataFrame(columns=["date", "m", "f"])
    F = pd.DataFrame(rows, columns=["ts", "k"]).drop_duplicates("ts").sort_values("ts")
    loc = pd.to_datetime(F["ts"], unit="s") + pd.Timedelta(hours=off)
    F = pd.DataFrame({"date": loc.dt.normalize().values, "m": (loc.dt.hour * 60 + loc.dt.minute).values,
                      "f": np.round((F["k"].values - 273.15) * 1.8 + 32.0, 1)})
    return F[F["date"] == pd.Timestamp(target)]


def feed_features(g: Optional[pd.DataFrame], h: float, lat: int = FEED_LAT_MIN) -> dict:
    """What the 5-minute feed had shown by hour `h` (readings up to `lat` minutes earlier)."""
    out = {k: np.nan for k in FEED_RAW}
    if g is None or not len(g):
        return out
    e = h * 60.0 - lat
    x = g[g["m"] < e].sort_values("m")
    if len(x) < 6:
        return out
    v, mm = x["f"].values, x["m"].values
    mx = float(v.max())
    out.update(p_mx=mx, p_now=float(v[-1]),
               p_s30=float(v[-1] - v[-7]) if len(v) > 7 else np.nan,
               p_s60=float(v[-1] - v[-13]) if len(v) > 13 else np.nan,
               p_since=float(e - mm[int(np.argmax(v))]), p_nmax=float((v == mx).sum()),
               p_top60=float(np.mean(v[-12:] >= mx - 0.1)))
    return out


def apply_feed(f: dict) -> dict:
    """Fold the feed into a feature row. A feed reading of X (whole °C) means the 5-minute mean
    reached at least X − 0.9°F, so that becomes the floor alongside the hourly reports."""
    f["mx_metar"] = f["mx"]
    pm = f.get("p_mx", np.nan)
    if not pd.isna(pm):
        f["mx"] = float(max(f["mx"], pm - 0.9))
        f["mx_P"] = f["mx"] - f["P"]
    f["p_mx_metar"] = pm - f["mx_metar"]
    f["p_now_mx"] = f.get("p_now", np.nan) - pm
    return f


def update_feed(city: str, start: date, end: date) -> pd.DataFrame:
    """Create / extend {prefix}feed_history.csv (one row per day × hour, as it stood at that hour)."""
    path = _paths(city)["feed"]
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()
    try:
        F = fetch_minute_archive(city, start, end)
    except Exception as e:
        print(f"⚠️ [{city}] one-minute archive fetch failed ({e}) — keeping the existing feed history")
        return old
    rows = []
    for d, g in F.groupby("date"):
        for h in HOURS:
            r = feed_features(g, h)
            if not pd.isna(r["p_mx"]):
                rows.append({"date": d, "h": float(h), **r})
    new = pd.DataFrame(rows)
    if len(old) and len(new):
        old = old[~old["date"].isin(new["date"].unique())]
    out = pd.concat([old, new]).sort_values(["date", "h"]) if len(new) else old
    if len(out):
        out.to_csv(path, index=False)
    return out


def fetch_lamp(city: str, start: date, end: date, tries: int = 4) -> pd.DataFrame:
    """Every LAMP run issued start..end (UTC days, inclusive): runtime, ftime, tmp, cld."""
    station = "K" + STATIONS[city][0]
    parts, a = [], pd.Timestamp(start)
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    while a < stop:
        b = min(a + pd.Timedelta(days=31), stop)
        for k in range(tries):
            try:
                q = urllib.parse.urlencode({"station": station, "model": "LAV", "format": "csv",
                                            "sts": a.strftime("%Y-%m-%dT%H:%MZ"), "ets": b.strftime("%Y-%m-%dT%H:%MZ")})
                with urllib.request.urlopen(f"{LAMP_URL}?{q}", timeout=120) as r:
                    text = r.read().decode("utf-8", "replace")
                if text.startswith("runtime"):
                    parts.append(pd.read_csv(io.StringIO(text), usecols=["runtime", "ftime", "tmp", "cld"]))
                    break
            except Exception:
                pass
            time.sleep(3 * (k + 1))
        else:
            raise RuntimeError(f"LAMP fetch failed for {a.date()}")
        a = b
    if not parts:
        return pd.DataFrame(columns=["runtime", "ftime", "tmp", "cld"])
    L = pd.concat(parts).dropna(subset=["tmp"])
    L["runtime"], L["ftime"] = pd.to_datetime(L["runtime"]), pd.to_datetime(L["ftime"])
    return L


def lamp_runs(raw: pd.DataFrame, city: str, day) -> list:
    """[(usable-from, run frame restricted to the target day)], oldest first, local standard time."""
    off = pd.Timedelta(hours=STATIONS[city][1])
    day = pd.Timestamp(day)
    L = raw.copy()
    L["fl"] = L["ftime"] + off
    L = L[L["fl"].dt.normalize() == day]
    L["fh"] = L["fl"].dt.hour
    L["cldn"] = L["cld"].astype(str).str.strip().map(LAMP_SKY)
    runs = [(rt + off + pd.Timedelta(hours=LAMP_LAG_H), g) for rt, g in L.groupby("runtime")]
    return sorted(runs, key=lambda x: x[0])


def lamp_features(runs: list, day, h: float) -> dict:
    """What the newest run that was already out at hour `h` said about the rest of the day."""
    now = pd.Timestamp(day) + pd.Timedelta(hours=float(h))
    ok = [(a, g) for a, g in runs if a <= now]
    out = {k: np.nan for k in LAMP_RAW}
    if not ok:
        return out
    avail, g = ok[-1]
    out["lav_age"] = round((now - avail).total_seconds() / 3600 + LAMP_LAG_H, 2)
    rem = g[g["fh"] >= int(h)]
    if rem.empty:
        return out
    out["lav_rem"] = float(rem["tmp"].max())
    out["lav_hmax"] = float(rem["fh"][rem["tmp"].idxmax()])
    out["lav_cld"] = float(rem["cldn"].mean())
    prev = [x[x["fh"] >= int(h)]["tmp"].max() for _, x in ok[-4:-1] if not x[x["fh"] >= int(h)].empty]
    if prev:
        out["lav_trend"] = float(out["lav_rem"] - prev[0])       # are the runs warming or cooling?
    return out


def lamp_derived(f: dict) -> dict:
    """Guidance relative to what the station has read, the day-before call and the old curve."""
    rem, mx = f.get("lav_rem", np.nan), f["mx"]
    day = float(np.fmax(rem, mx)) if not pd.isna(rem) else np.nan
    fc = f.get("fc_max")
    return {"lav_day": day, "lav_P": day - f["P"], "lav_gain": rem - mx,
            "lav_fc": day - fc if fc is not None and not pd.isna(fc) else np.nan}


def update_lamp(city: str, start: date, end: date) -> pd.DataFrame:
    """Create / extend {prefix}lamp_history.csv (one row per day × hour, as it stood at that hour)."""
    path = _paths(city)["lamp"]
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()
    try:
        raw = fetch_lamp(city, start - timedelta(days=1), end + timedelta(days=1))
    except Exception as e:
        print(f"⚠️ [{city}] LAMP fetch failed ({e}) — keeping the existing archive")
        return old
    rows = []
    for d in pd.date_range(start, end):
        runs = lamp_runs(raw, city, d)
        if runs:
            rows += [{"date": d, "h": float(h), **lamp_features(runs, d, h)} for h in HOURS]
    new = pd.DataFrame(rows)
    if len(old) and len(new):
        old = old[~old["date"].isin(new["date"].unique())]
    out = pd.concat([old, new]).sort_values(["date", "h"]) if len(new) else old
    if len(out):
        out.to_csv(path, index=False)
    return out


def update_dsm(city: str, start: date, end: date) -> pd.DataFrame:
    """Extend {prefix}dsm_history.csv with intermediate Daily Summary Messages."""
    path = _paths(city)["dsm"]
    have = (pd.read_csv(path, parse_dates=["date", "issued"]) if path.exists()
            else pd.DataFrame(columns=["date", "issued", "max_f", "max_hr"]))
    if not get_city_config(city).get("has_dsm"):
        return have
    need_from = start if have.empty else max(start, (have["issued"].max() - pd.Timedelta(days=3)).date())
    try:
        new = fetch_dsm(city, need_from, end)
        if len(new):
            have = pd.concat([have[~have["issued"].isin(new["issued"])], new]).sort_values("issued")
            have.to_csv(path, index=False)
    except Exception as e:
        print(f"⚠️ [{city}] DSM fetch failed ({e}) — DSM features left blank for new days")
    return have


def update_curves(city: str, start: date, end: date) -> pd.DataFrame:
    """Extend {prefix}forecast_curve.csv with day-before hourly curves."""
    path = _paths(city)["curve"]
    have = pd.read_csv(path, index_col="date", parse_dates=True) if path.exists() else pd.DataFrame()
    need_from = start if have.empty else max(start, (have.index.max() - pd.Timedelta(days=3)).date())
    if have.empty or need_from <= end:
        try:
            new = fetch_curve(city, need_from, end + timedelta(days=1))
            have = pd.concat([have[~have.index.isin(new.index)], new]).sort_index() if len(have) else new
            have.to_csv(path, index_label="date")
        except Exception as e:
            print(f"⚠️ [{city}] forecast-curve fetch failed ({e}) — curve features left blank for new days")
    return have


def update_history(city: str, refresh_days: int = 10, seed_csv: Optional[str] = None) -> pd.DataFrame:
    """Create / extend {prefix}intraday_history.csv (one row per day × hour)."""
    paths = _paths(city)
    days = _day_table(city, seed_csv)
    if days.empty:
        raise RuntimeError(f"[{city}] no day-before predictions to build on — train consensus_model first")
    if paths["history"].exists():
        hist = pd.read_csv(paths["history"], parse_dates=["date"])
        start = (hist["date"].max() - pd.Timedelta(days=refresh_days)).date()
    else:
        hist, start = pd.DataFrame(), HISTORY_START
    start = max(start, days.index.min().date())
    end = lst_now(city).date()
    try:
        obs = fetch_obs(city, start, end + timedelta(days=1))
    except Exception as e:
        print(f"⚠️ [{city}] observation fetch failed ({e}) — keeping existing intraday history")
        return hist
    curves = update_curves(city, start, end)
    dsm = update_dsm(city, start, end)
    dsm_by_day = {d: x for d, x in dsm.groupby("date")} if len(dsm) else {}
    lamp = {}
    if city in LAMP_CITIES:
        lt = update_lamp(city, start, end)
        lamp = {(r.date, r.h): {k: getattr(r, k) for k in LAMP_RAW} for r in lt.itertuples()} if len(lt) else {}
    feed = {}
    if city in FEED_CITIES:
        ft = update_feed(city, start, end)
        feed = {(r.date, r.h): {k: getattr(r, k) for k in FEED_RAW} for r in ft.itertuples()} if len(ft) else {}
    rows = []
    for d, g in obs.groupby("date"):
        if d not in days.index:
            continue
        P, sd, actual = days.loc[d, ["P", "sd", "actual"]]
        crow = curves.loc[d] if d in curves.index else None
        for h in HOURS:
            f = day_features(g, h, P, sd, d.dayofyear, crow, dsm_by_day.get(d))
            if f:
                if city in FEED_CITIES:                 # feed first: it can raise the floor
                    f.update(feed.get((d, float(h)), {k: np.nan for k in FEED_RAW}))
                    apply_feed(f)
                if city in LAMP_CITIES:
                    f.update(lamp.get((d, float(h)), {k: np.nan for k in LAMP_RAW}))
                    f.update(lamp_derived(f))
                rows.append({"date": d, "actual": float(actual), **f})
    new = pd.DataFrame(rows)
    if len(hist) and len(new):
        hist = hist[~hist["date"].isin(new["date"].unique())]
    out = pd.concat([hist, new]).sort_values(["date", "h"]) if len(new) else hist
    out.round(2).to_csv(paths["history"], index=False)
    print(f"✅ [{city}] {paths['history']}: {out['date'].nunique()} days × hours = {len(out)} rows, "
          f"{out['date'].min().date()} → {out['date'].max().date()}")
    return out


# ───────────────────────── model ─────────────────────────

def _features(D: pd.DataFrame) -> list:
    """The base set, plus the hourly guidance where this city's history carries it."""
    return FEATURES + [c for c in LAMP_FEATURES + FEED_FEATURES if c in D.columns]


def _fit(tr: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = _features(tr)
    w = np.exp(-(tr["date"].max() - tr["date"]).dt.days / HALF_LIFE_DAYS)
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=300, learning_rate=0.05, max_depth=4,
        min_samples_leaf=25, l2_regularization=1.0, random_state=0,
    ).fit(tr[feats], tr["actual"] - np.maximum(tr["P"], tr["mx"]), sample_weight=w)


def _apply(model, X: pd.DataFrame) -> np.ndarray:
    base = np.maximum(X["P"], X["mx"]).values
    feats = list(getattr(model, "feature_names_in_", FEATURES))
    return np.maximum(base + model.predict(X.reindex(columns=feats)), X["mx"].values)


def _hit(pred: np.ndarray, actual: np.ndarray) -> float:
    p = np.floor(pred + 0.5)
    return float(np.mean([(p - k) // 2 == (actual - k) // 2 for k in (0, 1)]))


def walk_forward(D: pd.DataFrame, days: int = WF_DAYS, refit: int = WF_REFIT) -> pd.DataFrame:
    dates = np.sort(D["date"].unique())
    test = dates[dates >= dates.max() - np.timedelta64(days, "D")]
    pred = pd.Series(index=D.index, dtype=float)
    model = None
    for i, t in enumerate(test):
        if model is None or i % refit == 0:
            tr = D[D["date"] < t - np.timedelta64(1, "D")]
            if len(tr) >= MIN_ROWS:
                model = _fit(tr)
        if model is None:
            continue
        te = D[D["date"] == t]
        pred[te.index] = _apply(model, te)
    T = D[pred.notna()].copy()
    T["pred"] = pred.dropna()
    return T


def train(city: str) -> Optional[dict]:
    paths = _paths(city)
    if not paths["history"].exists():
        print(f"⚠️ [{city}] no intraday history — run with --update first")
        return None
    D = pd.read_csv(paths["history"], parse_dates=["date"])
    if len(D) < MIN_ROWS:
        print(f"⚠️ [{city}] only {len(D)} intraday rows — need {MIN_ROWS}")
        return None
    age = (pd.Timestamp(lst_now(city).date()) - D["date"].max()).days
    if age > 5:
        print(f"❌ [{city}] newest intraday day is {age} days old — observation feed is "
              f"broken; refusing to train on stale data.")
        return None
    T = walk_forward(D)
    if T.empty:
        return None
    by_hour, resid = [], {}
    for h in HOURS:
        x = T[T["h"] == h]
        if len(x) < 60:
            continue
        r = (x["actual"] - x["pred"]).values
        resid[h] = np.sort(r - np.median(r)).round(2).tolist()
        # The honest question is not "is it right at 8 PM" — by then the high
        # is usually already on the thermometer. Split out the days where the
        # high had NOT been reached yet at this hour: that is real prediction.
        open_ = x[x["mx"] < x["actual"] - 0.5]
        by_hour.append({
            "open_share": round(float(len(open_) / len(x)), 3),
            "open_n": int(len(open_)),
            "open_bucket_hit": (round(_hit(open_["pred"].values, open_["actual"].values), 3)
                                if len(open_) >= 30 else None),
            "open_day_before_bucket_hit": (round(_hit(open_["P"].values, open_["actual"].values), 3)
                                           if len(open_) >= 30 else None),
            "hour": h, "n": int(len(x)),
            "mae": round(float(np.abs(x["pred"] - x["actual"]).mean()), 3),
            "bucket_hit": round(_hit(x["pred"].values, x["actual"].values), 3),
            "day_before_mae": round(float(np.abs(x["P"] - x["actual"]).mean()), 3),
            "day_before_bucket_hit": round(_hit(x["P"].values, x["actual"].values), 3),
        })
    # The faithful question: by each hour, how often has the pick ALREADY
    # settled on the winning bucket and never left it again? Being right at
    # some point, or at the first call by luck, does not count.
    locked, right_share = {h: [] for h in HOURS}, []
    for _, g in T.groupby("date"):
        g = g.sort_values("h")
        if len(g) < len(HOURS) - 2:
            continue
        p, a = np.floor(g["pred"].values + 0.5), g["actual"].values
        for k in (0, 1):
            ok = (p - k) // 2 == (a - k) // 2
            tail = np.flip(np.logical_and.accumulate(np.flip(ok)))     # right from here to the end
            for h, v in zip(g["h"].astype(int), tail):
                locked[h].append(bool(v))
            trading = (g["h"] >= 6) & (g["h"] <= 17)
            right_share.append(float(ok[trading.values].mean()))
    locked_by_hour = [{"hour": h, "locked": round(float(np.mean(v)), 3)} for h, v in locked.items() if len(v) >= 60]

    try:                                           # the test that counts: model vs the Kalshi price
        import market_test
        market_test.evaluate(city, T, STATIONS[city][1], int_probs)
    except Exception as e:
        print(f"⚠️ [{city}] market test skipped: {e}")

    model = _fit(D)
    bundle = {"version": VERSION, "city": city, "model": model, "resid": resid,
              "trained_on": datetime.utcnow().isoformat() + "Z"}
    with paths["model"].open("wb") as f:
        pickle.dump(bundle, f)
    meta = {
        "version": VERSION, "city": city, "trained_on": bundle["trained_on"],
        "design": "official high − max(day-before call, observed max so far), from hourly METARs "
                  "and 6-hour max reports; floored at the observed max",
        "n_training_rows": int(len(D)), "n_days": int(D["date"].nunique()),
        "train_end": D["date"].max().strftime("%Y-%m-%d"),
        "features": _features(D), "time_basis": "local standard time",
        "walk_forward_days": int(T["date"].nunique()), "by_hour": by_hour,
        "locked_by_hour": locked_by_hour,
        "share_of_day_on_winner": round(float(np.mean(right_share)), 3) if right_share else None,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2))
    pick = {b["hour"]: b for b in by_hour}
    show = " | ".join(f"{h}h {pick[h]['bucket_hit']:.0%} (MAE {pick[h]['mae']:.2f})" for h in (8, 12, 14, 16, 20) if h in pick)
    print(f"✅ [{city}] {VERSION}: {len(D)} rows / {meta['n_days']} days | walk-forward bucket hit by hour: {show} "
          f"| day-before {by_hour[0]['day_before_bucket_hit']:.0%}")
    return meta


# ───────────────────────── inference ─────────────────────────

_CACHE: dict[str, dict] = {}


def load_bundle(city: str) -> Optional[dict]:
    if city not in _CACHE:
        p = _paths(city)["model"]
        if not p.exists():
            return None
        with p.open("rb") as f:
            b = pickle.load(f)
        if b.get("version") != VERSION:
            return None
        _CACHE[city] = b
    return _CACHE[city]


def int_probs(resid: list[float], center: float, floor_f: float, width: int = 10) -> dict[int, float]:
    """P(official high == T) from this hour's walk-forward errors, floored at the observed max."""
    z = np.asarray(resid, dtype=float)
    bw = 0.25

    def cdf(x: float) -> float:
        u = (x - center - z) / bw
        return float(np.mean(0.5 * (1.0 + np.vectorize(math.erf)(u / math.sqrt(2)))))

    c = int(math.floor(center + 0.5))
    # The station's readings are precise to 0.1°C and the climate report is in
    # whole °F, so once the station has read 48.0 the official high cannot be
    # 47. (The old one-degree slack let a 46–47 pick stand beside a 48 reading.)
    lo = int(math.floor(floor_f - 0.3 + 0.5))
    p = {t: cdf(t + 0.5) - cdf(t - 0.5) for t in range(c - width, c + width + 1) if t >= lo}
    tot = sum(p.values()) or 1.0
    p = {t: v / tot for t, v in p.items() if v / tot > 5e-4}
    tot = sum(p.values()) or 1.0
    return {t: v / tot for t, v in p.items()}


def predict(city: str, target_date_iso: str, P: float, sd: Optional[float] = None,
            obs: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """Same-day point + distribution. None when it should not speak:
    no bundle, not the current standard-time day, before 5 AM, or too few reports."""
    bundle = load_bundle(city)
    if bundle is None:
        return None
    now = lst_now(city)
    target = date.fromisoformat(target_date_iso)
    if target != now.date():
        return None
    h = now.hour + now.minute / 60.0
    if h < HOURS[0]:
        return None
    if obs is None:
        obs = fetch_live_obs(city, target)
    g = obs[obs["date"] == pd.Timestamp(target)]
    crow = None
    try:                                           # optional: the model tolerates a missing curve
        cv = fetch_curve(city, target, target, live=True)
        crow = cv.loc[pd.Timestamp(target)] if pd.Timestamp(target) in cv.index else None
    except Exception as e:
        print(f"   ⚠️ forecast curve unavailable ({e}) — same-day model runs on observations only")
    dsm = None
    try:
        dsm = fetch_dsm(city, target, target, tries=2)
        dsm = dsm[dsm["date"] == pd.Timestamp(target)] if len(dsm) else None
    except Exception as e:
        print(f"   ⚠️ DSM unavailable ({e})")
    f = day_features(g, h, float(P), sd if sd is not None else np.nan, target.timetuple().tm_yday, crow, dsm) if len(g) else None
    if f is None:
        return None
    feed_used = False
    if "p_mx" in getattr(bundle["model"], "feature_names_in_", []):
        try:                                       # optional: without it the hourly reports still set the floor
            fd = fetch_feed_live(city, target)
            f.update(feed_features(fd, h, lat=0))  # everything already published counts
            feed_used = not pd.isna(f.get("p_mx", np.nan))
        except Exception as e:
            print(f"   ⚠️ 5-minute feed unavailable ({e})")
            f.update({k: np.nan for k in FEED_RAW})
        apply_feed(f)
    if "lav_rem" in getattr(bundle["model"], "feature_names_in_", []):
        try:                                       # optional: missing guidance is passed as "unknown"
            raw = fetch_lamp(city, target - timedelta(days=1), target + timedelta(days=1), tries=2)
            f.update(lamp_features(lamp_runs(raw, city, target), target, h))
        except Exception as e:
            print(f"   ⚠️ LAMP guidance unavailable ({e})")
        f.update(lamp_derived(f))
    X = pd.DataFrame([f])
    center = float(_apply(bundle["model"], X)[0])
    if not (min(P, f["mn"]) - 3 <= center <= max(P, f["mx"]) + 12):   # wiring circuit-breaker
        print(f"🚨 intraday sanity: {center:.1f} vs P={P:.1f}, obs max={f['mx']:.1f} — refusing to serve")
        return None
    hours = sorted(bundle["resid"])
    hk = min(hours, key=lambda k: abs(int(k) - h))
    probs = int_probs(bundle["resid"][hk], center, f["mx"])
    return {
        "center": round(center, 1), "version": VERSION, "hour_lst": round(h, 2),
        "obs_max": round(f["mx"], 1), "obs_now": round(f["now"], 1), "has_6hr_max": bool(f["has6"]),
        "dsm_max": f["dsm_max"] if f["has_dsm"] else None,
        "day_before": round(float(P), 1),
        "feed_max": round(float(f["p_mx"]), 1) if feed_used else None,
        "lamp_max": None if pd.isna(f.get("lav_day", np.nan)) else round(float(f["lav_day"]), 1),
        "bucket_probs_1f": {f"{t}-{t + 1}": round(p, 4) for t, p in probs.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="nyc", choices=list(CITIES))
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--seed", help="long walk-forward CSV for a one-off backfill")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--predict", metavar="YYYY-MM-DD")
    ap.add_argument("--p", type=float, help="day-before call for --predict")
    args = ap.parse_args()
    if args.update:
        update_history(args.city, seed_csv=args.seed)
    if args.train and train(args.city) is None:
        return 1
    if args.predict:
        print(json.dumps(predict(args.city, args.predict, args.p), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
