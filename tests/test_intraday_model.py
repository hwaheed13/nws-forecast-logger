"""Same-day model — parsing and invariants (2026-12)."""
from datetime import timedelta

import numpy as np
import pandas as pd

import intraday_model as im


def test_metar_t_group_and_six_hour_max():
    m = "KNYC 021751Z AUTO 31003KT 10SM CLR 06/M02 A3017 RMK AO2 SLP209 T00561022 10061 21011 $"
    t, mx6 = im.parse_metar(m)
    assert abs(t - 42.08) < 0.01            # 5.6°C
    assert abs(mx6 - 42.98) < 0.01          # 6.1°C
    t, mx6 = im.parse_metar("KNYC 160451Z AUTO 31003KT M04/M06 A3017 RMK AO2 T10391061 410171050 $")
    assert abs(t - 24.98) < 0.01 and np.isnan(mx6)     # 4-group is NOT a 6-hour max
    assert all(np.isnan(v) for v in im.parse_metar(None))


def _day(temps, mx6=None):
    t0 = pd.Timestamp("2026-06-01")
    rows = [{"t": t0 + timedelta(hours=h, minutes=51), "date": t0, "hr": h + 51 / 60, "tmpf": v,
             "dwpf": 50.0, "sknt": 5.0, "drct": 180.0, "sky": 1.0,
             "mx6": (mx6 or {}).get(h, np.nan)} for h, v in enumerate(temps)]
    return pd.DataFrame(rows)


def test_six_hour_max_only_counts_inside_the_day():
    temps = [60 + h for h in range(14)]
    # A report at 00:51 covers the previous evening — it must be ignored.
    f = im.day_features(_day(temps, {0: 95.0}), 13, P=75.0, sd=2.0, doy=152)
    assert f["has6"] == 0.0 and f["mx"] == 72.0
    # A report at 12:51 covers 06:51–12:51 today — it counts, even above the hourly max.
    f = im.day_features(_day(temps, {12: 74.3}), 13, P=75.0, sd=2.0, doy=152)
    assert f["has6"] == 1.0 and f["mx"] == 74.3 and f["mxhr"] == 72.0


def test_too_few_reports_abstains():
    assert im.day_features(_day([60, 61]), 14, P=75.0, sd=2.0, doy=152) is None


def test_probabilities_respect_the_observed_floor():
    resid = np.linspace(-2, 2, 81).tolist()
    p = im.int_probs(resid, center=70.2, floor_f=71.4)
    assert abs(sum(p.values()) - 1.0) < 1e-6
    assert min(p) >= 70                      # nothing more than one degree under the observed max
    wide = im.int_probs(resid, center=70.2, floor_f=40.0)
    assert min(wide) < 70


def test_prediction_never_below_observed_max():
    class Down:                              # a model that always says "much colder"
        def predict(self, X):
            return np.full(len(X), -9.0)
    X = pd.DataFrame([{**{k: 0.0 for k in im.FEATURES}, "P": 70.0, "mx": 74.0}])
    assert im._apply(Down(), X)[0] == 74.0


def test_predict_is_silent_for_other_days(monkeypatch):
    monkeypatch.setitem(im._CACHE, "nyc", {"version": im.VERSION, "model": None, "resid": {}})
    other = (im.lst_now("nyc").date() + timedelta(days=1)).isoformat()
    assert im.predict("nyc", other, P=50.0) is None


DSM_TEXT = """
880
CXUS41 KOKX 022015
DSMNYC
KNYC DS 1500 02/12 491459/ 370618// 49/ 37//0261459/00/00/00/00/00/
841
CXUS41 KOKX 020515
DSMNYC
KNYC DS 01/12 491459/ 412359// 49/ 42//0070032/00/00/00/00/00/00/00/
"""


def test_dsm_parse_keeps_only_intermediate_messages():
    rows = im.parse_dsm(DSM_TEXT, 2026, 12, -5)
    assert len(rows) == 1                               # the after-midnight final is dropped
    r = rows[0]
    assert r["date"] == pd.Timestamp("2026-12-02") and r["max_f"] == 49.0
    assert r["issued"] == pd.Timestamp("2026-12-02 15:15") and abs(r["max_hr"] - 14.98) < 0.01


def test_dsm_is_a_floor_only_after_it_is_issued():
    dsm = pd.DataFrame(im.parse_dsm(DSM_TEXT, 2026, 12, -5))
    temps = [40 + min(h, 13) * 0.6 for h in range(17)]           # hourly max 47.8
    before = im.day_features(_day(temps), 15, P=50.0, sd=2.0, doy=336, dsm=dsm)
    after = im.day_features(_day(temps), 16, P=50.0, sd=2.0, doy=336, dsm=dsm)
    assert before["has_dsm"] == 0.0 and before["mx"] < 49
    assert after["has_dsm"] == 1.0 and after["mx"] == 49.0 and after["dsm_gap"] > 1


def test_observed_floor_is_strict():
    # 2026-12-12: the station read 48.0°F while the page still said 46–47°.
    resid = np.linspace(-2, 2, 81).tolist()
    p = im.int_probs(resid, center=46.8, floor_f=48.02)        # 8.9°C
    assert min(p) == 48
    # 8.6°C = 47.48°F does not yet prove 48
    assert min(im.int_probs(resid, center=46.8, floor_f=47.48)) == 47


def test_awc_report_is_parsed_like_the_archive(monkeypatch):
    payload = [{"obsTime": 1797249060, "temp": 13.3, "dewp": 9.4, "wdir": "VRB", "wspd": 3,
                "rawOb": "METAR KNYC 141151Z AUTO 10SM FEW120 13/09 A3027 RMK AO2 SLP242 T01330094 10133 20106 56007"}]

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return __import__("json").dumps(payload).encode()

    monkeypatch.setattr(im.urllib.request, "urlopen", lambda *a, **k: Resp())
    o = im.fetch_awc("nyc")
    r = o.iloc[0]
    assert abs(r["tmpf"] - 55.94) < 0.01 and abs(r["mx6"] - 55.94) < 0.01 and r["sky"] == 1
    assert r["t"] == pd.Timestamp("2026-12-14 06:51") and np.isnan(r["drct"])      # local standard time


def _lamp_raw():
    # two runs for LAX on 2026-12-12 (local standard = UTC−8); the second is warmer
    rows = []
    for run, temps in (("2026-12-12 14:00", {20: 66, 21: 68, 22: 69, 23: 67}),
                       ("2026-12-12 18:00", {20: 67, 21: 70, 22: 71, 23: 68})):
        for fh, t in temps.items():
            rows.append({"runtime": pd.Timestamp(run), "ftime": pd.Timestamp(f"2026-12-12 {fh}:00"), "tmp": t, "cld": "CL"})
    return pd.DataFrame(rows)


def test_lamp_uses_only_runs_already_issued():
    runs = im.lamp_runs(_lamp_raw(), "lax", "2026-12-12")
    # 14Z run = 6 AM local, usable from 7 AM. At 6:30 AM nothing is out yet.
    assert np.isnan(im.lamp_features(runs, "2026-12-12", 6.5)["lav_rem"])
    # at 9 AM only the first run is out: 69, peaking at 22Z = 2 PM local
    f = im.lamp_features(runs, "2026-12-12", 9.0)
    assert f["lav_rem"] == 69 and f["lav_hmax"] == 14
    # 18Z run = 10 AM local, usable from 11 AM — not at 10:30
    assert im.lamp_features(runs, "2026-12-12", 10.5)["lav_rem"] == 69
    assert im.lamp_features(runs, "2026-12-12", 11.0)["lav_rem"] == 71


def test_lamp_only_counts_hours_still_to_come():
    runs = im.lamp_runs(_lamp_raw(), "lax", "2026-12-12")
    assert im.lamp_features(runs, "2026-12-12", 15.2)["lav_rem"] == 68      # only 23Z (3 PM) is left
    d = im.lamp_derived({"lav_rem": 68.0, "mx": 70.5, "P": 69.0, "fc_max": 69.5})
    assert d["lav_day"] == 70.5 and d["lav_gain"] == -2.5                   # never below what was read


def test_model_without_guidance_columns_still_applies():
    assert im._features(pd.DataFrame(columns=im.FEATURES)) == im.FEATURES
    assert "lav_rem" in im._features(pd.DataFrame(columns=im.FEATURES + im.LAMP_FEATURES))


def _minutes(temps_by_minute, day="2026-12-13", off=-8):
    # local-standard minute → UTC rows, as the one-minute archive supplies them
    base = pd.Timestamp(day) - pd.Timedelta(hours=off)
    return pd.DataFrame({"t": [base + pd.Timedelta(minutes=m) for m in temps_by_minute],
                         "f": list(temps_by_minute.values())})


def test_feed_is_five_minute_mean_in_whole_celsius():
    # 12:00–12:20 local: a 3-minute spike to 70 inside a steady 68
    temps = {720 + i: 68 for i in range(21)}
    for m in (729, 730, 731):
        temps[m] = 70
    F = im.minutes_to_feed(_minutes(temps), -8)
    at = dict(zip(F.m, F.f))
    assert at[725] == 68.0                       # 68°F = 20.0°C → 68.0
    # mean of 726..730 = (68+68+68+70+70)/5 = 68.8°F = 20.4°C → 20°C → 68.0: a short spike does not count
    assert at[730] == 68.0
    assert F.date.iloc[0] == pd.Timestamp("2026-12-13")


def test_feed_features_only_use_what_was_published():
    g = pd.DataFrame({"m": np.arange(600, 900, 5)})
    g["f"] = np.where(g.m == 780, 69.8, 66.2)            # one reading of 21°C at 1:00 PM
    assert np.isnan(im.feed_features(g.iloc[:3], 11.0)["p_mx"])          # too few readings
    assert im.feed_features(g, 13.0, lat=5)["p_mx"] == 66.2              # 1:00 PM reading not out yet at 12:55
    f = im.feed_features(g, 14.0, lat=5)
    assert f["p_mx"] == 69.8 and f["p_nmax"] == 1 and f["p_now"] == 66.2


def test_feed_raises_the_floor_by_its_precision_only():
    f = im.apply_feed({"mx": 66.0, "P": 68.0, "p_mx": 69.8, "p_now": 68.0})
    assert abs(f["mx"] - 68.9) < 1e-6 and f["mx_metar"] == 66.0          # 21°C ⇒ at least 68.9°F
    probs = im.int_probs([-1.0, 0.0, 1.0], 69.0, f["mx"])
    assert min(probs) >= 69                                              # 68 is no longer possible
    g = im.apply_feed({"mx": 70.0, "P": 68.0, "p_mx": np.nan})
    assert g["mx"] == 70.0                                               # no feed: hourly reports stand
