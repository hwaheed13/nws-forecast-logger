# accuweather_logger.py
# Appends AccuWeather forecast rows (D0 today & D1 tomorrow) to the city's accuweather CSV
# Columns: timestamp,target_date,forecast_or_actual,forecast_time,predicted_high,
#          forecast_detail,cli_date,actual_high,high_time,bias_corrected_prediction,source

import os, sys, csv, datetime, argparse
import requests
import pytz

from city_config import get_city_config, DEFAULT_CITY

# ===== City config via --city arg =====
_parser = argparse.ArgumentParser()
_parser.add_argument("--city", default=os.environ.get("CITY", DEFAULT_CITY),
                     help="City key (nyc, lax, etc.)")
_args, _ = _parser.parse_known_args()
_CFG = get_city_config(_args.city)

CSV_PATH = _CFG["accu_csv"]
print(f"[Accu logger] city={_args.city} CSV_PATH={CSV_PATH}", file=sys.stderr)

ACCU_API_KEY = os.environ.get("ACCU_API_KEY")
ACCU_LOCATION_KEY = os.environ.get(_CFG["accu_location_key_env"])  # env var name from city config
# Always the CITY's timezone. The workflows export TZ=America/New_York for
# the whole job, which made the Los Angeles logger keep Eastern dates.
TZ_NAME = _CFG["timezone"]

if not ACCU_API_KEY or not ACCU_LOCATION_KEY:
    print(f"accuweather_logger: Missing ACCU_API_KEY or {_CFG['accu_location_key_env']} env vars", file=sys.stderr)
    sys.exit(0)  # don't fail the workflow; just skip

tz = pytz.timezone(TZ_NAME)

# ===== MIDNIGHT-4AM FREEZE CHECK (in city's local time) =====
local_now = datetime.datetime.now(tz)
local_hour = local_now.hour

if 0 <= local_hour < 4:
    print(f"[Accu logger] Skipping: {local_now.strftime('%Y-%m-%d %H:%M %Z')} (midnight–4am local freeze period)", file=sys.stderr)
    print("::notice title=AccuWeather Skip::Skipped API pull during midnight–4am local freeze window")
    sys.exit(0)
# ===== END FREEZE CHECK =====


def now_local():
    return datetime.datetime.now(tz)

def iso_date(dt):
    return dt.strftime("%Y-%m-%d")

def stamp(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")

def is_after_6pm_local(dt):
    return dt.hour >= 18

def actual_already_logged(csv_path, target_iso):
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get("target_date") == target_iso and row.get("forecast_or_actual") == "actual":
                    return True
    except FileNotFoundError:
        return False
    return False

def existing_highs(csv_path, target_iso, source="AccuWeather"):
    """Return set of predicted_high values already logged for this target_date/source."""
    highs = set()
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if (
                    (row.get("target_date") or "").strip() == target_iso
                    and (row.get("forecast_or_actual") or "").lower() == "forecast"
                    and (row.get("source") or "") == source
                ):
                    ph = (row.get("predicted_high") or "").strip()
                    if ph != "":
                        try:
                            highs.add(int(ph))
                        except Exception:
                            pass
    except FileNotFoundError:
        return highs
    return highs

def fetch_accuweather():
    url = f"http://dataservice.accuweather.com/forecasts/v1/daily/5day/{ACCU_LOCATION_KEY}?apikey={ACCU_API_KEY}&details=true&metric=false"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()

def row_for(day_obj, offset):
    target_dt = now_local().date() + datetime.timedelta(days=offset)
    target_str = target_dt.strftime("%Y-%m-%d")
    fc_time = now_local().strftime("%Y-%m-%d %H:%M:%S")
    max_f = day_obj.get("Temperature", {}).get("Maximum", {}).get("Value")
    try:
        max_f = int(round(float(max_f)))
    except Exception:
        max_f = ""
    detail = day_obj.get("Day", {}).get("IconPhrase", "")
    return [
        stamp(now_local()),
        target_str,
        "forecast",
        fc_time,
        max_f,
        detail,
        "", "", "", "",
        "AccuWeather",
    ]

def last_logged_high(csv_path, target_iso, source="AccuWeather"):
    """The most recent value logged for this target date (None if none)."""
    last = None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if ((row.get("target_date") or "").strip() == target_iso
                        and (row.get("forecast_or_actual") or "").lower() == "forecast"
                        and (row.get("source") or "") == source):
                    try:
                        last = int(float((row.get("predicted_high") or "").strip()))
                    except ValueError:
                        pass
    except FileNotFoundError:
        pass
    return last


def rows_for_today_and_tomorrow():
    """One row per target date whose forecast CHANGED since the last log.

    Two fixes (2026-12-14):
    - Each forecast goes to the date AccuWeather stamps on it, never by its
      position in the list: until about 4 AM the first entry is still yesterday.
    - "Changed" means different from the LAST logged value. The old check was
      "never logged before", so 50 → 51 → 50 lost the return to 50 and the
      latest logged value stayed wrong.
    """
    now = now_local()
    today_str, tomorrow_str = iso_date(now), iso_date(now + datetime.timedelta(days=1))
    rows = []
    for day in fetch_accuweather().get("DailyForecasts", []):
        target = str(day.get("Date") or "")[:10]
        if target not in (today_str, tomorrow_str):
            continue
        offset = 0 if target == today_str else 1
        row = row_for(day, offset)
        max_f = row[4]
        if max_f == "":
            continue
        if offset == 0 and (is_after_6pm_local(now) or actual_already_logged(CSV_PATH, today_str)):
            print(f"Skipped D0 {today_str}: day is closing or settled")
            continue
        last = last_logged_high(CSV_PATH, target)
        if last == max_f:
            print(f"Unchanged {target}: {max_f}")
            continue
        print(f"Appending {target}: {max_f} (was {last})")
        rows.append(row)
    return rows

def append_rows(csv_path, rows):
    if not rows:
        return
    header = [
        "timestamp","target_date","forecast_or_actual","forecast_time",
        "predicted_high","forecast_detail","cli_date","actual_high",
        "high_time","bias_corrected_prediction","source"
    ]
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerows(rows)

def main():
    rows = rows_for_today_and_tomorrow()
    append_rows(CSV_PATH, rows)

if __name__ == "__main__":
    main()
