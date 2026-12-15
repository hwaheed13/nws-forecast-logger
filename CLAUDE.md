# CLAUDE.md — Working notes for this repo

## THE BOTTOM LINE / THE MOAT / THE LEG-UP

**Always frame work in terms of the moat.** Before any change, ask:
- Does this build, preserve, or erode the leg-up?
- Anyone can read NWS, AccuWeather, HRRR for free. **Our only edge is predicting where these public forecasts are wrong** (cap-break days, sea-breeze days, overnight peaks, urban heat island, stall regimes).
- A model that just outputs HRRR has zero moat (anyone has HRRR). A model that learns HRRR's *systematic errors* over 4 years and corrects them has the moat.

**THE SERVED MODEL IS v17 CONSENSUS (2026-12-01) — `consensus_model.py`.**
The 2026-12 audit found v16 was trained nightly but NEVER SERVED: production's
point was day-before HRRR + a KNN that could not see NWS/AccuWeather
(`prediction_writer.py` labelled the v16 residual "legacy logging only"). On
the same days, real Kalshi grid, last 30d NYC: production bucket hit 19% vs
AccuWeather 42% vs NWS 36% (MAE 2.78 / 1.42 / 1.71). "Beating HRRR" was never
the bar — **the bar is the best free day-before forecast (usually AccuWeather).**
- Inputs, ONE lead everywhere: what ~12 NWP models (Open-Meteo previous-runs,
  2024-01→), NWS and AccuWeather each said THE DAY BEFORE → `*consensus_history.csv`.
- anchor = debiased, skill-weighted blend (trailing 60d) → HistGB on
  (actual − anchor), recency-weighted → stacked with debiased Accu/NWS by
  trailing walk-forward skill. Bucket probs = the model's own out-of-sample
  error distribution (median-centred, scaled by source spread).
- Every metric is WALK-FORWARD (fit on days < t−1). `*consensus_metadata.json`
  → `gate.passed` is false when the stack is not ahead of the best free
  forecast; the dashboard shows a "no measured edge" banner in that case.
- Walk-forward at ship: NYC MAE 1.51 / bucket 40% vs Accu 1.80 / 36%;
  LAX 1.34 / 49% vs Accu 1.59 / 44%. `python production_report.py` is the
  verdict once v17 has served days (its "v17 bt" column is a backtest until then).
- Inference: `prediction_writer._compute_ml_prediction` asks
  `consensus_model.predict` first. If the bundle exists but live inputs fail
  it ABSTAINS (caller holds last-good) — it must never alternate with the
  legacy HRRR chain, which now only runs when no consensus bundle is installed.
- Model family: HistGradientBoosting IS the XGBoost/LightGBM algorithm class.
  Swapping libraries changes nothing; anchor, lead-consistency and serving did.
- Known limits: (1) trained at ~24h lead, canonical is locked ~10am the day
  before (~29h); (2) same-day (D0) updates reuse the day-before model with
  fresher inputs — there is no dedicated intraday model yet.

**SAME-DAY MODEL (2026-12-02) — `intraday_model.py`, version `v17_intraday`.**
The day-before call is capped near 40–50% bucket hits by day-ahead forecast
skill; no feature set changes that (tested: day-before cloud/solar/wind/dew/
pressure forecasts added +0.01°F NYC / +0.03°F LAX, inside noise — NOT shipped).
The real gain is on the day itself, from the station's own reports:
- Inputs: day-before call P (out-of-sample), hourly METARs (precise T-group,
  running max, heating rate, dew point, wind, sky), the station's exact
  6-hour max reports (remark `1sTTT`), and the day-before hourly forecast
  curve (`*forecast_curve.csv`, mean of 5 models) vs what is happening.
- NYC also uses the DSM (the station's own running daily max, issued ~3:15 and
  ~4:15 PM; archive in `dsm_history.csv`, ~790 days) as a hard floor and
  feature: share of days locked onto the winner by 4 PM went 69% → 87%.
  LAX has no DSM archive. 5-minute temperatures are NOT archived for either
  station (checked 2026-12-02) — do not plan around them.
- Target = official high − max(P, observed max); output floored at observed max.
- Walk-forward bucket hit by local STANDARD hour — NYC: 8h 52%, noon 58%,
  2pm 72%, 4pm 89%, 5pm 93%. LAX: noon 64%, 2pm 70%, 4pm 96%.
- The honest metric is `locked_by_hour` in `*intraday_metadata.json`: share of
  days the pick is ALREADY on the winner and stays there (NYC 8h ~23%, noon
  41%, 2pm 64%, 4pm 87%). A lucky first call or a late hit is not skill.
- Days are local standard time (as the climate report defines them). A 6-hour
  max report only counts when its whole window is inside the target day.
- `prediction_writer` calls it after the consensus model for the current day;
  after 10 AM, if observations cannot be fetched it ABSTAINS (holds last good).
- History/train: `python intraday_model.py --city X --update --train` (nightly).

**THE MARKET TEST (2026-12-04) — the model does NOT beat Kalshi yet.**
Kalshi exposes hourly candles for ~68 settled days
(`/series/{S}/markets/{T}/candlesticks`). Same days, same hours, model's
walk-forward pick vs the market's favourite:
- NYC: model 70% vs market 79% overall; noon 57% vs 78%; 2 PM 69% vs 84%.
- LAX: model 70% vs market 84%; 2 PM 72% vs 95%.
- When they disagree after noon the market is right 75–100% of the time.
- Buying the model's pick whenever it showed a ≥5-point edge lost about 5¢ per
  $1 contract (95% range −13¢ to +3¢). Mornings (8–10 AM) were roughly even.
So the leg-up exists over NWS/AccuWeather, NOT over the market. The market is
almost certainly using 5-minute station data the model does not have. Any
"edge" shown on the dashboard is a disagreement with a better-informed
market until this test says otherwise. Re-run it before claiming an edge.

**2026-12-12 FAILURE (NYC) — and what changed on 12-14.** The model held the
right bucket (48–49°) from the day before, switched to 46–47° at 1:09 PM, the
high of 48° was set at 1:52 PM, and it did not switch back until 2:09 PM —
17 minutes after the station reported 48°, with "74% likely 46–47°" on the
page beside a 48° reading. Then the settled card called it "locked on".
- Latency: the IEM feed showed every HH:51 report ~18 min late. Live obs now
  come from aviationweather.gov first (`fetch_awc`), IEM as backup, and
  `engine-fast.yml` publishes every 5 minutes, timed for HH:54.
- Floor: probabilities are floored at the precise observed max with no slack.
- Dashboard: a pick below what the station has already read is struck through
  ("Overtaken"); settled days say "Wavered" / "Late" / "Missed" / "Right all
  day" — leaving the winning bucket is a failure even if it came back.
- Replay (366 days): the model's midday confidence is honest (said 70%, won
  70–74%), so the Dec 12 switch was a real ~1-in-4 miss, not a broken model.
  But one switch in three abandons the winner, so `SWITCH_MARGIN` is now 20
  points (wavered days 34% → 24% NYC, 30% → 18% LAX, same time on the winner),
  and no bucket shows above 75% before the DSM / 4 PM (`CONFIDENCE_CAP`).
  A 20-point bar would NOT have stopped Dec 12 (the lead was 22).
- The dashboard headline is Kalshi's favourite whenever `market_test.json`
  says "behind"; the model is shown beside it as a second opinion.
- LAMP (2026-12-14): the weather service's hourly-updated station forecast,
  every run archived at IEM since 2024 (`fetch_lamp`, `*lamp_history.csv`).
  It said 48° for NYC on Dec 12 from 1 AM on. Tested walk-forward over 365
  days anyway: NYC no change at any hour (bucket hit −0.2 pts, CI ±2); LAX
  1–9 AM +3.8 pts (CI +1.3 to +6.3), nothing after 10 AM. Shipped for LAX
  only (`LAMP_CITIES`). It would NOT have changed the Dec 12 1 PM call
  (47.0 → 47.4, same bucket). Do not re-add it to NYC without a new test.
- SETTLEMENT RULE (found 2026-12-15): official high = the highest 5-minute
  mean of the station's ONE-MINUTE temperatures, rounded half-up. Checked on
  the IEM one-minute archive (`asos1min.py`, both stations, 2024→, 1–2 days
  behind): matches 98% of NYC and 99% of LAX complete days. Hourly METARs miss
  the peaks between reports — that, not a better forecast, is most of the
  market's afternoon lead. With the exact running max as floor (walk-forward):
  NYC 2 PM 71→76%, 3 PM 76→84%, vs Kalshi 70→76% (market 81%), trade P&L
  −5¢ → 0. LAX 2 PM 69→85%, 3 PM 69→87%, vs Kalshi 67→74% (market 84%).
  NOT LIVE for one-minute data: it needs a real-time one-minute feed
  (Synoptic token, still 403).
- LIVE for LAX only: NOAA's public 5-minute feed (MADIS hfmetar, no account,
  whole °C, `fetch_feed_live`). KNYC is not in it. Gain is smaller because of
  the °C rounding: LAX 2 PM 69→74%, 3 PM 69→74%. `*feed_history.csv` is
  rebuilt from the one-minute archive in feed units.
- Tested and NOT shipped (no gain, NYC, 365 days): raw one-minute trends
  without the rule; same-day NWS/AccuWeather revisions from the logs.
- The market is ahead the DAY BEFORE too (noon the day before: Kalshi 57–61%
  vs model 48–55%, 68 days). The day-before call is not at its ceiling.
- Morning ceiling: at 8 AM the Kalshi market itself picks the winner 65–69%
  of days (68 days), the model 56–62% on the same days. Nobody has 70%+ at
  8 AM on a 2°F bucket; that needs ~0.7°F error and the best is ~1.2°F.
- NOT fixed: the 1:09 PM switch itself. At that hour ~30% of calls are wrong,
  and the Kalshi market made the same switch (46–47° at 73¢). `market_test.py`
  runs nightly and publishes `*market_test.json`; it currently says BEHIND.

**OVERNIGHT BUG (found 2026-12-14, caused by running the loggers 24h).**
Both AccuWeather writers took the forecast list BY POSITION. Until ~4 AM the
first entry is still yesterday, so from midnight to 4 AM yesterday's high was
logged as today's forecast and fed to the model (Dec 14: 56 instead of 62 →
pick dropped a bucket at 00:08, recovered at 04:09). The old cron skipped
those hours; the ticker does not. Fixed: forecasts are assigned by the `Date`
AccuWeather stamps on them; "changed" means different from the LAST logged
value (the old set-membership check lost 50 → 51 → 50); the LAX logger uses
the city's timezone, not the job's `TZ`. Rows stamped before 4 AM stay in the
append-only logs and every reader skips them (`engine.overnight_accu_row`).
The same-day model now runs from 1 AM, so there is no 5 AM handover jump.

**Kalshi structure rules (2026-12 fixes — do not regress):**
- Bucket labels come from `strike_type`/`floor_strike`/`cap_strike`
  (`_kalshi_bucket_from_market`). Kalshi nulled `subtitle`; the title fallback
  silently dropped BOTH edge buckets for months (4 of 6 markets parsed).
- Rounding is half-up everywhere (`settle.round_half_up`), never `round()`.
- WIN/MISS grades the DISPLAYED pick when it is a real Kalshi label; the
  canonical bucket is stored after the Kalshi remap (`_finalize_kalshi_pick`).
- The ledger (`export_predictions_ledger.build_ledger`) is ONE self-scored row
  per date, coalesced across the ~8 snapshot rows, scored from official actuals.

**Legacy v16 (fallback only; unified residual, both cities as of 2026-07-25):**
- Target: `actual_high − hrrr_anchor` (residual). Forces model to learn HRRR's errors, not regurgitate it.
- **Anchor (2026-07-26): `mm_hrrr_max_d1` — the DAY-BEFORE HRRR run** (Open-Meteo
  previous-runs API, backfilled by `backfill_multimodel_history.py --include-hrrr`,
  coverage 2024-01-19→now). The pool is RESTRICTED to d1-anchored rows when ≥300
  exist. **NEVER mix anchors in one target**: a mixed d1/hindcast pool is
  unlearnable (measured −0.26°F vs anchor); the homogeneous d1 pool gives the
  best honest moat yet (+0.32°F NYC / +0.14°F LAX). d1 is also the honest lead —
  production's canonical call corrects a day-before HRRR, not a hindcast.
- Inference: `final = HRRR + v16_residual_prediction` (point). Bucket probs come
  from the **quantile head** (`*bcp_v16_quantiles.pkl`: 11 residual quantile
  regressors + conformal offsets, holdout-calibrated) — distribution SHAPE is
  shifted so its median sits on the production center; classifier is fallback.
- CV estimate of moat: `improvement_vs_hrrr_alone` in `model_metadata_v16.json`.
- **PRODUCTION measurement of moat: `python production_report.py`** — compares the
  nightly-exported `predictions_ledger.csv` (what the model actually predicted)
  against NWS/AccuWeather day-before, all scored vs OFFICIAL CLI actuals.
  CV numbers estimate; the ledger measures. If ml_mae isn't clearly below
  nws_mae there, the moat does not exist in production, whatever CV says.
- If `improvement_vs_hrrr_alone` drops to ~0, the moat is gone — investigate immediately.

**Ground truth (audit 2026-07-25 — do not regress this):**
- `actual_high` in `*multiyear_atmospheric.csv` is overwritten with OFFICIAL
  CLI highs from the IEM CLI archive by `backfill_official_actuals.py`
  (runs in the daily retrain). The original Open-Meteo grid temps (preserved
  in `grid_actual_high`) disagreed with the settle value by a MEAN of 2.1°F —
  all pre-2026-07-25 CV metrics were measured against the wrong answer.
- v16 CV is **date-grouped** TimeSeriesSplit: intraday snapshot rows of one
  date must never straddle train/test (same-date rows share the label).

**Anti-patterns to avoid:**
- Predicting `actual_high` directly with HRRR as a feature → model collapses to "HRRR + tiny offset" (no moat).
- Adding leaky features (e.g. archive `obs_latest_temp` set to noon temp ≈ daily peak) → CV looks great, production fails.
- Shipping inference and training changes in the same PR → produces 122°F bugs (PR #42 → PR #43 hotfix).
- Training against non-settle-source actuals (the grid-temp bug above).
- Letting a city run without an HRRR anchor: LAX silently skipped v16 for
  ~3 months ("Only 27 HRRR-anchored rows") and served the legacy no-moat
  direct model. `backfill_multimodel_history.py --include-hrrr` fills the
  anchor (NaN-only; never overwrites live captures).
- Dropping log-era rows from the v16 pool (fixed 2026-07-26): the multiyear
  twin of each log-era date was discarded as an "overlap duplicate," taking
  mm_hrrr_max with it, so the HRRR-anchored pool filter dropped EVERY log-era
  row — nws_last coverage in the pool was 0/1295 and the production model had
  never trained on a single day of collected NWS/AccuWeather/obs data.
  train_v2 now ENRICHES log-era rows from overlapping multiyear rows (fill
  mm_*/atm_*/intra_* where NaN) before excluding them. Training logs print
  "Enriched log-era rows…"; if pool nws_last coverage reads 0% again, this
  regressed.
- FEATURE_COLS_V16 carried 7 duplicate names (186 listed, 179 unique) until
  2026-07-26 — the dedupe lives at the definition in model_config.py.
- Mixing residual anchors (d1 + hindcast) in one training target — see the
  anchor section above. Also: `mm_hrrr_max_d1` must be explicitly pulled
  through in `_build_multiyear_features` (it is NOT in MULTIMODEL_COLS); if
  training logs say "d1 on 0/N rows" that pull-through regressed.
- Trusting the "latest" WIN/MISS as skill: the latest prediction converges to
  the observed max intraday. The CANONICAL (first-of-day) result is the real
  scoreboard; production_report.py uses canonical.

**When debugging a prediction issue, always check:**
1. Is metadata showing `v16_unified_residual` (post-PR #42) or `v16_unified` (legacy DIRECT)? Inference branches on this.
2. Does the regressor's bias output look reasonable (typically -3 to +3°F)?
3. Is HRRR populated? Without it, residual model can't anchor.
4. Did the sanity clamp fire? (inference logs "🚨 SANITY CLAMP" when the
   prediction is >15°F from every reference — means wiring is broken.)

## Architecture cheat-sheet

- `consensus_model.py` — v17, THE SERVED MODEL: history update, nightly train,
  walk-forward gate, live predict. Tests: `tests/test_consensus_model.py`.
- `intraday_model.py` — same-day model on hourly station reports. Tests:
  `tests/test_intraday_model.py`.
- `market_test.py` — model vs the Kalshi price on the same days and hours;
  runs inside `intraday_model.train`, caches candles in `*kalshi_candles.csv`.
- `engine.py` — THE PUBLISHER (2026-12-02): collect → predict → Kalshi map →
  publish, ~300 lines. `python engine.py --publish` runs after
  `prediction_writer` in every workflow and overwrites the decision fields in
  `prediction_logs` (same row key), so legacy holds/floors/caps cannot change
  what the models said; it creates the row if the legacy writer did not.
  Every call is appended to `*engine_log.csv`. `prediction_writer.py` now
  matters for ONE thing — collecting `atm_snapshot` (station readings on the
  Why tab) and scoring. Port that collector, then delete it.
- `train_models.py` — legacy v1 → v16 cascade (fallback only since 2026-12).
- `prediction_writer.py` — inference. v16 inference path detects DIRECT vs RESIDUAL via `_v16_is_residual()` reading metadata.
- `model_metadata_v16.json` — source of truth for which architecture is loaded.
- `coverage_report.json` — gates regression detection. `_record_coverage` uses MAX-WINS so v16's smaller features_df doesn't clobber v15's view.
- `backfill_bl_925.py` + `backfill_multimodel_history.py` — populate 4yr atmospheric/multi-model history that the moat features depend on.
- `backfill_official_actuals.py` — official CLI ground truth (see above).
- `export_predictions_ledger.py` → `*predictions_ledger.csv` → `production_report.py --json`
  → `*scoreboard.json` — the production measurement loop; the dashboard reads the JSON.
- `public/index.html` — dashboard (rewritten 2026-12; ~500 lines). `public/classic.html`
  is the old 8.8k-line page, kept for its live-observation panels.
  Local preview: `node scripts/dev-server.mjs` → http://localhost:3000/?dev=1

## Workflow scheduling

- `engine-fast.yml` — lean predict-and-publish, dispatched by the ticker every
  5 minutes (minutes ending 4 and 9); commits nothing.
- `ticker.yml` (2026-12-02) — THE CLOCK. GitHub throttled the `*/10` cron to
  ~3 runs/day and started the 05:00 UTC retrain 9–18h late. One long job now
  dispatches `forecast-frequent` every 10 minutes and the two retrains at
  05:00 UTC, then re-dispatches itself before the 6h limit (built-in token;
  no PAT). The hourly cron on it is only a watchdog. If predictions go stale,
  check that a Ticker run is in progress.

- `nightly-lightweight-retrain.yml` — 05:00 UTC, model-only refresh + ledger
  export + **v17 consensus update/train + scoreboard**; no coverage-report
  ownership. consensus training refuses to run if the newest official high is
  >4 days old (so "stopped learning" opens an issue instead of passing).
- `retrain-model.yml` — heavy retrain at 05:15 UTC (15 min after nightly, on
  purpose). Both share concurrency group `model-training` (no-cancel) because
  they write the SAME model files — they used to fire at the same hour and
  race on git push, silently discarding the loser's models.
- All main workflows have a `notify-failure` job that opens/comments a GitHub
  issue labeled `workflow-failure`. Keep that when editing workflows — 26
  `continue-on-error` steps mean red runs are otherwise invisible.
- Append-only log CSVs use `merge=union` in `.gitattributes` so concurrent
  workflow appends merge instead of one side being dropped.

## Recent firefighting

2026-12-01 (full review — "is it predicting the Kalshi bucket?"):
- v16 never served; production lost to AccuWeather and NWS → v17 consensus.
- Kalshi edge buckets dropped since `subtitle` went null → strike-field parsing.
- Canonical bucket stored as raw 1°F bin (wrong parity ~46% of days); pick with
  0% confidence when no mass aligned; banker's rounding → all fixed.
- Scores patched onto 1 of ~8 rows/date and exported from an arbitrary one
  (NYC: 2 scored days of ~210) → fan-out patch + self-scoring ledger.
- A transient Supabase read error could re-canonicalise mid-day → guarded.
- Push-retry loops exited 0 after 5 failures; logger skipped LA + the CSV
  commit on any NYC step failure; two dead v13 workflows removed.
- NOT fixed (need Supabase/product decisions): `prediction_logs` is readable
  with the public anon key (paywall is client-side only); D0 and D+1 rows share
  idempotency keys; `is_canonical` is rewritten False by later writes.

2026-07-25 (full audit — "1 year of data" review):
- Ground truth was wrong (grid temps, mean 2.1°F off) → `backfill_official_actuals.py`.
- LAX had NO historical HRRR → v16 skipped nightly for ~3 months, stale
  legacy direct model from 05-02 → HRRR backfill (168 → 1581 rows) + retrain.
- v16 CV leaked same-date intraday rows across folds → date-grouped CV.
- Production predictions were unlogged since 2025-12-18 (snapshot logger died);
  on the last measurable 67 days (Oct–Dec 2025) ML LOST to NWS day-before by
  ~0.18°F MAE → predictions ledger + production_report.py.
- Kalshi WIN/MISS scoring could false-WIN via bucket-label low-edge shortcut →
  center-temp strict same-bucket scoring (`_score_bucket`).
- `backfill_multimodel_history.py` used downtown-LA coords for "lax" → now
  reads `city_config` (KLAX airport).

2026-05-02:
- PR #41: removed leaky archive `obs_latest_temp` (was within 1°F of actual_high on 37% of training rows).
- PR #42: 3-phase moat — residual v16 + BL safeguard 4yr coverage + workflow backfills.
- PR #43: HOTFIX for 122°F production bug — inference now self-describes via metadata.
- PR #44: reset LAX v14 baseline (truthful drop after PR #41 removed leakage).
