"""Kalshi market structure — parsing, mapping, scoring (2026-12 audit fixes)."""
import prediction_writer as pw
from nwslogger.score import settle

# Verbatim shape of the live API on 2026-12-01 (subtitle is null).
LIVE = [
    {"title": "Will the maximum temperature be 52-53° on Dec 2, 2026?", "subtitle": None,
     "yes_sub_title": "52° to 53°", "strike_type": "between", "floor_strike": 52, "cap_strike": 53},
    {"title": "Will the maximum temperature be >55° on Dec 2, 2026?", "subtitle": None,
     "yes_sub_title": "56° or above", "strike_type": "greater", "floor_strike": 55, "cap_strike": None},
    {"title": "Will the maximum temperature be <48° on Dec 2, 2026?", "subtitle": None,
     "yes_sub_title": "47° or below", "strike_type": "less", "floor_strike": None, "cap_strike": 48},
]


def test_edge_buckets_parse_from_strikes():
    assert [pw._kalshi_bucket_from_market(m) for m in LIVE] == ["52-53", ">=56", "<=47"]


def test_edge_buckets_parse_from_title_alone():
    # The regression: subtitle=None fell back to the title, which matched no
    # pattern, so both edge markets were dropped for months.
    assert pw._parse_kalshi_bucket(LIVE[1]["title"]) == ">=56"
    assert pw._parse_kalshi_bucket(LIVE[2]["title"]) == "<=47"
    assert pw._parse_kalshi_bucket(LIVE[0]["title"]) == "52-53"


def test_rounding_is_half_up_not_bankers():
    mkt = {"<=45": 0, "46-47": 0, "48-49": 0, ">=50": 0}
    assert settle.round_half_up(46.5) == 47 and settle.round_half_up(47.5) == 48
    assert pw._find_kalshi_bucket_for_temp(45.5, mkt) == "46-47"     # round() gave 46 by luck…
    assert pw._find_kalshi_bucket_for_temp(49.5, mkt) == ">=50"      # …but 50 here, not 49→48-49


def test_zero_mass_never_picks_an_arbitrary_bucket():
    # Center far outside a PARTIAL snapshot: every listed bucket gets 0.
    probs = {"46-47": 0.5, "47-48": 0.5}
    best, conf, _ = pw._map_ml_to_kalshi_buckets(probs, {"56-57": 0.3, "58-59": 0.3})
    assert best is None and conf == 0.0


def test_scoring_grades_the_displayed_pick():
    mkt = {"<=75": 0, "76-77": 0, "78-79": 0, "80-81": 0, ">=82": 0}
    # Pick shown was 78-79; point estimate 79.6 rounds into 80-81. Actual 80.
    # The user saw (and would have bet) 78-79 → MISS, whatever the centre says.
    assert pw._score_bucket("78-79", 80, mkt, ml_center=79.6) is False
    assert pw._score_bucket("78-79", 79, mkt, ml_center=79.6) is True


def test_partial_snapshot_does_not_false_win_on_raw_label():
    # Legacy row: raw 1°F label "65-66" (= high 65), snapshot missing its edges.
    partial = {"66-67": 0, "68-69": 0}
    # centre 65.2 → grid bucket 64-65 ; actual 66 → 66-67. Inclusive reading of
    # the raw label would have called this a WIN.
    assert pw._score_bucket("65-66", 66, partial, ml_center=65.2) is False
    assert pw._score_bucket("65-66", 64, partial, ml_center=65.2) is True


def test_finalize_sets_canonical_to_a_real_kalshi_bucket():
    mkt = {"<=47": 0.1, "48-49": 0.4, "50-51": 0.4, ">=52": 0.1}
    ml = {"ml_f": 49.7, "ml_bucket": "49-50",
          "ml_bucket_probs": {"48-49": 0.2, "49-50": 0.3, "50-51": 0.3, "51-52": 0.2}}
    payload = {"ml_bucket": "50-51", "ml_bucket_canonical": "49-50"}   # raw bin pre-fix
    pw._finalize_kalshi_pick(payload, ml, mkt, True, "50-51")
    assert payload["ml_bucket_canonical"] in mkt
    assert payload["ml_bucket_canonical"] == payload["ml_bucket"]
