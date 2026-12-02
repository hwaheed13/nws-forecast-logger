"""Bucket scoring against Kalshi market structure.

Moved VERBATIM from prediction_writer.py in renovation Phase 2 (2026-07-26).
prediction_writer imports these names from here — behavior is frozen by
tests/test_golden_scoring.py. Public aliases without the underscore are the
package-native API; the underscored names remain for legacy call sites.
"""
from __future__ import annotations

import json
import math
from typing import Optional


def round_half_up(x: float) -> int:
    """Deterministic x.5 → up. Python's round() is banker's rounding
    (46.5 → 46, 47.5 → 48), which put x.5 centers in different buckets than
    the JS frontend's Math.round and flipped WIN/MISS on boundary days."""
    return int(math.floor(float(x) + 0.5))


def bucket_contains(label: str, temp_int: int) -> Optional[bool]:
    """Does Kalshi bucket `label` ("48-49", "<=47", ">=56") contain temp_int?
    None if the label is unparseable."""
    try:
        if label.startswith(">="):
            return temp_int >= int(label[2:])
        if label.startswith("<="):
            return temp_int <= int(label[2:])
        lo, hi = label.split("-")
        return int(lo) <= temp_int <= int(hi)
    except (ValueError, AttributeError):
        return None


def _find_kalshi_bucket_for_temp(predicted_temp: float, kalshi_buckets: dict) -> Optional[str]:
    """
    Given a predicted temperature, find which Kalshi bucket contains it.

    Kalshi buckets change daily. Structure is always:
      - "<=X" (lower edge: X and below)
      - "A-B" (range: covers integer temps A through B inclusive)
      - ">=Y" (upper edge: Y and above)

    The predicted_temp is rounded to nearest integer, then we find
    which bucket that integer falls into.
    """
    temp_int = round_half_up(predicted_temp)

    for label in kalshi_buckets:
        # Upper edge: ">=70" means 70 and above
        if label.startswith(">="):
            try:
                threshold = int(label[2:])
                if temp_int >= threshold:
                    return label
            except ValueError:
                continue

        # Lower edge: "<=47" means 47 and below
        elif label.startswith("<="):
            try:
                threshold = int(label[2:])
                if temp_int <= threshold:
                    return label
            except ValueError:
                continue

        # Standard range: "68-69" means integer temps 68 and 69
        elif "-" in label:
            parts = label.split("-")
            if len(parts) == 2:
                try:
                    lo, hi = int(parts[0]), int(parts[1])
                    if lo <= temp_int <= hi:
                        return label
                except ValueError:
                    continue

    return None


def _bucket_center_temp(ml_bucket: str) -> Optional[float]:
    """Best-effort center temp implied by an ML bucket label.

    Used only when an explicit center (ml_f / ml_f_canonical) isn't passed.
    "86-87" → 86.5 ; "<=47" → 47 ; ">=70" → 70.
    """
    if not ml_bucket:
        return None
    try:
        if "-" in ml_bucket and not ml_bucket.startswith(("<=", ">=")):
            lo, hi = ml_bucket.split("-")
            return (float(lo) + float(hi)) / 2.0
        if ml_bucket.startswith("<="):
            return float(ml_bucket[2:])
        if ml_bucket.startswith(">="):
            return float(ml_bucket[2:])
    except (ValueError, TypeError):
        return None
    return None


def _snapshot_parity(mkt: dict) -> Optional[int]:
    """Low-edge parity (0/1) of the 2°F range buckets in a market snapshot."""
    for label in mkt:
        if "-" in label and not label.startswith(("<=", ">=")):
            try:
                lo, hi = label.split("-")
                if int(hi) - int(lo) == 1:
                    return int(lo) % 2
            except ValueError:
                continue
    return None


def _score_bucket(ml_bucket: str, actual_int: int, kalshi_snapshot_raw,
                  ml_center: Optional[float] = None) -> bool:
    """Return True (WIN) iff the actual high lands in the SAME Kalshi bucket
    the model bet on.

    A Kalshi bet is: "the predicted center temp picks one bucket; you win if
    the settled high falls in that bucket." So scoring must mirror exactly how
    the live dashboard chooses the bucket — `_find_kalshi_bucket_for_temp(ml_f)`
    — and check whether the actual maps to that same bucket.

    The old implementation derived the ML bucket from the label's LOW EDGE,
    added a label-string shortcut, and OR'd two mapping attempts. That could
    return a match even when the predicted center and the actual were many
    degrees apart (e.g. 6/07: center 86.5°F, actual 81°F scored WIN). Using
    the center temp on BOTH sides removes that whole class of false wins.

    `ml_center` (ml_f_canonical or ml_f) is preferred; if absent we fall back
    to the bucket label's implied midpoint.
    """
    center = ml_center if ml_center is not None else _bucket_center_temp(ml_bucket)

    mkt = None
    if kalshi_snapshot_raw:
        try:
            mkt = (json.loads(kalshi_snapshot_raw)
                   if isinstance(kalshi_snapshot_raw, str) else kalshi_snapshot_raw)
        except Exception:
            mkt = None

    if mkt:
        # 1. The stored pick IS a listed Kalshi bucket → grade the pick itself.
        #    (The displayed bucket is the max-probability bucket, which can
        #    legitimately differ from the bucket holding the point estimate —
        #    e.g. center 46.5 between two buckets. Grading the center instead
        #    scored a bucket the user never saw: LAX 2026-11-05 stored "79-80",
        #    actual 78, scored WIN.)
        if ml_bucket in mkt:
            hit = bucket_contains(ml_bucket, int(actual_int))
            if hit is not None:
                return hit
        # 2. Legacy rows whose stored label is the raw 1°F model bin: map the
        #    center temp and the actual into the market structure.
        if center is not None:
            actual_kalshi = _find_kalshi_bucket_for_temp(float(actual_int), mkt)
            ml_kalshi = _find_kalshi_bucket_for_temp(float(center), mkt)
            if actual_kalshi is not None and ml_kalshi is not None:
                return ml_kalshi == actual_kalshi
            # 3. Partial snapshot (edge buckets were dropped by the 2026 label
            #    parsing bug): rebuild the 2°F grid from the listed ranges'
            #    parity. Never fall through to the inclusive check on a raw
            #    1°F label — "65-66" means high=65, and reading it as {65,66}
            #    manufactured false WINs.
            parity = _snapshot_parity(mkt)
            if parity is not None:
                c = round_half_up(center)
                return (c - parity) // 2 == (int(actual_int) - parity) // 2

    # Fallback: direct bucket check (no usable Kalshi snapshot).
    # Kalshi "68-69" covers both 68°F and 69°F — inclusive on both ends.
    if ml_bucket.startswith("<="):
        try: return actual_int <= int(ml_bucket[2:])
        except ValueError: return False
    elif ml_bucket.startswith(">="):
        try: return actual_int >= int(ml_bucket[2:])
        except ValueError: return False
    elif "-" in ml_bucket:
        parts = ml_bucket.split("-")
        if len(parts) == 2:
            try:
                lo, hi = int(parts[0]), int(parts[1])
                return lo <= actual_int <= hi
            except ValueError: pass
    return False


# Package-native names (new code should use these).
find_kalshi_bucket_for_temp = _find_kalshi_bucket_for_temp
bucket_center_temp = _bucket_center_temp
score_bucket = _score_bucket
snapshot_parity = _snapshot_parity
