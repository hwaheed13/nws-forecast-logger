"""v17 consensus model — wiring and invariants (2026-12).

These are not accuracy tests (the nightly walk-forward gate in
consensus_model.train does that). They pin the properties whose violation
produced the production bugs this model replaced:
  - the served point must be explainable by its own inputs (no 122°F class),
  - probabilities form a distribution centred on the point,
  - the SAME code path scores history and serves live (no train/serve skew),
  - missing sources degrade, never crash or fabricate.
"""
import math

import numpy as np
import pandas as pd
import pytest

import consensus_model as cm


@pytest.fixture(scope="module")
def hist():
    """Synthetic 700-day history: truth = seasonal signal; each source = truth
    + its own bias + noise. One source (m_ecmwf) carries a +5°F bias, as the
    real ECMWF grid cell does at KLAX."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-06-01", periods=700, freq="D")
    truth = 60 + 20 * np.sin(2 * np.pi * (idx.dayofyear - 110) / 365.25) + rng.normal(0, 4, len(idx))
    h = pd.DataFrame(index=idx)
    spec = {"m_hrrr": (-0.5, 2.5), "m_nbm": (0.2, 2.0), "m_gfs": (0.8, 2.8),
            "m_ecmwf": (5.0, 2.2), "m_icon": (-0.3, 1.9), "m_gem": (1.0, 2.6)}
    for c, (b, sd) in spec.items():
        h[c] = truth + b + rng.normal(0, sd, len(idx))
    h["nws_d1"] = np.round(truth + rng.normal(0, 2.1, len(idx)))
    h["accu_d1"] = np.round(truth - 0.4 + rng.normal(0, 1.7, len(idx)))
    h.loc[idx[:350], ["nws_d1", "accu_d1"]] = np.nan      # logs start late
    h["actual"] = np.round(truth)
    return h


@pytest.fixture(scope="module")
def bundle(hist):
    wf = cm.walk_forward(hist, days=200)
    core = cm.fit_core(hist)
    return {"version": cm.VERSION, "core": core, "sigma": cm._fit_sigma(wf),
            "stack_weights": cm._stack_weights(wf[cm.COMPONENTS].sub(wf["actual"], axis=0)),
            "wf": wf}


def test_walk_forward_is_out_of_sample_and_beats_inputs(hist, bundle):
    wf = bundle["wf"][bundle["wf"]["stack_warm"]]
    mae = (wf["stack"] - wf["actual"]).abs().mean()
    # A blend of six noisy sources must beat every single one of them.
    for c in ("m_hrrr", "m_nbm", "m_icon"):
        assert mae < (hist[c] - hist["actual"]).reindex(wf.index).abs().mean()
    assert mae < (wf["accu_d1"] - wf["actual"]).abs().mean()


def test_biased_source_is_debiased_not_trusted(bundle):
    assert bundle["core"]["anchor"]["bias"]["m_ecmwf"] == pytest.approx(5.0, abs=1.0)


def test_prediction_stays_inside_its_inputs(hist, bundle, monkeypatch):
    monkeypatch.setitem(cm._BUNDLE_CACHE, "nyc", bundle)
    live = {c: 70.0 + i for i, c in enumerate(bundle["core"]["model_cols"])}
    out = cm.predict("nyc", "2026-05-01", nws=72, accu=71, live=live)
    assert out is not None and out["version"] == cm.VERSION
    assert min(live.values()) - 6 <= out["center"] <= max(live.values()) + 6


def test_too_few_models_abstains(bundle, monkeypatch):
    monkeypatch.setitem(cm._BUNDLE_CACHE, "nyc", bundle)
    assert cm.predict("nyc", "2026-05-01", nws=72, accu=71, live={"m_hrrr": 70.0}) is None


def test_public_forecasts_are_optional(bundle, monkeypatch):
    monkeypatch.setitem(cm._BUNDLE_CACHE, "nyc", bundle)
    live = {c: 70.0 for c in bundle["core"]["model_cols"]}
    out = cm.predict("nyc", "2026-05-01", nws=None, accu=None, live=live)
    assert out is not None and math.isfinite(out["center"])


def test_probabilities_are_a_distribution_centred_on_the_point(bundle):
    for center in (46.5, 71.2, 88.9):
        p = cm.int_probs(bundle["sigma"], center, 2.0)
        assert sum(p.values()) == pytest.approx(1.0, abs=1e-6)
        mean = sum(t * v for t, v in p.items())
        assert abs(mean - center) < 1.0
        mode = max(p, key=p.get)
        assert abs(mode - center) <= 1.0          # v16's mode sat 1–3°F off


def test_wider_spread_never_narrows_the_distribution(bundle):
    tight = max(cm.int_probs(bundle["sigma"], 70.0, 0.5).values())
    wide = max(cm.int_probs(bundle["sigma"], 70.0, 6.0).values())
    assert wide <= tight + 1e-9


def test_1f_labels_match_codebase_convention(bundle):
    labels = cm.bucket_probs_1f(bundle["sigma"], 70.0, 2.0)
    assert "70-71" in labels                       # "N-(N+1)" means high == N
    assert all(int(k.split("-")[1]) - int(k.split("-")[0]) == 1 for k in labels)


def test_best_2f_bucket_respects_the_days_grid():
    probs = {48: 0.2, 49: 0.3, 50: 0.3, 51: 0.2}
    assert cm.best_2f_bucket(probs, 0) in ((48, 0.5), (50, 0.5))
    lo, p = cm.best_2f_bucket(probs, 1)            # grid 47-48 | 49-50 | 51-52
    assert (lo, round(p, 6)) == (49, 0.6)
