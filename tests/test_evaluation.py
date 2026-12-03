import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from creditmodel import evaluation as E


@pytest.fixture
def scores():
    rng = np.random.default_rng(5)
    n = 4000
    y = rng.binomial(1, 0.2, n)
    p = np.clip(0.2 + 0.15 * (y - 0.2) + rng.normal(0, 0.1, n), 0.01, 0.99)
    return y, p


def test_auc_matches_sklearn_including_ties(scores):
    y, p = scores
    p_tied = np.round(p, 2)
    assert E.auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert E.auc(y, p_tied) == pytest.approx(roc_auc_score(y, p_tied))


def test_weighted_auc_equals_auc_on_repeated_rows(scores):
    y, p = scores
    w = np.random.default_rng(1).integers(0, 3, len(y))
    expanded_y, expanded_p = np.repeat(y, w), np.repeat(p, w)
    assert E.auc(y, p, w) == pytest.approx(roc_auc_score(expanded_y, expanded_p))


def test_bootstrap_difference_of_identical_scores_is_zero(scores):
    y, p = scores
    out = E.bootstrap_auc(y, {"a": p, "b": p.copy()}, n_boot=50)
    d = out["difference"]["b-a"]
    assert d["estimate"] == 0 and d["lower"] == 0 and d["upper"] == 0


def test_bootstrap_interval_contains_estimate(scores):
    y, p = scores
    out = E.bootstrap_auc(y, {"a": p}, n_boot=200)
    a = out["auc"]["a"]
    assert a["lower"] < a["estimate"] < a["upper"]


def test_calibration_of_well_calibrated_scores():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.5, 200_000)
    y = rng.binomial(1, p)
    cal = E.calibration_intercept_slope(y, p)
    assert cal["intercept"] == pytest.approx(0, abs=0.02)
    assert cal["slope"] == pytest.approx(1, abs=0.03)


def test_intercept_detects_under_prediction():
    rng = np.random.default_rng(3)
    p_true = rng.uniform(0.05, 0.5, 100_000)
    y = rng.binomial(1, p_true)
    cal = E.calibration_intercept_slope(y, p_true * 0.8)
    assert cal["intercept"] > 0.1


def test_brier_decomposition_adds_up_approximately(scores):
    y, p = scores
    d = E.brier_decomposition(y, p, n_bins=50)
    assert E.brier(y, p) == pytest.approx(
        d["reliability"] - d["resolution"] + d["uncertainty"], abs=0.003
    )


def test_acceptance_curve_ends_at_base_rate(scores):
    y, p = scores
    curve = E.acceptance_curve(y, p)
    assert curve.iloc[-1]["default_rate_approved"] == pytest.approx(y.mean())
    assert curve["default_rate_approved"].is_monotonic_increasing


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 50_000)
    assert E.psi(a, rng.normal(0, 1, 50_000)) < 0.01
    assert E.psi(a, rng.normal(1, 1, 50_000)) > 0.25


def test_psi_categorical():
    a = pd.Series(["x"] * 50 + ["y"] * 50)
    assert E.psi_categorical(a, a) == 0
    assert E.psi_categorical(a, pd.Series(["x"] * 90 + ["y"] * 10)) > 0.25


def test_decile_table_has_ten_rows(scores):
    y, p = scores
    table = E.decile_table(y, p)
    assert len(table) == 10 and table["n"].sum() == len(y)
