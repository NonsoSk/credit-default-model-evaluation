"""Measures of ranking, calibration, use and stability.

All functions take outcomes `y` (0/1) and predicted default probabilities `p`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from .models import logit

# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def auc(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    """ROC AUC (Mann-Whitney), with optional integer case weights; ties count half."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    order = np.argsort(p, kind="mergesort")
    return _auc_ordered(y[order], p[order], w[order])


def _auc_ordered(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    neg = w * (y == 0)
    pos = w * (y == 1)
    # group tied scores
    boundaries = np.flatnonzero(np.diff(p)) + 1
    starts = np.concatenate([[0], boundaries])
    neg_g = np.add.reduceat(neg, starts)
    pos_g = np.add.reduceat(pos, starts)
    neg_below = np.cumsum(neg_g) - neg_g
    numerator = np.sum(pos_g * (neg_below + 0.5 * neg_g))
    return float(numerator / (pos.sum() * neg.sum()))


def gini(a: float) -> float:
    return 2 * a - 1


def ks(y: np.ndarray, p: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between score distributions of the two classes."""
    return float(stats.ks_2samp(p[y == 1], p[y == 0]).statistic)


def bootstrap_auc(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 20260417,
) -> dict:
    """Paired bootstrap over loans: AUC of each model and every pairwise difference
    on the same resamples. Returns percentile intervals."""
    rng = np.random.default_rng(seed)
    n = len(y)
    names = list(scores)
    orders = {k: np.argsort(v, kind="mergesort") for k, v in scores.items()}
    sorted_y = {k: y[o] for k, o in orders.items()}
    sorted_p = {k: scores[k][o] for k, o in orders.items()}
    draws = {k: np.empty(n_boot) for k in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k in names:
            draws[k][b] = _auc_ordered(sorted_y[k], sorted_p[k], w[orders[k]])
    out = {"n_boot": n_boot, "auc": {}, "difference": {}}
    for k in names:
        out["auc"][k] = {
            "estimate": auc(y, scores[k]),
            "lower": float(np.quantile(draws[k], 0.025)),
            "upper": float(np.quantile(draws[k], 0.975)),
        }
    for i, a in enumerate(names):
        for b_name in names[i + 1 :]:
            d = draws[b_name] - draws[a]
            out["difference"][f"{b_name}-{a}"] = {
                "estimate": out["auc"][b_name]["estimate"] - out["auc"][a]["estimate"],
                "lower": float(np.quantile(d, 0.025)),
                "upper": float(np.quantile(d, 0.975)),
            }
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def brier_decomposition(y: np.ndarray, p: np.ndarray, n_bins: int = 20) -> dict:
    """Murphy decomposition on quantile bins: reliability (lower is better),
    resolution (higher is better) and uncertainty (base rate only)."""
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    frame = pd.DataFrame({"y": y, "p": p, "bin": bins})
    g = frame.groupby("bin").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    base = y.mean()
    weight = g["n"] / len(y)
    return {
        "reliability": float(np.sum(weight * (g["pred"] - g["obs"]) ** 2)),
        "resolution": float(np.sum(weight * (g["obs"] - base) ** 2)),
        "uncertainty": float(base * (1 - base)),
    }


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> dict:
    """Slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large,
    the intercept with logit(p) as an offset (slope fixed at 1). Ideal: 0 and 1."""
    z = logit(p)
    slope_model = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    # intercept with offset: solve for a in mean(expit(a + z)) = mean(y) by Newton steps
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + z)))
        grad = np.sum(y - q)
        hess = np.sum(q * (1 - q))
        step = grad / hess
        a += step
        if abs(step) < 1e-10:
            break
    return {"intercept": float(a), "slope": float(slope_model.coef_[0, 0])}


def decile_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Observed and predicted default rate by decile of predicted risk (1 = lowest)."""
    bins = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False) + 1
    frame = pd.DataFrame({"y": y, "p": p, "decile": bins.to_numpy()})
    g = frame.groupby("decile").agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")
    )
    g["min_score"] = frame.groupby("decile")["p"].min()
    g["max_score"] = frame.groupby("decile")["p"].max()
    return g.reset_index()


# ---------------------------------------------------------------------------
# Use
# ---------------------------------------------------------------------------


def acceptance_curve(y: np.ndarray, p: np.ndarray, rates=None) -> pd.DataFrame:
    """Default rate among approved loans when the lowest-risk share is approved."""
    rates = np.round(np.arange(0.5, 1.0001, 0.05), 2) if rates is None else np.asarray(rates)
    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    cum = np.cumsum(y_sorted)
    n = len(y)
    rows = []
    for r in rates:
        k = int(round(r * n))
        rows.append(
            {
                "approval_rate": float(r),
                "approved": k,
                "default_rate_approved": float(cum[k - 1] / k),
                "defaults_avoided_share": float(1 - cum[k - 1] / cum[-1]),
                "cutoff": float(p[order][k - 1]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population stability index with bins from quantiles of `expected`.
    Rules of thumb: below 0.1 stable, 0.1 to 0.25 some shift, above 0.25 large."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    def shares(x):
        counts = np.histogram(x[~np.isnan(x)], bins=edges)[0].astype(float)
        counts = np.append(counts, np.isnan(x).sum())
        return np.clip(counts / counts.sum(), 1e-6, None)

    e, a = shares(expected), shares(actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    levels = sorted(set(expected.astype(str)) | set(actual.astype(str)))
    e = expected.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0)
    a = actual.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0)
    e, a = np.clip(e.to_numpy(), 1e-6, None), np.clip(a.to_numpy(), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    cal = calibration_intercept_slope(y, p)
    a = auc(y, p)
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "auc": a,
        "gini": gini(a),
        "ks": ks(y, p),
        "brier": brier(y, p),
        **{f"brier_{k}": v for k, v in brier_decomposition(y, p).items()},
        "calibration_intercept": cal["intercept"],
        "calibration_slope": cal["slope"],
    }


def by_group(y: np.ndarray, p: np.ndarray, groups: pd.Series, min_n: int = 2000) -> pd.DataFrame:
    rows = []
    for g, idx in pd.Series(np.arange(len(y))).groupby(groups.to_numpy()):
        idx = idx.to_numpy()
        if len(idx) < min_n or y[idx].min() == y[idx].max():
            continue
        rows.append(
            {
                "group": str(g),
                "n": len(idx),
                "default_rate": float(y[idx].mean()),
                "mean_predicted": float(p[idx].mean()),
                "auc": auc(y[idx], p[idx]),
            }
        )
    return pd.DataFrame(rows)
