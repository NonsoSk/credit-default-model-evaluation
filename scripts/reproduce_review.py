"""Rebuild the model evaluation under review, then score it on a later vintage.

review/evaluation_under_review.md describes its method closely enough to rebuild.
Step 1 rebuilds it exactly and recomputes every figure it reports. Step 2 applies
the same recipe the way a lender would have to use it: fitted on loans issued up
to 2014 and scored on 2015, the test vintage of the main evaluation.

Runs after the main test stage. Results go to outputs/review.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from creditmodel import data as D
from creditmodel import evaluation as E
from creditmodel.pipeline import write

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "loans.parquet"
OUTPUTS = ROOT / "outputs"
SEED = 42  # the document's own seed

FEATURES = [
    "income",
    "dti",
    "loan_amount",
    "fico",
    "emp_years",
    "purpose",
    "home_ownership",
    "state",
    "zip3",
    "has_desc",
]
CATEGORICAL = ["purpose", "home_ownership", "state", "zip3"]
PARAMS = {
    "objective": "binary",
    "is_unbalance": True,  # the document's "class balancing"
    "learning_rate": 0.1,
    "num_leaves": 63,
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
}
ROUNDS = 300


def matrix(frame: pd.DataFrame, features: list[str], levels: dict[str, list[str]]) -> pd.DataFrame:
    x = frame[features].copy()
    for col in levels:
        values = x[col].fillna("missing").astype(str)
        x[col] = pd.Categorical(values.where(values.isin(levels[col])), categories=levels[col])
    if "has_desc" in x:
        x["has_desc"] = x["has_desc"].astype(int)
    return x


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str] = FEATURES):
    levels = {
        c: sorted(train[c].fillna("missing").astype(str).unique())
        for c in CATEGORICAL
        if c in features
    }
    booster = lgb.train(
        PARAMS,
        lgb.Dataset(matrix(train, features, levels), label=train[D.TARGET]),
        num_boost_round=ROUNDS,
    )
    return booster, booster.predict(matrix(test, features, levels))


def threshold_metrics(y: np.ndarray, p: np.ndarray, cut: float = 0.5) -> dict:
    pred = p >= cut
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "accuracy": float(np.mean(pred == y)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
        "flagged_share": float(pred.mean()),
        "accuracy_approve_all": float(np.mean(y == 0)),
    }


def main() -> None:
    every = D.load_years(PROCESSED, 2007, 2018)

    # Step 1: the document's evaluation. All vintages, random 80/20 split.
    rng = np.random.default_rng(SEED)
    is_test = rng.random(len(every)) < 0.2
    booster, p = fit_predict(every[~is_test], every[is_test])
    y = every.loc[is_test, D.TARGET].to_numpy()
    gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values(
        ascending=False
    )
    share_late = float((every["year"] >= 2016).mean())
    late_rate = float(every.loc[every["year"] >= 2018, D.TARGET].mean())

    document = {
        "n_loans": int(len(every)),
        "n_test": int(is_test.sum()),
        "share_2016_2018": share_late,
        "default_rate_2018": late_rate,
        "auc": E.auc(y, p),
        **threshold_metrics(y, p),
        "mean_predicted": float(p.mean()),
        "default_rate": float(y.mean()),
        "gain_share": (gain / gain.sum()).round(4).to_dict(),
        "gain_rank": list(gain.index),
    }

    # Step 2: the same recipe as a lender would use it. Fit on loans issued to
    # 2014, score the 2015 vintage.
    train = D.load_years(PROCESSED, 2007, 2014)
    later = D.load_split(PROCESSED, "test", unlock_test=True)
    _, p_later = fit_predict(train, later)
    y_later = later[D.TARGET].to_numpy()
    test_json = json.loads((OUTPUTS / "test.json").read_text())
    chosen = test_json["chosen"]
    as_used = {
        "auc": E.auc(y_later, p_later),
        **threshold_metrics(y_later, p_later),
        "mean_predicted": float(p_later.mean()),
        "default_rate": float(y_later.mean()),
        "auc_chosen_model": test_json["summary"][chosen]["recalibrated"]["auc"],
        "auc_fico_only": test_json["summary"]["fico_only"]["recalibrated"]["auc"],
    }

    # Without geography and the description flag, on the same random split:
    # how much of the document's AUC comes from them.
    reduced = [f for f in FEATURES if f not in ("state", "zip3", "has_desc")]
    _, p_reduced = fit_predict(every[~is_test], every[is_test], reduced)
    document["auc_without_geography_and_desc"] = E.auc(y, p_reduced)

    # Random split versus vintage: the description flag mostly tells the year.
    desc_by_year = every.groupby("year")["has_desc"].mean().round(4).to_dict()
    result = {"document": document, "as_used": as_used, "desc_share_by_year": desc_by_year}
    write(OUTPUTS / "review.json", result)
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
