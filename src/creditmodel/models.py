"""The three candidate models and Platt recalibration.

Every model is fitted on the training vintages only. Transformations that learn
from data (clipping bounds, imputation values, spline knots, category levels) are
learned there too, so nothing about later vintages leaks into the fit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .data import TARGET

SEED = 20260417
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

NUMERIC = ["log_income", "dti", "log_loan_amount", "loan_to_income", "fico", "emp_years"]
CATEGORICAL = ["purpose", "home_ownership"]
GEOGRAPHY = ["state"]  # sensitivity only; not in the recommended model
CLIP_QUANTILES = (0.001, 0.999)

MODEL_LABELS = {
    "fico_only": "FICO only",
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------


@dataclass
class Prep:
    """Bounds, fill values and category levels learned on the training vintages."""

    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    fill: dict[str, float] = field(default_factory=dict)
    levels: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def fit(cls, frame: pd.DataFrame, categorical=CATEGORICAL + GEOGRAPHY) -> Prep:
        prep = cls()
        base = _base(frame)
        for col in NUMERIC:
            lo, hi = base[col].quantile(CLIP_QUANTILES).to_numpy()
            prep.bounds[col] = (float(lo), float(hi))
            prep.fill[col] = float(base[col].median())
        for col in categorical:
            counts = frame[col].astype(str).value_counts()
            prep.levels[col] = sorted(counts.index.tolist())
        return prep

    def transform(self, frame: pd.DataFrame, impute: bool) -> pd.DataFrame:
        base = _base(frame)
        out = pd.DataFrame(index=frame.index)
        for col in NUMERIC:
            lo, hi = self.bounds[col]
            values = base[col].clip(lo, hi)
            if impute:
                out[f"{col}_missing"] = values.isna().astype(float)
                values = values.fillna(self.fill[col])
            out[col] = values
        for col, levels in self.levels.items():
            values = frame[col].astype(str)
            categories = levels if "other" in levels else [*levels, "other"]
            out[col] = pd.Categorical(values.where(values.isin(levels), "other"), categories)
        return out


def _base(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "log_income": np.log(frame["income"]),
            "dti": frame["dti"],
            "log_loan_amount": np.log(frame["loan_amount"]),
            "loan_to_income": frame["loan_to_income"],
            "fico": frame["fico"],
            "emp_years": frame["emp_years"],
        },
        index=frame.index,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class FicoOnly:
    """Logistic regression on FICO alone: what a lender has without a model."""

    name = "fico_only"

    def fit(self, frame: pd.DataFrame) -> FicoOnly:
        self.prep = Prep.fit(frame)
        x = self.prep.transform(frame, impute=True)[["fico"]]
        self.model = LogisticRegression(C=1e6, max_iter=1000).fit(x, frame[TARGET])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.prep.transform(frame, impute=True)[["fico"]]
        return self.model.predict_proba(x)[:, 1]


class Logistic:
    """Splines on the numeric features, one-hot categories, L2 penalty.

    `n_knots=0` gives linear terms (after clipping and scaling), for comparison.
    """

    name = "logistic"

    def __init__(
        self,
        C: float = 1.0,
        n_knots: int = 5,
        geography: bool = False,
        exclude: tuple[str, ...] = (),
    ):
        self.C = C
        self.n_knots = n_knots
        self.geography = geography
        self.exclude = exclude

    def _spline_columns(self) -> list[str]:
        return [c for c in NUMERIC if c not in self.exclude]

    def _columns(self) -> tuple[list[str], list[str]]:
        cats = [c for c in CATEGORICAL if c not in self.exclude]
        cats += GEOGRAPHY if self.geography else []
        flags = [f"{c}_missing" for c in ("dti", "emp_years") if c not in self.exclude]
        return self._spline_columns() + flags, cats

    def fit(self, frame: pd.DataFrame) -> Logistic:
        self.prep = Prep.fit(frame)
        x = self.prep.transform(frame, impute=True)
        nums, cats = self._columns()
        spline_cols = self._spline_columns()
        flag_cols = [c for c in nums if c.endswith("_missing")]
        transformer = ColumnTransformer(
            [
                (
                    "splines",
                    Pipeline(
                        [
                            ("scale", StandardScaler()),
                            (
                                "spline",
                                SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile")
                                if self.n_knots
                                else "passthrough",
                            ),
                        ]
                    ),
                    spline_cols,
                ),
                ("flags", "passthrough", flag_cols),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=200, sparse_output=False),
                    cats,
                ),
            ]
        )
        self.pipeline = Pipeline(
            [
                ("features", transformer),
                ("model", LogisticRegression(C=self.C, max_iter=3000, tol=1e-6)),
            ]
        )
        self.pipeline.fit(x[nums + cats].astype({c: str for c in cats}), frame[TARGET])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        nums, cats = self._columns()
        x = self.prep.transform(frame, impute=True)
        return self.pipeline.predict_proba(x[nums + cats].astype({c: str for c in cats}))[:, 1]


LGB_FIXED = {
    "objective": "binary",
    "learning_rate": 0.05,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
}
# Higher FICO and income lower risk; higher debt-to-income raises it.
MONOTONE = {"fico": -1, "log_income": -1, "dti": 1}


class LightGBM:
    name = "lightgbm"

    def __init__(
        self,
        num_leaves: int = 31,
        min_child_samples: int = 500,
        num_rounds: int = 500,
        geography: bool = False,
    ):
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.num_rounds = num_rounds
        self.geography = geography

    def _x(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = self.prep.transform(frame, impute=False)
        cats = CATEGORICAL + (GEOGRAPHY if self.geography else [])
        return x[NUMERIC + cats]

    def fit(self, frame: pd.DataFrame, valid: pd.DataFrame | None = None) -> LightGBM:
        self.prep = Prep.fit(frame)
        x = self._x(frame)
        params = {
            **LGB_FIXED,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "monotone_constraints": [MONOTONE.get(c, 0) for c in x.columns],
            "num_threads": N_JOBS,
        }
        dtrain = lgb.Dataset(x, label=frame[TARGET])
        self.booster = lgb.train(params, dtrain, num_boost_round=self.num_rounds)
        return self

    def predict(self, frame: pd.DataFrame, num_rounds: int | None = None) -> np.ndarray:
        return self.booster.predict(self._x(frame), num_iteration=num_rounds)


# ---------------------------------------------------------------------------
# Recalibration
# ---------------------------------------------------------------------------


class Platt:
    """Logistic recalibration on the logit of the model's probability."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> Platt:
        self.model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        self.intercept = float(self.model.intercept_[0])
        self.slope = float(self.model.coef_[0, 0])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(logit(p)[:, None])[:, 1]
