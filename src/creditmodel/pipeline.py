"""Stages of the evaluation, in the order the plan fixes.

1. tune        hyperparameters on the validation vintage (2014)
2. select      compare the tuned models on 2014 and apply the decision rule
3. sensitivity geography, recalibration method, linear terms (on 2014 only)
4. test        unlock 2015 and score every model once

Results go to `outputs/` as JSON; arrays of scores go to `outputs/*.npz`.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import data as D
from . import evaluation as E
from . import models as M

LR_GRID = {"C": (0.01, 0.1, 1.0, 10.0), "n_knots": (5, 8)}
LGB_GRID = {"num_leaves": (15, 31, 63), "min_child_samples": (200, 1000, 5000)}
LGB_ROUNDS = tuple(range(100, 1501, 100))
AUC_MARGIN = 0.01
N_BOOT = 2000
APPROVAL_POINT = 0.8
AMOUNT_BANDS = [0, 5_000, 10_000, 15_000, 20_000, 30_000, np.inf]
FICO_BANDS = [0, 680, 700, 720, 750, np.inf]


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def read(path: Path):
    return json.loads(Path(path).read_text())


class Context:
    def __init__(self, processed: Path, outputs: Path):
        self.processed = Path(processed)
        self.outputs = Path(outputs)
        self.outputs.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, pd.DataFrame] = {}

    def split(self, name: str, unlock_test: bool = False) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = D.load_split(self.processed, name, unlock_test)
        return self._cache[name]


# ---------------------------------------------------------------------------
# 1. Tuning
# ---------------------------------------------------------------------------


def tune(ctx: Context) -> dict:
    train, valid = ctx.split("train"), ctx.split("validation")
    y = valid[D.TARGET].to_numpy()
    lr_rows = []
    for C, knots in itertools.product(LR_GRID["C"], LR_GRID["n_knots"]):
        p = M.Logistic(C=C, n_knots=knots).fit(train).predict(valid)
        lr_rows.append({"C": C, "n_knots": knots, "auc": E.auc(y, p)})
        _log(f"logistic C={C} knots={knots} auc={lr_rows[-1]['auc']:.4f}")
    lgb_rows = []
    for leaves, child in itertools.product(LGB_GRID["num_leaves"], LGB_GRID["min_child_samples"]):
        model = M.LightGBM(leaves, child, max(LGB_ROUNDS)).fit(train)
        for rounds in LGB_ROUNDS:
            p = model.predict(valid, rounds)
            lgb_rows.append(
                {
                    "num_leaves": leaves,
                    "min_child_samples": child,
                    "num_rounds": rounds,
                    "auc": E.auc(y, p),
                }
            )
        best = max(
            r["auc"]
            for r in lgb_rows
            if r["num_leaves"] == leaves and r["min_child_samples"] == child
        )
        _log(f"lightgbm leaves={leaves} min_child={child} best auc={best:.4f}")
    lr_best = max(lr_rows, key=lambda r: r["auc"])
    lgb_best = max(lgb_rows, key=lambda r: r["auc"])
    result = {
        "logistic": {"C": lr_best["C"], "n_knots": lr_best["n_knots"]},
        "lightgbm": {k: lgb_best[k] for k in ("num_leaves", "min_child_samples", "num_rounds")},
        "logistic_grid": lr_rows,
        "lightgbm_grid": lgb_rows,
    }
    write(ctx.outputs / "tuning.json", result)
    return result


def build(name: str, tuning: dict, geography: bool = False):
    if name == "fico_only":
        return M.FicoOnly()
    if name == "logistic":
        return M.Logistic(**tuning["logistic"], geography=geography)
    if name == "lightgbm":
        return M.LightGBM(**tuning["lightgbm"], geography=geography)
    raise ValueError(name)


def fit_all(ctx: Context, tuning: dict) -> dict:
    train = ctx.split("train")
    return {name: build(name, tuning).fit(train) for name in M.MODEL_LABELS}


# ---------------------------------------------------------------------------
# 2. Selection on the validation vintage
# ---------------------------------------------------------------------------


def cross_fitted_platt(p: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Platt recalibration fitted on one half of the validation year and applied
    to the other, so calibration is judged out of sample."""
    out = np.empty_like(p)
    for f in np.unique(fold):
        fit_mask = fold != f
        out[~fit_mask] = M.Platt().fit(p[fit_mask], y[fit_mask]).predict(p[~fit_mask])
    return out


def select(ctx: Context, tuning: dict, models: dict) -> dict:
    valid = ctx.split("validation")
    y = valid[D.TARGET].to_numpy()
    fold = (valid["issue_date"].dt.month % 2).to_numpy()  # odd and even months
    raw = {k: m.predict(valid) for k, m in models.items()}
    calibrated = {k: cross_fitted_platt(p, y, fold) for k, p in raw.items()}
    np.savez_compressed(ctx.outputs / "validation_scores.npz", y=y, **raw)

    _log("bootstrap on validation")
    boot = E.bootstrap_auc(y, raw, N_BOOT)
    diff = boot["difference"]["lightgbm-logistic"]
    brier_cal = {k: E.brier(y, p) for k, p in calibrated.items()}
    gbm_better = (
        diff["estimate"] >= AUC_MARGIN
        and diff["lower"] > 0
        and brier_cal["lightgbm"] <= brier_cal["logistic"]
    )
    chosen = "lightgbm" if gbm_better else "logistic"
    reasons = []
    if diff["estimate"] < AUC_MARGIN:
        reasons.append(f"AUC gain {diff['estimate']:.4f} is below the {AUC_MARGIN} margin")
    if diff["lower"] <= 0:
        reasons.append("the 95% interval for the gain includes zero")
    if brier_cal["lightgbm"] > brier_cal["logistic"]:
        reasons.append("it is less well calibrated after recalibration")
    result = {
        "chosen": chosen,
        "reason": "LightGBM meets the rule"
        if gbm_better
        else "LightGBM not adopted: " + "; ".join(reasons),
        "validation": {
            k: {"raw": E.summary(y, raw[k]), "recalibrated": E.summary(y, calibrated[k])}
            for k in raw
        },
        "bootstrap": boot,
        "brier_recalibrated": brier_cal,
    }
    write(ctx.outputs / "selection.json", result)
    return result


# ---------------------------------------------------------------------------
# 3. Sensitivities, on the validation vintage only
# ---------------------------------------------------------------------------


def sensitivity(ctx: Context, tuning: dict, models: dict) -> dict:
    train, valid = ctx.split("train"), ctx.split("validation")
    y = valid[D.TARGET].to_numpy()
    fold = (valid["issue_date"].dt.month % 2).to_numpy()
    out = {}

    # Geography: what leaving out state costs.
    for name in ("logistic", "lightgbm"):
        base = models[name].predict(valid)
        geo = build(name, tuning, geography=True).fit(train).predict(valid)
        boot = E.bootstrap_auc(y, {"without": base, "with_state": geo}, n_boot=500)
        out[f"geography_{name}"] = {
            "auc_without": boot["auc"]["without"]["estimate"],
            "auc_with_state": boot["auc"]["with_state"]["estimate"],
            "difference": boot["difference"]["with_state-without"],
        }
        _log(f"geography {name}: {out[f'geography_{name}']['difference']['estimate']:+.4f}")

    # Recalibration method: Platt against isotonic, cross-fitted by month parity.
    for name in ("logistic", "lightgbm"):
        p = models[name].predict(valid)
        iso = np.empty_like(p)
        for f in np.unique(fold):
            fit_mask = fold != f
            reg = IsotonicRegression(out_of_bounds="clip").fit(p[fit_mask], y[fit_mask])
            iso[~fit_mask] = reg.predict(p[~fit_mask])
        out[f"recalibration_{name}"] = {
            "brier_raw": E.brier(y, p),
            "brier_platt": E.brier(y, cross_fitted_platt(p, y, fold)),
            "brier_isotonic": E.brier(y, iso),
        }

    # Linear terms in place of splines: how much the curvature adds.
    linear = M.Logistic(C=tuning["logistic"]["C"], n_knots=0).fit(train).predict(valid)
    out["logistic_linear"] = {
        "auc_splines": E.auc(y, models["logistic"].predict(valid)),
        "auc_linear": E.auc(y, linear),
    }

    # Each feature's contribution: AUC lost when the logistic model is refitted without it.
    full_auc = out["logistic_linear"]["auc_splines"]
    drops = {}
    for feature in M.NUMERIC + M.CATEGORICAL:
        p = M.Logistic(**tuning["logistic"], exclude=(feature,)).fit(train).predict(valid)
        drops[feature] = full_auc - E.auc(y, p)
    out["feature_drop_auc"] = dict(sorted(drops.items(), key=lambda kv: -kv[1]))
    write(ctx.outputs / "sensitivity.json", out)
    return out


# ---------------------------------------------------------------------------
# 4. Test vintage
# ---------------------------------------------------------------------------


def test(ctx: Context, tuning: dict, models: dict, selection: dict) -> dict:
    if not (ctx.outputs / "selection.json").exists():
        raise RuntimeError("No recorded selection; the test vintage stays locked.")
    _log("test vintage unlocked")
    train, valid = ctx.split("train"), ctx.split("validation")
    test_ = ctx.split("test", unlock_test=True)
    y_val = valid[D.TARGET].to_numpy()
    y = test_[D.TARGET].to_numpy()

    raw, cal, platt = {}, {}, {}
    for name, model in models.items():
        platt[name] = M.Platt().fit(model.predict(valid), y_val)
        raw[name] = model.predict(test_)
        cal[name] = platt[name].predict(raw[name])
    np.savez_compressed(
        ctx.outputs / "test_scores.npz",
        y=y,
        **{f"raw_{k}": v for k, v in raw.items()},
        **{f"cal_{k}": v for k, v in cal.items()},
    )

    _log("bootstrap on test")
    boot = E.bootstrap_auc(y, cal, N_BOOT)
    result = {
        "chosen": selection["chosen"],
        "platt": {k: {"intercept": v.intercept, "slope": v.slope} for k, v in platt.items()},
        "summary": {
            k: {"raw": E.summary(y, raw[k]), "recalibrated": E.summary(y, cal[k])} for k in raw
        },
        "bootstrap": boot,
        "deciles": {k: E.decile_table(y, cal[k]).to_dict(orient="records") for k in cal},
        "acceptance": {k: E.acceptance_curve(y, cal[k]).to_dict(orient="records") for k in cal},
    }

    # Stability: train against test, for features and for the chosen score.
    chosen = models[selection["chosen"]]
    psi = {}
    for col in ("income", "dti", "loan_amount", "loan_to_income", "fico", "emp_years"):
        psi[col] = E.psi(train[col].to_numpy(), test_[col].to_numpy())
    for col in ("purpose", "home_ownership"):
        psi[col] = E.psi_categorical(train[col], test_[col])
    psi["score"] = E.psi(chosen.predict(train), raw[selection["chosen"]])
    result["psi"] = psi

    # Subgroups, for the chosen model after recalibration.
    p = cal[selection["chosen"]]
    groups = {
        "purpose": test_["purpose"].astype(str),
        "loan_amount": pd.cut(test_["loan_amount"], AMOUNT_BANDS, right=False).astype(str),
        "fico": pd.cut(test_["fico"], FICO_BANDS, right=False).astype(str),
        "quarter": test_["issue_date"].dt.to_period("Q").astype(str),
        "home_ownership": test_["home_ownership"].astype(str),
    }
    result["groups"] = {k: E.by_group(y, p, g).to_dict(orient="records") for k, g in groups.items()}

    # Operating point: approve the lowest-risk 80% under each model.
    point = {}
    for k, s in cal.items():
        row = E.acceptance_curve(y, s, [APPROVAL_POINT]).iloc[0].to_dict()
        point[k] = row
    point["approve_all"] = {"approval_rate": 1.0, "default_rate_approved": float(y.mean())}
    result["operating_point"] = point
    write(ctx.outputs / "test.json", result)
    return result
