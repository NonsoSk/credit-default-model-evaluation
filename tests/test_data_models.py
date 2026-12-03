import numpy as np
import pandas as pd
import pytest

from creditmodel import data as D
from creditmodel import models as M


def _raw(n=3000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = rng.choice([2012, 2013, 2014, 2015, 2016], n)
    fico = rng.integers(66, 85, n) * 10 + 2.0
    risk = 1 / (1 + np.exp(0.02 * (fico - 690)))
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "issue_d": [f"Jan-{y}" for y in years],
            "revenue": rng.lognormal(11, 0.5, n),
            "dti_n": np.where(rng.random(n) < 0.01, 999.0, rng.uniform(0, 40, n)),
            "loan_amnt": rng.integers(1, 40, n) * 1000,
            "fico_n": fico,
            "experience_c": 1,
            "emp_length": rng.choice(["< 1 year", "5 years", "10+ years", "NI"], n),
            "purpose": rng.choice(["credit_card", "debt_consolidation", "car"], n),
            "home_ownership_n": rng.choice(["RENT", "MORTGAGE", "OWN"], n),
            "addr_state": rng.choice(["CA", "NY"], n),
            "zip_code": rng.choice(["900xx", "100xx"], n),
            "Default": rng.binomial(1, risk),
            "title": "x",
            "desc": None,
        }
    )


def test_model_frame_treats_invalid_dti_and_unknown_employment_as_missing():
    frame = D.to_model_frame(_raw())
    raw = _raw()
    assert frame["dti"].isna().sum() == (raw["dti_n"] > D.DTI_MAX_VALID).sum()
    assert frame["emp_years"].isna().sum() == (raw["emp_length"] == "NI").sum()
    assert frame.loc[raw["emp_length"] == "10+ years", "emp_years"].eq(10).all()


def test_test_vintage_is_locked(tmp_path):
    path = tmp_path / "loans.parquet"
    D.to_model_frame(_raw()).to_parquet(path, index=False)
    with pytest.raises(D.TestSetLocked):
        D.load_split(path, "test")
    test = D.load_split(path, "test", unlock_test=True)
    assert set(test["year"]) == {2015}
    train = D.load_split(path, "train")
    assert train["year"].max() <= 2013


def test_validate_rejects_wrong_row_count():
    with pytest.raises(D.DataValidationError):
        D.validate(_raw())


def test_prep_learns_bounds_on_training_data_only():
    train = D.to_model_frame(_raw(seed=1))
    later = train.copy()
    later["fico"] = 900.0  # outside anything seen in training
    prep = M.Prep.fit(train)
    x = prep.transform(later, impute=True)
    assert x["fico"].max() == pytest.approx(prep.bounds["fico"][1])


def test_unseen_category_maps_to_other():
    train = D.to_model_frame(_raw(seed=2))
    later = train.copy()
    later["purpose"] = "wedding"
    x = M.Prep.fit(train).transform(later, impute=True)
    assert set(x["purpose"].astype(str)) == {"other"}


@pytest.mark.parametrize(
    "model", [M.FicoOnly(), M.Logistic(C=1.0, n_knots=4), M.LightGBM(7, 20, 30)]
)
def test_models_fit_and_return_probabilities(model):
    frame = D.to_model_frame(_raw(seed=3))
    p = model.fit(frame).predict(frame)
    assert p.shape == (len(frame),)
    assert ((p > 0) & (p < 1)).all()


def test_lightgbm_is_monotone_in_fico():
    frame = D.to_model_frame(_raw(n=6000, seed=4))
    model = M.LightGBM(15, 20, 100).fit(frame)
    probe = pd.concat([frame.iloc[[0]]] * 30, ignore_index=True)
    probe["fico"] = np.linspace(660, 850, 30)
    p = model.predict(probe)
    assert np.all(np.diff(p) <= 1e-12)


def test_platt_recovers_known_shift():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.05, 0.4, 100_000)
    y = rng.binomial(1, np.clip(p * 1.2, 0, 1))
    cal = M.Platt().fit(p, y)
    assert cal.predict(p).mean() == pytest.approx(y.mean(), abs=0.002)
