"""Loading, checks and the out-of-time splits.

`prepare` reads the raw CSV once, checks it and writes a parquet file with the
modelling columns. `load_split` returns one vintage set; the test vintage is
refused unless it is unlocked explicitly.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_NAME = "LC_loans_granting_model_dataset.csv"
RAW_MD5 = "b019384d6bc65bf2a3e839362e4ff502"  # published on the Zenodo record
RAW_SHA256 = "207d65b2712f775a91404496ab27c786ac0da6b0f977f849e6d5d8149e925acc"
N_ROWS = 1_347_681

RAW_COLUMNS = [
    "id",
    "issue_d",
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "experience_c",
    "emp_length",
    "purpose",
    "home_ownership_n",
    "addr_state",
    "zip_code",
    "Default",
    "title",
    "desc",
]

SPLITS = {
    "train": (2007, 2013),
    "validation": (2014, 2014),
    "test": (2015, 2015),
}
EXCLUDED_YEARS = (2016, 2018)
TARGET = "default"

DTI_MAX_VALID = 100.0
EMP_ORDER = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
]
EMP_MISSING = "NI"  # "not informed" in the source


class DataValidationError(ValueError):
    pass


class TestSetLocked(RuntimeError):
    pass


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_raw(path: Path, verify_checksum: bool = True) -> pd.DataFrame:
    path = Path(path)
    if verify_checksum and file_digest(path, "sha256") != RAW_SHA256:
        raise DataValidationError(f"{path.name} does not match the recorded SHA-256.")
    df = pd.read_csv(path, low_memory=False)
    if list(df.columns) != RAW_COLUMNS:
        raise DataValidationError(f"Unexpected columns: {list(df.columns)}")
    return df


@dataclass(frozen=True)
class DataReport:
    n_rows: int
    n_duplicate_ids: int
    target_values: list
    default_rate: float
    n_dti_invalid: int
    n_experience_zero: int
    n_emp_not_informed: int
    n_zip_missing: int
    income_p999: float
    income_max: float
    by_year: dict

    def to_dict(self) -> dict:
        return asdict(self)


def validate(df: pd.DataFrame) -> DataReport:
    if len(df) != N_ROWS:
        raise DataValidationError(f"{len(df)} rows, expected {N_ROWS}.")
    n_dup = int(df["id"].duplicated().sum())
    if n_dup:
        raise DataValidationError(f"{n_dup} duplicated loan ids.")
    values = sorted(df["Default"].unique().tolist())
    if values != [0, 1]:
        raise DataValidationError(f"Unexpected target values: {values}")
    # One 2017 loan has no ZIP code; ZIP is not a model input and 2017 is not used.
    required = [c for c in RAW_COLUMNS if c not in ("title", "desc", "zip_code")]
    if df[required].isna().any().any():
        raise DataValidationError("Missing values outside the text and ZIP columns.")
    if (df["revenue"] <= 0).any() or (df["dti_n"] < 0).any():
        raise DataValidationError("Non-positive income or negative debt-to-income.")

    year = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.year
    by_year = (
        pd.DataFrame(
            {
                "year": year,
                "default": df["Default"],
                "has_desc": df["desc"].notna(),
            }
        )
        .groupby("year")
        .agg(
            n=("default", "size"), default_rate=("default", "mean"), desc_share=("has_desc", "mean")
        )
    )
    return DataReport(
        n_rows=len(df),
        n_duplicate_ids=n_dup,
        target_values=values,
        default_rate=float(df["Default"].mean()),
        n_dti_invalid=int((df["dti_n"] > DTI_MAX_VALID).sum()),
        n_experience_zero=int((df["experience_c"] == 0).sum()),
        n_emp_not_informed=int((df["emp_length"] == EMP_MISSING).sum()),
        n_zip_missing=int(df["zip_code"].isna().sum()),
        income_p999=float(df["revenue"].quantile(0.999)),
        income_max=float(df["revenue"].max()),
        by_year={int(k): v for k, v in by_year.to_dict(orient="index").items()},
    )


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Modelling columns. Raw values are kept where a model transforms them itself."""
    issue = pd.to_datetime(df["issue_d"], format="%b-%Y")
    dti = df["dti_n"].where(df["dti_n"] <= DTI_MAX_VALID)
    emp = df["emp_length"].where(df["emp_length"] != EMP_MISSING)
    out = pd.DataFrame(
        {
            "id": df["id"].to_numpy(),
            "issue_date": issue.to_numpy(),
            "year": issue.dt.year.to_numpy(),
            "income": df["revenue"].to_numpy(dtype=float),
            "dti": dti.to_numpy(dtype=float),
            "loan_amount": df["loan_amnt"].to_numpy(dtype=float),
            "fico": df["fico_n"].to_numpy(dtype=float),
            "emp_length": pd.Categorical(emp, categories=EMP_ORDER, ordered=True),
            "purpose": df["purpose"].astype("category").to_numpy(),
            "home_ownership": df["home_ownership_n"].astype("category").to_numpy(),
            "state": df["addr_state"].astype("category").to_numpy(),
            "zip3": df["zip_code"].astype("category").to_numpy(),
            "has_desc": df["desc"].notna().to_numpy(),
            TARGET: df["Default"].to_numpy(dtype=np.int8),
        }
    )
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    out["emp_years"] = out["emp_length"].cat.codes.astype(float).where(out["emp_length"].notna())
    return out


def prepare(raw_path: Path, out_path: Path, verify_checksum: bool = True) -> DataReport:
    df = read_raw(raw_path, verify_checksum)
    report = validate(df)
    frame = to_model_frame(df)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    return report


def load_split(path: Path, name: str, unlock_test: bool = False) -> pd.DataFrame:
    """One vintage set. The test vintage needs `unlock_test=True`."""
    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}")
    if name == "test" and not unlock_test:
        raise TestSetLocked("The test vintage is locked until the model has been chosen.")
    first, last = SPLITS[name]
    frame = pd.read_parquet(path, filters=[("year", ">=", first), ("year", "<=", last)])
    return frame.reset_index(drop=True)


def load_years(path: Path, first: int, last: int) -> pd.DataFrame:
    """Any range of vintages, for descriptive checks and the review rebuild only."""
    frame = pd.read_parquet(path, filters=[("year", ">=", first), ("year", "<=", last)])
    return frame.reset_index(drop=True)
