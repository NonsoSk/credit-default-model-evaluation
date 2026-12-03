"""Run the evaluation end to end, or selected stages.

    uv run python scripts/run_evaluation.py                 # all stages
    uv run python scripts/run_evaluation.py tune select     # some stages

Stages: prepare, tune, select, sensitivity, test. Later stages read the
tuning results from outputs/tuning.json, and models are refitted on the
training vintages each run (they take seconds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from creditmodel import data as D
from creditmodel import pipeline as P

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo" / D.RAW_NAME
PROCESSED = ROOT / "data" / "processed" / "loans.parquet"
OUTPUTS = ROOT / "outputs"
STAGES = ("prepare", "tune", "select", "sensitivity", "test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="*", default=list(STAGES), choices=STAGES)
    args = parser.parse_args()

    if "prepare" in args.stages:
        report = D.prepare(RAW, PROCESSED)
        P.write(OUTPUTS / "data_checks.json", report.to_dict())
        P._log(f"prepared {report.n_rows:,} loans")

    ctx = P.Context(PROCESSED, OUTPUTS)
    tuning = P.tune(ctx) if "tune" in args.stages else P.read(OUTPUTS / "tuning.json")
    if not {"select", "sensitivity", "test"} & set(args.stages):
        return
    models = P.fit_all(ctx, tuning)
    if "select" in args.stages:
        sel = P.select(ctx, tuning, models)
        P._log(f"chosen: {sel['chosen']} ({sel['reason']})")
    if "sensitivity" in args.stages:
        P.sensitivity(ctx, tuning, models)
    if "test" in args.stages:
        P.test(ctx, tuning, models, P.read(OUTPUTS / "selection.json"))


if __name__ == "__main__":
    main()
