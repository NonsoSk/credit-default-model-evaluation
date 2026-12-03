# Evaluation of loan default models (Lending Club, 2007–2015)

An out-of-time evaluation of three models that estimate, at application, the
probability that a personal loan will be charged off: FICO score alone, a logistic
regression scorecard, and LightGBM. Built on public Lending Club data, with a
written evaluation, a 10-slide findings presentation, and a review of a flawed
evaluation of the same data.

This is independent work on public data, not a model used by any lender.

## Deliverables

| File | What it is |
|---|---|
| [`reports/evaluation_report.pdf`](reports/evaluation_report.pdf) | Full evaluation: data, method, ranking, calibration, use, stability, limits (5 pages) |
| [`deck/findings.pdf`](deck/findings.pdf) | Findings for a credit committee (10 slides) |
| [`review/review_memo.pdf`](review/review_memo.pdf) | Review of [`review/evaluation_under_review.md`](review/evaluation_under_review.md) |
| [`docs/evaluation_plan.md`](docs/evaluation_plan.md) | Plan, committed before the data were downloaded |
| [`DECISIONS.md`](DECISIONS.md) | Choices made after the plan |

## Results

Built on loans issued 2007–2013 (230,702), compared and recalibrated on 2014
(223,102), scored once on 2015 (375,543).

| | FICO only | Logistic (chosen) | LightGBM |
|---|---:|---:|---:|
| AUC, 2014 | 0.580 | 0.649 | 0.651 |
| AUC, 2015 | 0.592 | 0.656 | 0.658 |
| Default rate of approved loans at 80% approval, 2015 | 18.7% | 16.9% | 16.7% |

Approving everyone in 2015 gives a 20.2% default rate.

The logistic regression is recommended. LightGBM's gain (0.0011 on 2014, 0.0022 on
2015) is real but well below the 0.01 margin set in advance as the price of a model
that is harder to explain to declined applicants.

Findings that limit use:

- **Drift.** Defaults rose from 15.6% (2007–13) to 18.4% (2014) and 20.2% (2015).
  Even after recalibration on 2014, the model predicted 18.4% for 2015.
- **Loan size.** In 2015 loans of $10,000 and above were under-predicted by 1.5 to
  3.7 points, although loan amount added nothing to ranking in earlier years.
- **Approved loans only.** Performance on applicants Lending Club declined is
  unknown.
- **Geography excluded** on fair-lending grounds; adding state would raise AUC by
  0.002.

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and, for the PDFs,
[Tectonic](https://tectonic-typesetting.github.io/).

```bash
make data       # download the Zenodo file (about 167 MB) and verify checksums
make evaluate   # prepare, tune, select, sensitivity, test
make review     # rebuild and score the evaluation under review
make reports    # figures, numbers and the three PDFs
make test       # unit tests
```

The evaluation takes about five minutes on a laptop. Runs are deterministic. No
number in the PDFs is typed by hand: `scripts/build_reports.py` writes them to
`reports/generated/numbers.tex` from the JSON files in `outputs/`.

## How the test year is protected

`load_split` in `src/creditmodel/data.py` refuses the 2015 vintage unless called
with `unlock_test=True`, and the test stage refuses to run until
`outputs/selection.json` exists. The commit history shows the plan, then the data
checks, then the models and selection, then the test results.

## Layout

```
docs/evaluation_plan.md      plan written before the data were seen
data/README.md               source, licence, checksums, checks by vintage
src/creditmodel/
    data.py                  loading, checks, vintage splits, test lock
    models.py                FICO-only, logistic (splines), LightGBM (monotone), Platt
    evaluation.py            AUC with paired bootstrap, KS, Brier, calibration,
                             acceptance curves, PSI, subgroups
    pipeline.py              tuning, selection, sensitivities, test
    plots.py                 figures
scripts/                     download, run, review, build reports
outputs/                     results as JSON (score arrays are not committed)
reports/                     evaluation report, figures, generated tables
deck/                        findings presentation
review/                      evaluation under review and the review memo
tests/                       unit tests, run in CI without the data
```

## Data and licence

Data: Ariza-Garzón, Sanz-Guerrero and Arroyo Gallardo (2024), *Lending Club loan
dataset for granting models*, Zenodo,
[10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916), CC-BY-4.0. Not
included in this repository; see [`data/README.md`](data/README.md).

Code: MIT.
