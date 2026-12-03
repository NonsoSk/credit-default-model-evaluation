# Evaluation of Loan Default Models

I created this project to evaluate whether a model should help decide which personal loans to approve. I compared three ways of estimating, at the time of application, how likely a loan is to be charged off: FICO score alone, a logistic regression scorecard and a gradient-boosted model. I wanted to know which one a lender should use, what it would change about the loans approved, and what could go wrong once it is in use.

**This is an independent analysis of public data.** I used Lending Club's public loan records, in a version curated for research by Universidad Complutense de Madrid. No lender uses these models, and no approval policy has been tested on real applicants.

## What I set out to understand

The data cover 1,347,681 loans issued between 2007 and 2018 that ended either fully repaid or charged off, with only the information known when the borrower applied. Lending Club's own grade and interest rate are left out, because they are the output of its existing risk model; keeping them would mostly measure how well a new model copies the old one.

My main questions were how well each model separates loans that went on to default from loans that were repaid, whether its predicted default rates can be trusted when they are used to set a cut-off, what an approval policy based on it would have done to the default rate of the approved book, and whether it keeps working on loans issued after the data it was built on. I wrote the [evaluation plan](docs/evaluation_plan.md) before downloading the data, including the rule for choosing between the models.

## How I approached the work

I split the loans by year of issue rather than at random, because a lender uses a model on applications made after it was built. I built the models on loans from 2007 to 2013, compared and recalibrated them on 2014, and scored them once on 2015. I left out 2016 to 2018 because many of those loans had not finished by the end of the records, which makes their default rates misleading.

| Tool | How I used it |
|---|---|
| Python (pandas, NumPy, SciPy) | Load and check the data, and compute every evaluation measure |
| scikit-learn | Logistic regression with spline terms, and Platt and isotonic recalibration |
| LightGBM | Gradient-boosted model, constrained so predicted risk always rises with debt-to-income and falls with FICO and income |
| LaTeX (Tectonic, Beamer) and matplotlib | Report, 10-slide findings deck, review memo and figures; every number is read from the results |
| uv, pytest, Git and GitHub Actions | Pin dependencies, test the code and keep the history of the work |

One important decision was to leave out state and ZIP code. Location can stand in for race and ethnicity, which may not be a basis for US credit decisions. I measured what this costs rather than assuming it: adding state would have raised the model's ranking accuracy (AUC) by only 0.002.

## Main findings

| Question | Result | What I take from it |
|---|---|---|
| Which model ranks risk best? | On 2015 loans: logistic regression AUC **0.656**, LightGBM **0.658**, FICO alone **0.592** | Both models are well ahead of FICO alone |
| Is LightGBM worth the extra complexity? | It added **0.0011** of AUC on 2014 and **0.0022** on 2015; the bar I set in advance was **0.01** | No. The logistic model is easier to explain to a declined applicant and does almost as well |
| What would it change about approvals? | Approving the safest 80% of 2015 applicants: **16.9%** of approved loans defaulted, against **20.2%** approving everyone and **18.7%** ranking by FICO alone | The applicants it would have declined include a third of all defaults |
| Can its probabilities be trusted? | Defaults rose from **15.6%** in the training years to **18.4%** in 2014 and **20.2%** in 2015. After recalibration on 2014 it still predicted **18.4%** for 2015 | The ordering is right but the level runs low. Cut-offs need reviewing every year |
| Does it work equally well for every loan? | Loans of **$10,000 and above** were under-predicted by **1.5 to 3.7 points** in 2015 | The relationship between loan size and risk changed. Monitor it and refit if it persists |
| Is the population stable? | Stability index of the score **0.028**; loan purpose and debt-to-income shifted most | The applicant mix moved, but not enough to undermine the score |

![ROC curves and the default rate of approved loans by approval rate, 2015](reports/figures/fig_roc_acceptance.png)

*Left: how well each model separates defaults from repaid loans. Right: the default rate of the approved book as the approval rate changes.*

## My recommendations

Use the logistic scorecard, recalibrated each year on the most recent vintage whose loans have finished, and keep LightGBM as a challenger. Set the cut-off from interest margins and recoveries rather than from default rates alone, because these data cannot show which approvals are profitable. Before relying on the model, test for disparate impact with the lender's own data, and approve a small random sample of applicants the current process would decline, so that performance on that group can be measured. The [findings deck](deck/findings.pdf) sets this out for a credit committee.

## Reviewing a flawed evaluation

I wrote an evaluation of the same data that makes common mistakes, built it exactly as described, and [reviewed it](review/review_memo.pdf). It splits loans at random across all years, reweights the classes so that its average predicted default rate is **45%** against an actual **20%**, reports **62%** accuracy when approving everyone would score **80%**, and recommends pricing by ZIP code because ZIP accounts for 44% of the model's importance score. Removing ZIP, state and the description flag actually raised its AUC slightly. Trained on loans to 2014 and scored on 2015, as a lender would use it, its AUC fell to **0.648**. The [review folder](review/README.md) explains how the document was built.

## How I checked the work

The 2015 loans are locked in code: the loader refuses them unless explicitly unlocked, and the test stage will not run until the model choice has been written to disk. AUC differences between models have 95% intervals from 2,000 paired bootstrap resamples. Calibration was judged out of sample within 2014, by fitting recalibration on odd months and scoring it on even months, and the reverse. Every number in the PDFs is generated from the results files, the code has 21 unit tests, and a clean rerun of the whole pipeline reproduced every committed result. Choices made after the plan are recorded with reasons in the [decision log](DECISIONS.md).

## Open or reproduce the project

| Resource | Purpose |
|---|---|
| [Evaluation report (PDF)](reports/evaluation_report.pdf) | Full evaluation: data, method, ranking, calibration, use, stability and limits |
| [Findings deck (PDF)](deck/findings.pdf) | Ten slides for a credit committee |
| [Review memo (PDF)](review/review_memo.pdf) | Critique of a flawed evaluation of the same data |
| [Evaluation plan](docs/evaluation_plan.md) | Splits, models, measures and decision rule, written before the data were seen |
| [Decision log](DECISIONS.md) | Choices made after the plan, and why |
| [Data notes](data/README.md) | Source, licence, checksums and checks by year of issue |

The analysis needs [uv](https://docs.astral.sh/uv/); the PDFs also need [Tectonic](https://tectonic-typesetting.github.io/).

```sh
make data       # download the data file (about 167 MB) and verify checksums
make evaluate   # prepare, tune, select, sensitivity checks, test
make review     # rebuild and score the evaluation under review
make reports    # figures, numbers and the three PDFs
make test       # unit tests
```

Run from the repository root. The evaluation takes about five minutes on a laptop. The data are not stored in the repository.

## Scope and limitations

Every loan in the data was approved by Lending Club, so the models rank risk among applicants that were already accepted; how they would rank applicants who were turned away is unknown. There are no interest rates or recoveries, so losses and profit cannot be computed, and a default in month 3 counts the same as a default in month 30. Outcomes by protected characteristics cannot be checked with these data.

## Data and licence

Data: Ariza-Garzón, M. J., Sanz-Guerrero, M. and Arroyo Gallardo, J. (2024). *Lending Club loan dataset for granting models*. Zenodo. [10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916). CC-BY-4.0.

Code is released under the [MIT licence](LICENSE).
