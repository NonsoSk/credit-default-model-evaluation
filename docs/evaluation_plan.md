# Evaluation plan

Status: written before the data were downloaded, from the dataset's published
description. Later changes are recorded in `DECISIONS.md`, not edited in here.

The Lending Club data have been analysed many times, so this is not a blind
study. The plan still fixes the splits, the candidate models, the measures and the
decision rule before any result is seen, and it keeps the test vintage untouched
until a model has been chosen.

## 1. Decision to be supported

A lender decides at application whether to grant a loan. A default model is useful
only if it ranks applicants by risk better than what the lender already has, gives
probabilities that can be trusted when they are used to set a cut-off, and keeps
doing so on loans issued after the data it was built on.

The evaluation answers four questions:

1. **Ranking.** How well does each model separate loans that defaulted from loans
   that were repaid, on a later vintage than it was trained on?
2. **Calibration.** Are its predicted default rates close to the observed rates,
   overall and across the range of scores?
3. **Use.** At a given approval rate, what default rate would the approved book
   have, compared with the simpler alternatives?
4. **Stability and limits.** Does performance hold across vintages, loan purposes
   and loan sizes, and what can these data not tell us?

## 2. Data

"Lending Club loan dataset for granting models" (Ariza-Garzón, Sanz-Guerrero and
Arroyo, Universidad Complutense de Madrid, 2024; Zenodo, CC-BY-4.0), derived from
Lending Club's public loan data for 2007 to 2018. According to its description:

- 1,347,681 loans whose final status is either fully paid or charged off. Loans
  still running, late or in grace at the end of the data are excluded.
- Only variables known at application: annual income, debt-to-income ratio, loan
  amount, FICO score (mid-point of the reported range), length of credit
  experience, employment length, purpose, home ownership, state, 3-digit ZIP code,
  and the free-text title and description.
- Lending Club's own grade, sub-grade and interest rate are excluded, because they
  are the output of its credit model. Including them would mostly measure how well
  a new model copies the old one.

## 3. Splits

The unit is the loan. Splits are by issue date, never at random, because the model
will be used on loans issued after the data it was built on.

| Set | Issue dates | Use |
|---|---|---|
| Train | 2007 to 2013 | Fitting |
| Validation | 2014 | Tuning, calibration, choice of model |
| Test | 2015 | Scored once, after the choice is fixed |
| Excluded | 2016 to 2018 | See below |

**Why later vintages are excluded.** The dataset keeps only loans that had reached a
final status by the end of the data. For loans issued in 2016 to 2018 many had not,
and those that had are disproportionately early defaults and early repayments. Their
default rate is not the default rate of those vintages, and a model scored on them
would be scored on a biased sample. Loans issued in 2015 are also affected for
60-month terms, which run to 2020. This is checked once the data are in (default
rate and record count by issue year); if 2015 is clearly affected, the test vintage
moves to 2014 and validation to 2013, and the change is recorded.

The test vintage is not loaded into any modelling code until the model is chosen.

## 4. Data checks

1. Checksum of the downloaded file against the published MD5, and a recorded
   SHA-256.
2. Record count against the published 1,347,681; one row per loan id.
3. Target: only the two published values; default rate overall and by issue year.
4. Missing values by column and by issue year. Variables whose collection changed
   over time (Lending Club stopped collecting loan descriptions in 2014) are flagged.
5. Ranges: income, debt-to-income and FICO within plausible bounds; extreme values
   counted, not deleted unless impossible.

## 5. Features and fair lending

Used: income (log), debt-to-income, loan amount, loan-to-income, FICO, credit
experience, employment length, purpose, home ownership.

Not used:

- **3-digit ZIP code and state.** Geography is a well-known proxy for race and
  ethnicity, which US fair-lending law (ECOA, Regulation B) does not allow as a basis
  for credit decisions. The gain from geography is measured as a sensitivity only,
  so the cost of leaving it out is known, and it is not in the recommended model.
- **Free text** (title, description). The description is missing for most loans
  after 2014, so a model using it would behave differently on new loans than on the
  ones it was built on. Whether a description was supplied is not used either, for
  the same reason.

## 6. Models

| Model | Role |
|---|---|
| FICO alone (logistic regression on FICO) | Benchmark: what a lender has without any model |
| Logistic regression | Interpretable scorecard-style model; numeric features with splines, categories one-hot |
| LightGBM | Gradient-boosted trees, monotone in FICO, debt-to-income and income |

Hyperparameters are tuned on the validation year only. Monotonic constraints keep
the boosted model's direction on the main risk drivers consistent with credit
practice, so its decisions can be explained.

If a model's probabilities are miscalibrated on the validation year, it is
recalibrated there (Platt scaling, with isotonic regression as a sensitivity), and
the recalibrated version is what is scored on the test year.

## 7. Measures

**Ranking.** ROC AUC (and Gini = 2 AUC − 1, the convention in credit), and the
Kolmogorov–Smirnov statistic. AUC differences between models get 95% confidence
intervals by paired bootstrap over loans (2,000 resamples).

**Calibration.** Brier score and its decomposition; observed against predicted
default rate by decile of predicted risk; calibration intercept and slope on the
test year. Calibration-in-the-large matters here because default rates change from
year to year.

**Use.** For approval rates from 50% to 100%, the default rate among approved
loans if the lender approves the lowest-risk share (the "acceptance curve"). Reported
at an 80% approval rate in particular, as a concrete operating point.

**Stability.** Population stability index (PSI) of the score and of each feature,
train against test. AUC and calibration by issue year, purpose and loan-amount band.

Not used as headline measures: accuracy, precision, recall or F1 at a 0.5 threshold.
With a default rate around one in five, a model that approves everyone has 80%
accuracy, and the right threshold is a business choice, not 0.5.

## 8. Choice of model

The recommended model is the logistic regression unless LightGBM improves AUC on
the validation year by at least 0.01, with a 95% bootstrap interval for the
difference that excludes zero, while being at least as well calibrated. The reason for the margin:
a logistic model is easier to explain to applicants who are declined (adverse-action
reasons) and to validate, so the more complex model has to earn its place. The rule
is applied on the validation year; the test year confirms or contradicts it and is
reported either way.

## 9. Deliverables

- **Evaluation report (PDF):** the full evaluation.
- **Findings presentation (PDF, 10 slides):** for a credit committee.
- **Review memo (PDF):** a critique of a flawed evaluation of the same data.

## 10. What these data cannot support

- **Only approved loans.** Every loan in the data was approved by Lending Club's
  own process. The models can rank risk among loans like these; they say nothing
  direct about applicants who were declined (the reject-inference problem). An
  approval policy based on them would apply to a wider population than they were
  built on.
- **No pricing or recovery data.** Without interest rates and recoveries, losses
  and profit cannot be computed; default rate is the outcome.
- **Charge-off is the outcome, not timing.** A loan that defaults in month 3 and one
  that defaults in month 30 count the same, though their losses differ.

## References

- Ariza-Garzón, M. J., Arroyo, J., Caparrini, A. and Segovia-Vargas, M. J. (2020).
  Explainability of a machine learning granting scoring model in peer-to-peer
  lending. *IEEE Access*, 8, 64873–64890.
- Siddiqi, N. (2017). *Intelligent Credit Scoring*, 2nd edition. Wiley.
- Van Calster, B. et al. (2019). Calibration: the Achilles heel of predictive
  analytics. *BMC Medicine*, 17, 230.
- Hand, D. J. and Henley, W. E. (1997). Statistical classification methods in
  consumer credit scoring: a review. *Journal of the Royal Statistical Society A*,
  160(3), 523–541.
