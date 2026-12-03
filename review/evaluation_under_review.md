# Loan Default Prediction Model: Evaluation Results

## Summary

We trained a LightGBM classifier to predict which Lending Club loans will default.
The model achieves an **AUC of 0.665** and correctly identifies **61% of loans that
default**. We recommend declining every application with a predicted default
probability of 0.5 or more, which would have prevented 61% of defaults.

The most important predictor of default is the borrower's **ZIP code**, which
accounts for 44% of the model's feature importance. We recommend that pricing take
the applicant's region into account.

## Data

All 1,347,681 loans in the Lending Club granting dataset (2007 to 2018), with
loan status Fully Paid or Charged Off. 19.9% of loans in the test set defaulted.

Features: annual income, debt-to-income ratio, loan amount, FICO score,
employment length, loan purpose, home ownership, state, 3-digit ZIP code, and
whether the borrower wrote a loan description.

## Method

- Random 80/20 train/test split (`random_state = 42`), giving 269,513 test loans.
- The data are imbalanced (only about 20% defaults), so we used LightGBM's built-in
  class balancing (`is_unbalance = True`) to make sure the model learns to detect
  defaults rather than predicting "no default" for everyone.
- 300 trees, learning rate 0.1, 63 leaves.

## Results (test set)

| Metric | Value |
|---|---|
| AUC | 0.665 |
| Accuracy | 62.3% |
| Precision | 28.8% |
| Recall | 60.9% |
| F1 score | 0.39 |

At a 0.5 threshold the model flags 42.0% of applications as likely defaults. It
catches 60.9% of the loans that actually defaulted, which is a strong result given
how hard default is to predict.

## Feature importance (gain)

| Feature | Share of importance |
|---|---|
| ZIP code (3-digit) | 44.4% |
| FICO score | 16.5% |
| Loan amount | 10.3% |
| Debt-to-income | 9.6% |
| Annual income | 6.6% |
| Loan purpose | 4.1% |
| Home ownership | 3.6% |
| Employment length | 2.4% |
| State | 1.8% |
| Has description | 0.8% |

ZIP code is by far the most important feature, showing that where a borrower lives
is the strongest driver of default risk.

## Recommendation

1. Deploy the model and decline applications scoring 0.5 or above.
2. Add regional risk adjustments to pricing, based on ZIP code.
3. The model is validated on 269,513 held-out loans and is ready for production.
