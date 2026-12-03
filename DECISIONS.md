# Decisions

Choices made after the plan (`docs/evaluation_plan.md`) was written, in the order
they came up. Each says whether it departs from the plan or fills a gap in it.

## 1. Test year kept at 2015

*As planned.* The plan would have moved the test year to 2014 if 2015 looked
affected by unresolved loans. It does not: the 2015 default rate is flat by month
(19.0% to 20.9%), while 2016 to 2018 show the pattern of selection on finished
loans. See `data/README.md`.

## 2. Credit experience dropped

*Departure.* `experience_c` was listed among the inputs in the dataset's description
but is 1 for all except 25 loans, so it carries no information.

## 3. Invalid debt-to-income treated as missing

*Gap.* 533 values exceed 100, some coded 999. They are set to missing. The logistic
model imputes the training median with a missing-value flag; LightGBM handles the
missing value directly.

## 4. Employment length "NI" treated as missing

*Gap.* Same treatment as item 3, so "not informed" can carry its own risk.

## 5. Numeric inputs clipped at training percentiles

*Gap.* Income runs to $11 million. Every numeric input is clipped at its 0.1st and
99.9th percentiles in the training years, and the same bounds are applied to later
years. Income and loan amount enter on a log scale.

## 6. Missing ZIP code tolerated

*Gap.* One 2017 loan has no ZIP code. ZIP is not a model input and 2017 is not
used; the review rebuild, which uses ZIP, codes it as "missing".

## 7. Calibration judged out of sample on 2014

*Gap.* The plan says a model at least as well calibrated is required, without
saying how calibration on 2014 is judged when recalibration is also fitted on
2014. Recalibration was fitted on odd months and scored on even months, and the
reverse, and Brier scores compared. On 2015, recalibration is fitted on all of 2014.

## 8. Models not refitted on 2007 to 2014 before testing

*Gap.* Refitting on all years to 2014 would leave no later data to recalibrate on.
The models are fitted on 2007 to 2013 and recalibrated on 2014, which is also how
they would be maintained.

## 9. Feature contribution by refitting without each input

*Gap.* Importance is measured as the change in 2014 AUC when the logistic model is
refitted without one input. This avoids the bias of split-gain importance towards
inputs with many values, which the review memo discusses.

## 10. Linear terms compared with splines

*Addition.* As a sensitivity, the logistic model with straight-line terms scores
0.650 on 2014 against 0.649 with splines. The splines were chosen by the tuning
rule and are kept; a linear scorecard would serve equally well and is simpler to
explain, which the report notes.

## 11. Subgroup results reported only for groups of 2,000 loans or more

*Gap.* Smaller groups (for example wedding or educational loans) give unstable AUC
estimates.

## 12. Review document rebuilt, not invented

*Method.* The evaluation under review was written to show common mistakes, then
built exactly as described (`scripts/reproduce_review.py`, seed 42), and its figures
were filled in from that run. It was run after the main test stage and feeds no
choice made here.
