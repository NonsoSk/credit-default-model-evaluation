# Data

## Source

"Lending Club loan dataset for granting models", version 0.1, published on Zenodo
on 25 May 2024 by M. J. Ariza-Garzón, M. Sanz-Guerrero and J. Arroyo Gallardo
(Universidad Complutense de Madrid). DOI
[10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916). Licence:
CC-BY-4.0.

It is derived from Lending Club's public records of loans issued from 2007 to 2018
(the Kaggle "lending-club" collection). According to the record, the curators:

- kept only loans whose final status is Fully Paid (target 0) or Charged Off /
  Default (target 1), excluding loans still current, late or in grace;
- kept only variables known at application, and removed Lending Club's grade,
  sub-grade and interest rate;
- averaged the FICO range into one score, merged rare home-ownership values into
  "other", and cleaned the free-text description.

The file is not included in this repository. `scripts/download_data.py` fetches it
and checks it.

Cite: Ariza-Garzón, M. J., Sanz-Guerrero, M. and Arroyo Gallardo, J. (2024).
*Lending Club loan dataset for granting models* (v0.1). Zenodo.

## File

| | |
|---|---|
| Name | `LC_loans_granting_model_dataset.csv` |
| Size | 167,468,415 bytes |
| MD5 (published) | `b019384d6bc65bf2a3e839362e4ff502` |
| SHA-256 (recorded here) | `207d65b2712f775a91404496ab27c786ac0da6b0f977f849e6d5d8149e925acc` |

Columns: `id, issue_d, revenue, dti_n, loan_amnt, fico_n, experience_c,
emp_length, purpose, home_ownership_n, addr_state, zip_code, Default, title, desc`.

## Checks

Full output in `outputs/data_checks.json`.

| Check | Result |
|---|---|
| Rows | 1,347,681, as published |
| Duplicate loan ids | 0 |
| Target values | 0 and 1 only; 20.0% defaults overall |
| Missing values | None outside the text columns, except one 2017 loan without a ZIP code |
| Income | All positive; 99.9th percentile $585,000, maximum $10,999,200 |
| Debt-to-income | 533 values above 100, some coded 999; treated as missing |
| `experience_c` | 1 for all but 25 loans; not used |
| Employment length | "NI" (not informed) for 78,188 loans; kept as missing |

### Default rate by year of issue

| Year | Loans | Default rate | With description |
|---|---:|---:|---:|
| 2007 | 599 | 26.4% | 0% |
| 2008 | 2,393 | 20.7% | 35% |
| 2009 | 5,281 | 13.7% | 85% |
| 2010 | 12,537 | 14.0% | 61% |
| 2011 | 21,721 | 15.2% | 53% |
| 2012 | 53,367 | 16.2% | 59% |
| 2013 | 134,804 | 15.6% | 36% |
| 2014 | 223,102 | 18.4% | 7% |
| 2015 | 375,543 | 20.2% | 0% |
| 2016 | 293,057 | 23.3% | 0% |
| 2017 | 169,117 | 23.1% | 0% |
| 2018 | 56,160 | 15.8% | 0% |

The rise to 2017 and the fall in 2018 are what selection on finished loans
produces: for recent vintages only loans that ended early are present, and for the
latest ones mostly those repaid early. By quarter, the 2018 default rate falls from
19.5% in the first quarter to 2.4% in the last. The plan excludes 2016 to 2018.

2015, the test year, is checked month by month: its default rate stays between
19.0% and 20.9% with no trend towards the end of the year, which is what one would
expect if few of its loans were still unresolved.

The description column shows why free text is not a model input: it is present for
most loans until 2013 and almost none from 2015.
