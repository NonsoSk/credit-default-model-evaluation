# Review

`evaluation_under_review.md` is a model evaluation of the kind often submitted for
review: a reasonable model, evaluated with a random split, class reweighting and
threshold metrics, and a recommendation built on split-gain feature importance.

It was written to show these mistakes, then built exactly as it describes
(`scripts/reproduce_review.py`), and its figures were filled in from that run, so
every number in it is real for the method it describes. The script also applies the
same recipe the way a lender would: trained on loans issued to 2014 and scored on
2015.

`review_memo.pdf` is the review. Its numbers come from `outputs/review.json` and
`outputs/test.json` through `reports/generated/numbers.tex`.
