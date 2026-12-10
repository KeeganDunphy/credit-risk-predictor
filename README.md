# Credit Risk Predictor

Changing a classifier's cutoff trades missed higher-risk cases against more lower-risk cases flagged for review. This historical study makes that tradeoff explicit using logistic regression and the German Credit dataset.

On 200 held-out records, the model achieved **ROC-AUC 0.7874**. The validation-selected cutoff of 0.20 caught 51 of 60 higher-risk cases while flagging 61 of 140 lower-risk cases.

[Interactive case study](https://sites.google.com/view/keegan-d-portfolio/credit-risk)

![Outcomes at the validation-selected cutoff](reports/results.svg)

## Reproduce

Use Python 3.12. The source data is included.

```shell
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python analysis.py
python verify.py
python render_results.py
```

The analysis is deterministic with seed 42 and works from any working directory. GitHub Actions runs the same commands on pushes and pull requests.

## Evaluation design

- Split the 1,000 records into stratified training, validation, and test sets of 600, 200, and 200.
- Use seven financial/history fields. Learn numeric scaling and categorical levels from training rows.
- Fit penalized logistic regression directly with NumPy. Compare penalties of 0.001, 0.01, and 0.1.
- Choose the penalty and cutoff on validation cost, assigning five units to a missed higher-risk case and one to a lower-risk case flagged.
- Keep the selected training fit and report test ROC-AUC, Brier score, recall, and confusion counts.

| Test measure | Result |
| --- | ---: |
| ROC-AUC | 0.7874 |
| Brier score | 0.1626 |
| Higher-risk recall | 85% |
| Higher-risk cases missed | 9 |
| Lower-risk cases flagged | 61 |
| Illustrative error cost | 106 |
| Cost from flagging no cases | 300 |
| Cost from flagging every case | 140 |

## Why the cost comparison matters

Accuracy alone hides the distinction between the two error types. The illustrative cost function makes a cutoff choice inspectable. The portfolio sliders explore the same fixed test set, so choosing a new cutoff there would require a fresh evaluation before claiming a new unbiased result.

This is a historical research exercise. The data is small, probability calibration has not been separately established, and there is no fairness audit or external validation. Age, personal-status/sex, and foreign-worker status are excluded, but that choice alone does not demonstrate fairness. Individual lending decisions are outside the project.

## Files

`analysis.py` contains encoding, gradient descent, validation selection, and evaluation. `verify.py` checks the saved test cases and confusion counts. `reports/results.json` includes coefficients, feature choices, and metrics. `render_results.py` rebuilds the chart.

## Data

Hofmann, H. (1994), *Statlog (German Credit Data)*, UCI Machine Learning Repository, DOI [10.24432/C5NC77](https://doi.org/10.24432/C5NC77), CC BY 4.0. The source labels are 1 for good credit and 2 for bad credit. The analysis maps label 2 to the positive class. See [data/README.md](data/README.md).
