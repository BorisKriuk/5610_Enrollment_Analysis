# 5610 Enrollment Analysis

Predicting student dropout in online learning with leak-proof machine-learning pipelines and careful statistical evaluation.

## Project Structure

```
5610/
├── main.py                  # Entry point: runs the full pipeline
├── data/
│   └── online_learning_dropout.csv
├── src/
│   ├── config.py            # Settings and random seed
│   ├── preprocessing.py     # Data cleaning and feature setup
│   ├── modeling.py          # Pipelines, model zoo, nested CV
│   ├── evaluation.py        # Metrics, DeLong, calibration, decision curves
│   ├── statistics_tests.py  # Statistical tests
│   └── plotting.py          # Figures
├── outputs/                 # Generated figures, tables, reports
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Quick run (smaller search, fewer trees)
python main.py --data data/online_learning_dropout.csv --fast

# Full run
python main.py --data data/online_learning_dropout.csv
```

## Methods

- **Models:** prior baseline, logistic regression (L2), elastic-net logit, random forest, gradient boosting, RBF SVM
- **Validation:** repeated nested stratified cross-validation (inner loop tunes, outer loop estimates performance)
- **Metrics:** ROC-AUC, PR-AUC, Brier score, log loss, ECE, MCC, F1, sensitivity and specificity, with bootstrap 95% CIs
- **Model comparison:** DeLong test and Nadeau–Bengio corrected resampled t-test
- **Calibration:** Hosmer–Lemeshow, calibration slope and intercept
- **Decision support:** threshold analysis, decision curves (net benefit), gains curves, subgroup performance
- **Interpretability:** bootstrap coefficient CIs and sign stability

## License

Apache-2.0, see [LICENSE](LICENSE).
