# MLOps Lab 6: Leak-free feature selection for soccer xG

[![ci](https://github.com/dheepakkaran/mlops-feature-selection-xg/actions/workflows/ci.yml/badge.svg)](https://github.com/dheepakkaran/mlops-feature-selection-xg/actions/workflows/ci.yml)

Course lab: `Labs/Model_Development/Feature_Selection` (Session 9, feature selection).
The untouched starter notebook and data are in `starter/` (first commit), so every later diff is my work.

**Question:** which of the 12 shot features does an xG model actually need, and how do we pick them *without fooling ourselves*?
Data: 2,734 shots (250 goals, 115 matches) from StatsBomb open data, FIFA World Cup 2022 and Euro 2024, the same dataset as my earlier labs. I reused it so the work goes into feature selection, not data cleaning.

### Where to find each README item (TA checklist)

| TA asked for | Section |
|---|---|
| What to install, with versions | [Install](#install-reader-has-nothing-installed) |
| How to set up the environment and dependencies | [Install](#install-reader-has-nothing-installed) |
| Exact steps to run the code | [Run](#run) |
| What a successful run looks like | [What success looks like](#what-success-looks-like) |
| The changes made and what they do | [What I changed and why](#what-i-changed-and-why-core-concept-first) |

## What I changed and why (core concept first)

| # | Starter notebook | This repo | Why it matters |
|---|---|---|---|
| 1 | Correlation, ANOVA-F, RFE, L1 selection are run on **all rows** before the train/test split | Every selector is an sklearn transformer **inside a `Pipeline`**, so it is fitted on each training fold only | Selecting on rows you later test on is data leakage, and it makes the score look better than it is |
| 2 | One random 80/20 split | **5-fold `StratifiedGroupKFold` grouped by match**, so no match is in both train and test | One split is noisy. Shots from the same match are related, so a row split leaks too |
| 3 | `roc_auc_score` on **hard 0/1 predictions** | AUC, **Brier** and log loss on **predicted probabilities** | AUC on hard labels throws away the ranking. xG *is* a probability, so we score the probability |
| 4 | Random forest with no calibration | `class_weight="balanced"` RF wrapped in **`CalibratedClassifierCV(isotonic)`** | Class weights skew probabilities, so I calibrate before comparing selectors (grader ask from Lab 2) |
| 5 | Correlation selector = two manual notebook cells | `CorrelationSelector` class: top-k by abs(r) to the target, then drops a feature with abs(r) > 0.9 to one already kept | The same idea as the starter, but reusable, tested and leak-free |
| 6 | No check of how stable the selection is | `reports/selection_frequency.csv`: share of folds in which each feature was picked | A feature that is picked in 2 of 5 folds is not a reliable choice |
| 7 | No proof that leakage matters | **Leakage drill:** add 100 pure-noise columns, then compare "select on all rows" vs "select inside the pipeline" | Shows the bug with numbers, see below |
| 8 | `df.append`, `Series.iteritems`, `X.drop(col, 1)` (removed in pandas 2) | Not used | The starter does not run on current pandas |
| 9 | No tests, no CI | 14 pytest tests + a GitHub Actions workflow that runs the tests and the full pipeline | Grader asks from Labs 1 and 3 |

## Results (5-fold grouped CV, k = 8 of 12 features)

| Selector | ROC-AUC | Brier (lower is better) | Features |
|---|---|---|---|
| all features | 0.740 | 0.0746 | 12 |
| correlation (top-k, drop duplicates) | 0.747 | **0.0742** | 8 |
| ANOVA F (`SelectKBest`) | 0.726 | 0.0752 | 8 |
| mutual information | 0.734 | 0.0759 | 8 |
| RFE (logistic regression) | 0.743 | 0.0748 | 8 |
| L1 logistic regression | **0.755** | 0.0746 | 8 |
| StatsBomb xG (reference, not a model I trained) | 0.804 | 0.0692 | n/a |

What this shows:
- With 8 of the 12 features, the correlation and L1 selectors do **as well as or better than all 12**. `minute`, `y` and some set-piece flags add noise, not signal.
- `distance`, `angle`, `x` and `one_on_one` are picked in every fold by every method. They are the core of xG.
- StatsBomb is still better because it uses data we don't have (goalkeeper and defender positions, shot body part).

**Leakage drill** (`reports/leakage_drill.json`): 12 real features + 100 noise columns, keep 8.

| | Picked noise columns | CV ROC-AUC |
|---|---|---|
| Starter way: rank on all rows, then CV | 3 of 8 (`noise_022`, `noise_073`, `noise_075`) | 0.740 |
| This repo: rank inside each training fold | noise still fills about half the slots (47.5%): 100 noise vs 12 real columns on 2,734 rows, but every pick is made on training rows only | 0.727 |

The starter way picks noise columns *because* they happen to correlate with goals on the test rows too, so its score is optimistic. The honest number is lower, and it is the one you would see on new matches.

![results](docs/images/results.png)

## Install (reader has nothing installed)

- Python **3.12** (tested on 3.12, Linux). On Windows or macOS, install Python 3.12 from python.org.
- Git.

```bash
git clone https://github.com/dheepakkaran/mlops-feature-selection-xg.git
cd mlops-feature-selection-xg
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # scikit-learn 1.5.2, scipy 1.14.1, pandas 2.2.3, numpy 2.1.3, matplotlib 3.9.2, pytest 8.3.3
```

## Run

```bash
pytest -q                          # 14 passed
PYTHONPATH=src python -m xgfs.run  # Windows PowerShell: $env:PYTHONPATH="src"; python -m xgfs.run
```

It takes about 2 minutes on a laptop.

Troubleshooting:
- `ModuleNotFoundError: No module named 'xgfs'`: run from the repo root with `PYTHONPATH=src` set, as above.
- `python3.12: command not found`: use `python3 -m venv .venv` if your `python3` is 3.12; other versions may give slightly different numbers.

## What success looks like

```
2734 shots, 250 goals, 115 matches, 12 features
all          AUC 0.740  Brier 0.0746  feats 12
correlation  AUC 0.747  Brier 0.0742  feats 8
anova_f      AUC 0.726  Brier 0.0752  feats 8
mutual_info  AUC 0.734  Brier 0.0759  feats 8
rfe_logreg   AUC 0.743  Brier 0.0748  feats 8
l1_logreg    AUC 0.755  Brier 0.0746  feats 8
leakage drill: {'leaky_auc': 0.7396, 'honest_auc': 0.727, 'leaky_picked_noise': 3, 'honest_noise_share_of_slots': 0.475}
```

Terminal run from a fresh clone in a fresh Python 3.12 venv (`pytest` + pipeline, no warnings):

![terminal run](docs/images/terminal-run.png)

Files written: `reports/results.csv`, `reports/selection_frequency.csv`, `reports/leakage_drill.json`, `docs/images/results.png`.

## Layout

```
src/xgfs/data.py       load shots, add noise columns
src/xgfs/selectors.py  CorrelationSelector + make_selector (6 methods)
src/xgfs/evaluate.py   pipeline (scale -> select -> calibrated RF), grouped CV, leaky baseline
src/xgfs/run.py        runs everything, writes reports + plot
tests/                 pytest
starter/               untouched course notebook + data
```

## How the work was done

The first commit is the untouched starter. Each change was one branch and one [pull request](https://github.com/dheepakkaran/mlops-feature-selection-xg/pulls?q=is%3Apr), with CI green on each:

| PR | Change |
|---|---|
| [#1](https://github.com/dheepakkaran/mlops-feature-selection-xg/pull/1) | leak-free selection pipeline, grouped CV, calibrated probabilities (core concept) |
| [#2](https://github.com/dheepakkaran/mlops-feature-selection-xg/pull/2) | pytest suite + GitHub Actions |
| [#3](https://github.com/dheepakkaran/mlops-feature-selection-xg/pull/3) | README |
| [#4](https://github.com/dheepakkaran/mlops-feature-selection-xg/pull/4) | Lab 6 title + fresh-clone screenshot |
| [#5](https://github.com/dheepakkaran/mlops-feature-selection-xg/pull/5) | pin scipy / joblib / threadpoolctl (no warnings) |

## How this lab differs from my Labs 1 to 5

| Lab | Topic | Question |
|---|---|---|
| 1 | GitHub Actions | automate train + evaluate on push |
| 2 | Airflow | schedule training per tournament |
| 3 | MLflow | track runs, register the best model |
| 4 | TFDV | block bad data before training |
| 5 | ELK | log and monitor model predictions |
| **6** | **Feature selection** | **which features to keep, picked without leakage** |
