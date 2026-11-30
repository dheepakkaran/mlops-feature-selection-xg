"""Grouped cross-validation with selection INSIDE the pipeline, scored on
calibrated probabilities (the starter scored ROC-AUC on hard 0/1 labels)."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .selectors import make_selector


def make_model(seed=47):
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, criterion="entropy",
                                class_weight="balanced", random_state=seed, n_jobs=-1)
    # class weights skew probabilities -> calibrate (grader ask from Lab 2)
    return CalibratedClassifierCV(rf, method="isotonic", cv=3)


def make_pipeline(selector_name, k=8, seed=47):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", make_selector(selector_name, k)),
        ("model", make_model(seed)),
    ])


def score(y, p):
    return {"roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p)}


def cv_evaluate(X, y, groups, selector_name, k=8, n_splits=5, seed=47):
    """Out-of-fold probabilities with folds split by match (no match in train and test).
    Returns (metrics dict, per-feature selection frequency Series)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    chosen = pd.Series(0.0, index=X.columns)
    for tr, te in cv.split(X, y, groups):
        pipe = make_pipeline(selector_name, k, seed)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        sel = pipe.named_steps["select"]
        mask = np.ones(X.shape[1], bool) if sel == "passthrough" else sel.get_support()
        chosen[mask] += 1
    out = score(y, oof)
    out["n_features"] = k if selector_name != "all" else X.shape[1]
    return out, chosen / n_splits


def leaky_select(X, y, k=8):
    """The starter's way: rank features by correlation on ALL rows, before any split."""
    r = X.apply(lambda c: abs(np.corrcoef(c, y)[0, 1]))
    return list(r.sort_values(ascending=False).index[:k])
