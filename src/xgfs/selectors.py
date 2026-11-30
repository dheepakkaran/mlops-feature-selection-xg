"""Feature selectors. Every one is an sklearn transformer, so it is fitted
inside each CV training fold only (the starter fitted them on ALL rows)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression


class CorrelationSelector(BaseEstimator, TransformerMixin):
    """Keep the k features with the highest |Pearson r| to the target,
    then drop any feature with |r| > max_inter to an already-kept one
    (the starter's two correlation steps, but fitted on train rows only)."""

    def __init__(self, k=8, max_inter=0.9):
        self.k = k
        self.max_inter = max_inter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum()) + 1e-12
        r = np.abs(Xc.T @ yc) / denom
        inter = np.abs(np.corrcoef(X, rowvar=False))
        inter = np.nan_to_num(inter)
        kept = []
        for j in np.argsort(-r):
            if len(kept) == self.k:
                break
            if all(inter[j, i] <= self.max_inter for i in kept):
                kept.append(j)
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[kept] = True
        self.n_features_in_ = X.shape[1]
        return self

    def get_support(self):
        return self.support_

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]


def _mi(X, y):
    return mutual_info_classif(X, y, random_state=0)


def make_selector(name, k=8):
    """Return a fresh selector by name. 'all' keeps every feature."""
    if name == "all":
        return "passthrough"
    if name == "correlation":
        return CorrelationSelector(k=k)
    if name == "anova_f":
        return SelectKBest(f_classif, k=k)
    if name == "mutual_info":
        return SelectKBest(_mi, k=k)
    if name == "rfe_logreg":
        return RFE(LogisticRegression(max_iter=2000), n_features_to_select=k)
    if name == "l1_logreg":
        return SelectFromModel(
            LogisticRegression(penalty="l1", solver="liblinear", C=0.05, max_iter=2000),
            max_features=k)
    raise ValueError(f"unknown selector: {name}")


SELECTORS = ["all", "correlation", "anova_f", "mutual_info", "rfe_logreg", "l1_logreg"]
