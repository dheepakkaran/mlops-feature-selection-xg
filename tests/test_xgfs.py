import numpy as np
import pandas as pd
import pytest

from xgfs.data import FEATURES, add_noise_features, load_shots
from xgfs.evaluate import cv_evaluate, leaky_select, make_pipeline
from xgfs.selectors import SELECTORS, CorrelationSelector, make_selector


@pytest.fixture(scope="module")
def shots():
    return load_shots("data/shots.csv")


def test_load_shots_shapes(shots):
    X, y, groups, sb = shots
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == len(groups) == len(sb) > 2000
    assert set(y.unique()) == {0, 1}
    assert "statsbomb_xg" not in X.columns  # baseline must not be a feature


def test_load_shots_missing_column(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_shots(p)


def test_noise_features_appended(shots):
    X = shots[0]
    Xn = add_noise_features(X, n=5)
    assert Xn.shape == (len(X), X.shape[1] + 5)
    assert all(c.startswith("noise_") for c in Xn.columns[-5:])


def test_correlation_selector_picks_signal_and_drops_duplicates():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    signal = y + rng.normal(0, 0.3, 500)
    X = np.column_stack([rng.normal(size=500), signal, signal * 2.0, rng.normal(size=500)])
    sel = CorrelationSelector(k=2, max_inter=0.9).fit(X, y)
    sup = sel.get_support()
    assert sup[1] != sup[2]              # signal kept once, its copy dropped
    assert sel.transform(X).shape == (500, 2)


@pytest.mark.parametrize("name", SELECTORS)
def test_every_selector_builds(name):
    assert make_selector(name, 4) is not None


def test_unknown_selector():
    with pytest.raises(ValueError):
        make_selector("magic")


def test_pipeline_outputs_probabilities(shots):
    X, y, _, _ = shots
    pipe = make_pipeline("anova_f", k=4).fit(X.iloc[:1500], y.iloc[:1500])
    p = pipe.predict_proba(X.iloc[1500:])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert len(np.unique(p)) > 2  # real probabilities, not hard labels


def test_cv_evaluate_beats_chance(shots):
    X, y, g, _ = shots
    m, freq = cv_evaluate(X, y, g, "correlation", k=4, n_splits=3)
    assert m["roc_auc"] > 0.7
    assert m["brier"] < y.mean() * (1 - y.mean())  # better than predicting the base rate
    assert freq.between(0, 1).all()


def test_leaky_selection_picks_noise_on_small_data():
    # with few rows and many noise columns, ranking on ALL rows picks noise
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 2, 60))
    X = add_noise_features(pd.DataFrame({"sig": y + rng.normal(0, 2, 60)}), n=200, seed=2)
    picked = leaky_select(X, y, k=5)
    assert any(c.startswith("noise") for c in picked)
