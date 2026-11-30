"""Load the xG shots data (StatsBomb open data, WC 2022 + Euro 2024)."""
import numpy as np
import pandas as pd

FEATURES = [
    "minute", "x", "y", "distance", "angle", "is_header", "first_time",
    "under_pressure", "one_on_one", "from_free_kick", "from_counter", "from_set_piece",
]
TARGET = "is_goal"


def load_shots(path="data/shots.csv"):
    """Return X (features), y (goal 0/1), groups (match_id) and the StatsBomb xG baseline."""
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET, "match_id"]) - set(df.columns)
    if missing:
        raise ValueError(f"shots file is missing columns: {sorted(missing)}")
    df = df.dropna(subset=FEATURES + [TARGET])
    return df[FEATURES].astype(float), df[TARGET].astype(int), df["match_id"], df["statsbomb_xg"]


def add_noise_features(X, n=100, seed=0):
    """Append n pure-noise columns. Used to prove that selecting on all rows leaks."""
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(rng.normal(size=(len(X), n)), index=X.index,
                         columns=[f"noise_{i:03d}" for i in range(n)])
    return pd.concat([X, noise], axis=1)
