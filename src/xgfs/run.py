"""Run every selector + the leakage drill and write reports/ and docs/images/.
Usage: python -m xgfs.run"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import add_noise_features, load_shots
from .evaluate import cv_evaluate, leaky_select, score
from .selectors import SELECTORS

K = 8


def main(data="data/shots.csv", out="reports", img="docs/images"):
    Path(out).mkdir(exist_ok=True)
    Path(img).mkdir(parents=True, exist_ok=True)
    X, y, groups, sb = load_shots(data)
    print(f"{len(X)} shots, {y.sum()} goals, {groups.nunique()} matches, {X.shape[1]} features")

    rows, freq = [], {}
    for name in SELECTORS:
        m, f = cv_evaluate(X, y, groups, name, K)
        rows.append({"selector": name, **m})
        freq[name] = f
        print(f"{name:12s} AUC {m['roc_auc']:.3f}  Brier {m['brier']:.4f}  feats {m['n_features']}")
    res = pd.DataFrame(rows).round(4)
    sb_row = {"selector": "statsbomb_xg (reference)", **score(y, sb), "n_features": None}
    res = pd.concat([res, pd.DataFrame([sb_row]).round(4)], ignore_index=True)
    res.to_csv(f"{out}/results.csv", index=False)
    pd.DataFrame(freq).round(2).to_csv(f"{out}/selection_frequency.csv")

    # Leakage drill: 12 real + 100 noise features, keep 8.
    Xn = add_noise_features(X, n=100, seed=0)
    leaky_feats = leaky_select(Xn, y, K)
    leaky, _ = cv_evaluate(Xn[leaky_feats], y, groups, "all")
    honest, f_honest = cv_evaluate(Xn, y, groups, "correlation", K)
    drill = {
        "leaky_auc": round(float(leaky["roc_auc"]), 4),
        "honest_auc": round(float(honest["roc_auc"]), 4),
        "leaky_picked_noise": sum(c.startswith("noise") for c in leaky_feats),
        "honest_noise_share_of_slots": round(float(f_honest[f_honest.index.str.startswith("noise")].sum() / K), 3),
        "leaky_features": leaky_feats,
    }
    Path(f"{out}/leakage_drill.json").write_text(json.dumps(drill, indent=2))
    print("leakage drill:", {k: v for k, v in drill.items() if k != "leaky_features"})

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    r = res.iloc[:-1]
    ax[0].barh(r["selector"], r["brier"], color="#4C72B0")
    ax[0].axvline(sb_row["brier"], color="k", ls="--", label="StatsBomb xG")
    ax[0].set_xlabel("Brier score (lower is better), 5-fold grouped CV")
    ax[0].set_xlim(min(r["brier"].min(), sb_row["brier"]) * 0.97, max(r["brier"].max(), sb_row["brier"]) * 1.02)
    ax[0].legend()
    pd.DataFrame(freq).T.plot(kind="bar", ax=ax[1], legend=False, width=0.85)
    ax[1].set_ylabel("share of folds feature was picked")
    ax[1].set_title("Selection stability (one colour per feature)")
    ax[1].legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{img}/results.png", dpi=120)
    return res, drill


if __name__ == "__main__":
    main()
