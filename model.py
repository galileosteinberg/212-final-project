"""
Trained logistic-regression vote model — preference + constraint + context.

Loads `data/constraint_test_predictions.csv`, trains sklearn LogisticRegression
on the three precomputed features against the `label` column, and exposes
trained weights + a fast (bioguide_id, rollnumber) feature lookup.

The dashboard does *not* call sklearn at inference time — it computes the
sigmoid manually so the user can override each weight with a slider.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "constraint_test_predictions.csv"

FEATURES = ["preference_score", "constraint_score", "linear_context_score"]
WEIGHT_KEYS = ("preference", "constraint", "context", "bias")


def load_features() -> pd.DataFrame:
    """Load the predictions CSV and split vote_id into session + rollnumber.

    vote_id format: "<congress>_<session>_<rollnumber>" — e.g. "118_1_104".
    Within a single Congress the rollnumber resets each session, so the
    (session, rollnumber) pair is required to uniquely identify a roll call.
    """
    df = pd.read_csv(CSV_PATH)
    parts = df["vote_id"].str.split("_", expand=True)
    df["session"]    = parts[1].astype(int)
    df["rollnumber"] = parts[2].astype(int)
    return df


def train(df: pd.DataFrame | None = None) -> dict:
    """Train LR on the three features and return trained weights as a dict.

    Returns: {"preference": w_p, "constraint": w_c, "context": w_x, "bias": b,
              "accuracy": float, "n_train": int}
    """
    if df is None:
        df = load_features()
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    return {
        "preference": float(clf.coef_[0][0]),
        "constraint": float(clf.coef_[0][1]),
        "context":    float(clf.coef_[0][2]),
        "bias":       float(clf.intercept_[0]),
        "accuracy":   float(clf.score(X, y)),
        "n_train":    int(len(y)),
    }


def manual_predict(pref: float, cstr: float, ctx: float, weights: dict) -> tuple[float, float]:
    """Manual sigmoid using user-supplied weights. Returns (logit, p_yea)."""
    z = (weights["preference"] * pref
         + weights["constraint"] * cstr
         + weights["context"]    * ctx
         + weights["bias"])
    return float(z), float(1.0 / (1.0 + np.exp(-z)))


def feature_lookup(df: pd.DataFrame) -> dict[tuple[str, int, int], dict]:
    """Build a {(bioguide_id, session, rollnumber): {features…}} dict."""
    keep = ["bioguide_id", "session", "rollnumber", *FEATURES, "label"]
    sub = df[keep]
    out = {}
    for r in sub.itertuples(index=False):
        out[(r.bioguide_id, int(r.session), int(r.rollnumber))] = {
            "preference_score": float(r.preference_score),
            "constraint_score": float(r.constraint_score),
            "linear_context_score": float(r.linear_context_score),
            "label": int(r.label),
        }
    return out


if __name__ == "__main__":
    df = load_features()
    w = train(df)
    print("trained weights:", {k: round(v, 4) for k, v in w.items() if k in WEIGHT_KEYS})
    print(f"accuracy: {w['accuracy']:.4f}  on n={w['n_train']}")
    print(f"unique bioguides: {df['bioguide_id'].nunique()}  unique rollnumbers: {df['rollnumber'].nunique()}")

    # spot-check manual_predict against the CSV's stored sklearn-trained probabilities
    sample = df.head(5)
    for _, row in sample.iterrows():
        z, p = manual_predict(row.preference_score, row.constraint_score,
                              row.linear_context_score, w)
        print(f"  manual p={p:.4f}  csv-stored p={row.probability:.4f}  label={row.label}")
