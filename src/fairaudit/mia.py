"""Toy label-prediction generalization gap (train vs holdout loss)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def membership_risk_score(df: pd.DataFrame, *, seed: int = 0) -> dict:
    """Return a label-prediction generalization gap; this is not a membership attack."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    missing = [column for column in ("score", "approved") if column not in df.columns]
    if missing:
        raise ValueError(f"required evaluation columns are missing: {', '.join(missing)}")
    if df.empty:
        raise ValueError("evaluation data must contain at least one row")

    scores = pd.to_numeric(df["score"], errors="coerce")
    if scores.isna().any() or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("score must contain only finite numeric values")
    y = df["approved"]
    if y.isna().any() or not y.isin((0, 1)).all():
        raise ValueError("approved must contain only binary 0/1 labels with no missing values")
    if y.value_counts().min() < 2:
        raise ValueError("evaluation data needs at least two examples of each label")

    x_tr, x_te, y_tr, y_te = train_test_split(
        scores.to_numpy(dtype=float).reshape(-1, 1),
        y.to_numpy(),
        test_size=0.3,
        random_state=seed,
        stratify=y,
    )
    clf = LogisticRegression(max_iter=500)
    clf.fit(x_tr, y_tr)
    p_tr = clf.predict_proba(x_tr)[:, 1]
    p_te = clf.predict_proba(x_te)[:, 1]
    loss = lambda p, yy: -np.mean(yy * np.log(p + 1e-9) + (1 - yy) * np.log(1 - p + 1e-9))
    gap = float(loss(p_te, y_te) - loss(p_tr, y_tr))
    return {"train_loss": float(loss(p_tr, y_tr)), "test_loss": float(loss(p_te, y_te)), "gap": gap}
