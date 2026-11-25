"""Toy membership-inference signal (train vs holdout loss gap)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def membership_risk_score(df: pd.DataFrame, *, seed: int = 0) -> dict:
    """Higher gap suggests easier membership attack (demo only)."""
    x = df[["score"]].values
    y = df["approved"].values
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=seed)
    clf = LogisticRegression(max_iter=500)
    clf.fit(x_tr, y_tr)
    p_tr = clf.predict_proba(x_tr)[:, 1]
    p_te = clf.predict_proba(x_te)[:, 1]
    loss = lambda p, yy: -np.mean(yy * np.log(p + 1e-9) + (1 - yy) * np.log(1 - p + 1e-9))
    gap = float(loss(p_te, y_te) - loss(p_tr, y_tr))
    return {"train_loss": float(loss(p_tr, y_tr)), "test_loss": float(loss(p_te, y_te)), "gap": gap}
