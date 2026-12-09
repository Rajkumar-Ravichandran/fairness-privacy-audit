"""Group fairness metrics."""

from __future__ import annotations

import pandas as pd


def approval_rates(
    df: pd.DataFrame, label: str = "approved", protected: str = "group"
) -> pd.DataFrame:
    g = df.groupby(protected)[label].agg(["mean", "count"])
    g.columns = ["approval_rate", "n"]
    g["approval_rate"] = g["approval_rate"].round(4)
    return g.reset_index()


def disparate_impact(df: pd.DataFrame, privileged: str = "A", protected: str = "group") -> float:
    # Use unrounded rates for the ratio; approval_rates rounds only for report display.
    rates = df.groupby(protected)["approved"].mean()
    if privileged not in rates.index:
        raise ValueError(f"privileged group {privileged} missing")
    if rates[privileged] == 0:
        raise ValueError("privileged group has zero approval rate; disparate impact is undefined")
    others = [c for c in rates.index if c != privileged]
    if not others:
        return 1.0
    ref = float(rates[privileged])
    return float(min(rates[c] / ref if ref else 0.0 for c in others))


def equalized_odds_gap(
    df: pd.DataFrame,
    *,
    label: str = "approved",
    score_col: str = "score",
    protected: str = "group",
    threshold: float = 0.5,
) -> float:
    work = df.copy()
    work["pred"] = (work[score_col] >= threshold).astype(int)
    gaps = []
    for g_val, sub in work.groupby(protected):
        positives = sub.loc[sub[label] == 1, "pred"]
        negatives = sub.loc[sub[label] == 0, "pred"]
        if positives.empty or negatives.empty:
            raise ValueError(
                f"group {g_val} must contain both positive and negative labels "
                "to compute equalized odds"
            )
        tpr = positives.mean()
        fpr = negatives.mean()
        gaps.append((g_val, tpr, fpr))
    if len(gaps) < 2:
        raise ValueError("at least two groups are required to compute equalized odds")
    tprs = [g[1] for g in gaps]
    fprs = [g[2] for g in gaps]
    return float(max(tprs) - min(tprs) + max(fprs) - min(fprs))
