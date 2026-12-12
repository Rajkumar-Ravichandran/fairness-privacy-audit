"""Group fairness metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _wilson_interval(
    successes: int, observations: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval for a binomial rate."""
    rate = successes / observations
    z_squared = z * z
    denominator = 1 + z_squared / observations
    center = (rate + z_squared / (2 * observations)) / denominator
    margin = (
        z
        * np.sqrt(rate * (1 - rate) / observations + z_squared / (4 * observations * observations))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _validate_audit_columns(df: pd.DataFrame, label: str, protected: str) -> None:
    missing = [column for column in (label, protected) if column not in df.columns]
    if missing:
        raise ValueError(f"required audit columns are missing: {', '.join(missing)}")
    if df.empty:
        raise ValueError("audit data must contain at least one row")
    if df[protected].isna().any():
        raise ValueError(f"{protected} must not contain missing values")
    if df[label].isna().any() or not df[label].isin((0, 1)).all():
        raise ValueError(f"{label} must contain only binary 0/1 labels with no missing values")


def approval_rates(
    df: pd.DataFrame, label: str = "approved", protected: str = "group"
) -> pd.DataFrame:
    """Return group rates, counts, and 95% Wilson intervals for the rates."""
    _validate_audit_columns(df, label, protected)
    g = df.groupby(protected, observed=True).agg(
        approval_rate=(label, "mean"), n=(label, "count"), successes=(label, "sum")
    )
    intervals = [
        _wilson_interval(int(successes), int(count))
        for successes, count in zip(g["successes"], g["n"], strict=True)
    ]
    g["ci_lower_95"] = [lower for lower, _ in intervals]
    g["ci_upper_95"] = [upper for _, upper in intervals]
    g["approval_rate"] = g["approval_rate"].round(4)
    g[["ci_lower_95", "ci_upper_95"]] = g[["ci_lower_95", "ci_upper_95"]].round(4)
    g = g.drop(columns="successes")
    return g.reset_index()


def disparate_impact(df: pd.DataFrame, privileged: str = "A", protected: str = "group") -> float:
    # Use unrounded rates for the ratio; approval_rates rounds only for report display.
    _validate_audit_columns(df, "approved", protected)
    rates = df.groupby(protected, observed=True)["approved"].mean()
    if privileged not in rates.index:
        raise ValueError(f"privileged group {privileged} missing")
    if rates[privileged] == 0:
        raise ValueError("privileged group has zero approval rate; disparate impact is undefined")
    others = [c for c in rates.index if c != privileged]
    if not others:
        raise ValueError("at least two observed groups are required for disparate impact")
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
    _validate_audit_columns(df, label, protected)
    if score_col not in df.columns:
        raise ValueError(f"required audit column is missing: {score_col}")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
    ):
        raise ValueError("threshold must be a finite number")
    scores = pd.to_numeric(df[score_col], errors="coerce")
    if scores.isna().any() or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError(f"{score_col} must contain only finite numeric values")

    work = df.copy()
    work[score_col] = scores
    work["pred"] = (work[score_col] >= threshold).astype(int)
    gaps = []
    for g_val, sub in work.groupby(protected, observed=True):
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
