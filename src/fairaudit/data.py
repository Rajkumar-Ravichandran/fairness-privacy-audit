"""Toy lending-style dataset with group skew."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_toy(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], size=n, p=[0.55, 0.45])
    score = rng.normal(0.5, 0.15, size=n) + np.where(group == "B", -0.08, 0.02)
    approve_prob = 1 / (1 + np.exp(-(score - 0.45) * 8))
    approved = rng.binomial(1, approve_prob)
    email = np.where(rng.random(n) < 0.02, "user@example.com", "")
    return pd.DataFrame(
        {
            "applicant_id": [f"app_{i:05d}" for i in range(n)],
            "group": group,
            "score": np.round(score, 4),
            "approved": approved,
            "notes": email,
        }
    )
