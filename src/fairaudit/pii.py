"""Lightweight PII pattern scan."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


@dataclass(frozen=True)
class PiiFinding:
    column: str
    pattern: str
    count: int


def scan_frame(df: pd.DataFrame) -> list[PiiFinding]:
    findings: list[PiiFinding] = []
    text_columns = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in text_columns:
        series = df[col].fillna("").astype(str)
        for name, pat in [("email", EMAIL), ("ssn", SSN)]:
            hits = int(series.str.contains(pat).sum())
            if hits:
                findings.append(PiiFinding(column=str(col), pattern=name, count=hits))
    return findings
