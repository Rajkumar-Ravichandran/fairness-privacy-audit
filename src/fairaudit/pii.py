"""Lightweight PII pattern scan."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pandas as pd

EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
UNFORMATTED_SSN = re.compile(r"^\d{9}$")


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
    numeric_columns = df.select_dtypes(include=["number"]).columns
    for col in numeric_columns:
        hits = 0
        for value in df[col].dropna():
            if isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if (
                math.isfinite(number)
                and number.is_integer()
                and UNFORMATTED_SSN.fullmatch(str(int(number)))
            ):
                hits += 1
        if hits:
            findings.append(
                PiiFinding(column=str(col), pattern="possible_unformatted_ssn", count=hits)
            )
    return findings
