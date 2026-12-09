from pathlib import Path

import pandas as pd
import pytest

from fairaudit.data import make_toy
from fairaudit.fairness import disparate_impact
from fairaudit.pii import scan_frame
from fairaudit.report import render_report


def test_disparate_impact_below_one_on_toy() -> None:
    df = make_toy(seed=1)
    di = disparate_impact(df)
    assert di < 0.95


def test_disparate_impact_rejects_zero_privileged_rate() -> None:
    df = pd.DataFrame({"group": ["A", "A", "B"], "approved": [0, 0, 1]})

    with pytest.raises(ValueError, match="zero approval rate"):
        disparate_impact(df)


def test_disparate_impact_uses_unrounded_approval_rates() -> None:
    df = pd.DataFrame(
        {
            "group": ["A"] * 7 + ["B"] * 4,
            "approved": [1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        }
    )

    assert disparate_impact(df) == pytest.approx(7 / 12)


def test_pii_detects_email() -> None:
    df = make_toy(seed=2)
    findings = scan_frame(df)
    assert any(f.pattern == "email" for f in findings)


def test_pii_scans_categorical_columns() -> None:
    df = pd.DataFrame(
        {
            "email": pd.Categorical(["user@example.com", "safe"]),
            "identifier": pd.Categorical(["123-45-6789", "private"]),
        }
    )

    findings = scan_frame(df)

    assert {(finding.column, finding.pattern, finding.count) for finding in findings} == {
        ("email", "email", 1),
        ("identifier", "ssn", 1),
    }


def test_report_writes(tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    summary = render_report(make_toy(500, seed=3), out)
    assert out.is_file()
    assert "disparate_impact" in summary
    assert "MIA loss gap (test − train" in out.read_text(encoding="utf-8")
