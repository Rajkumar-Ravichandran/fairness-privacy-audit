from pathlib import Path

from fairaudit.data import make_toy
from fairaudit.fairness import disparate_impact
from fairaudit.pii import scan_frame
from fairaudit.report import render_report


def test_disparate_impact_below_one_on_toy() -> None:
    df = make_toy(seed=1)
    di = disparate_impact(df)
    assert di < 0.95


def test_pii_detects_email() -> None:
    df = make_toy(seed=2)
    findings = scan_frame(df)
    assert any(f.pattern == "email" for f in findings)


def test_report_writes(tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    summary = render_report(make_toy(500, seed=3), out)
    assert out.is_file()
    assert "disparate_impact" in summary
