from pathlib import Path

import pandas as pd
import pytest

from fairaudit.cli import main
from fairaudit.data import make_toy
from fairaudit.fairness import approval_rates, disparate_impact, equalized_odds_gap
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


def test_approval_rates_include_wilson_intervals_for_small_groups() -> None:
    rates = approval_rates(
        pd.DataFrame({"group": ["all-approved", "all-denied"], "approved": [1, 0]})
    ).set_index("group")

    assert rates.loc["all-approved", "approval_rate"] == 1.0
    assert rates.loc["all-approved", "ci_lower_95"] == pytest.approx(0.2065)
    assert rates.loc["all-approved", "ci_upper_95"] == 1.0
    assert rates.loc["all-denied", "ci_lower_95"] == 0.0
    assert rates.loc["all-denied", "ci_upper_95"] == pytest.approx(0.7935)
    assert rates["n"].tolist() == [1, 1]


def test_equalized_odds_rejects_groups_missing_an_outcome_class() -> None:
    df = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "approved": [1, 1, 0, 1],
            "score": [0.9, 0.8, 0.2, 0.7],
        }
    )

    with pytest.raises(ValueError, match="group A must contain both"):
        equalized_odds_gap(df)


def test_equalized_odds_requires_multiple_groups() -> None:
    df = pd.DataFrame({"group": ["A", "A"], "approved": [0, 1], "score": [0.2, 0.8]})

    with pytest.raises(ValueError, match="at least two groups"):
        equalized_odds_gap(df)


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


def test_pii_flags_numeric_nine_digit_values_as_possible_ssn_only() -> None:
    df = pd.DataFrame(
        {
            "numeric_id": pd.Series([123456789, None], dtype="float64"),
            "amount": [123456789.25, 42.0],
            "formatted": ["123-45-6789", "ordinary text"],
        }
    )

    findings = scan_frame(df)

    assert {(finding.column, finding.pattern, finding.count) for finding in findings} == {
        ("numeric_id", "possible_unformatted_ssn", 1),
        ("formatted", "ssn", 1),
    }


def test_report_writes(tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    summary = render_report(make_toy(500, seed=3), out)
    assert out.is_file()
    assert "disparate_impact" in summary
    report = out.read_text(encoding="utf-8")
    assert '<html lang="en">' in report
    assert "Approval rates (95% Wilson intervals)" in report
    assert "ci_lower_95" in report and "ci_upper_95" in report
    assert "Approval prediction generalization loss gap (test − train" in report
    assert "membership inference" not in report.lower()
    assert 'role="region" aria-label="Approval rates by group" tabindex="0"' in report
    assert 'role="region" aria-label="PII findings" tabindex="0"' in report
    assert "overflow-x:auto" in report
    assert "Scroll horizontally to see all columns" in report


def test_report_accepts_configurable_protected_and_privileged_groups(tmp_path: Path) -> None:
    frame = make_toy(500, seed=19).rename(columns={"group": "gender"})
    out = tmp_path / "custom.html"

    summary = render_report(frame, out, protected="gender", privileged="B")

    assert summary["protected"] == "gender"
    assert summary["privileged"] == "B"
    assert "gender" in out.read_text(encoding="utf-8")


def test_cli_passes_protected_group_options(tmp_path: Path, capsys) -> None:
    frame = make_toy(500, seed=21).rename(columns={"group": "gender"})
    csv_path = tmp_path / "input.csv"
    out = tmp_path / "report.html"
    frame.to_csv(csv_path, index=False)

    main(
        [
            "--csv",
            str(csv_path),
            "--protected",
            "gender",
            "--privileged",
            "B",
            "-o",
            str(out),
            "--json",
        ]
    )

    import json

    summary = json.loads(capsys.readouterr().out)
    assert summary["protected"] == "gender"
    assert summary["privileged"] == "B"
    assert out.is_file()


def test_cli_refuses_to_overwrite_input_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "applicants.csv"
    original = make_toy(500, seed=31)
    original.to_csv(csv_path, index=False)
    before = csv_path.read_bytes()

    with pytest.raises(SystemExit, match="2"):
        main(["--csv", str(csv_path), "--output", str(csv_path)])

    assert csv_path.read_bytes() == before


def test_cli_refuses_symlink_output_without_changing_target(tmp_path: Path) -> None:
    csv_path = tmp_path / "applicants.csv"
    target = tmp_path / "important.txt"
    output = tmp_path / "report.html"
    make_toy(500, seed=32).to_csv(csv_path, index=False)
    target.write_text("keep this file", encoding="utf-8")
    output.symlink_to(target)

    with pytest.raises(SystemExit, match="2"):
        main(["--csv", str(csv_path), "--output", str(output)])

    assert output.is_symlink()
    assert target.read_text(encoding="utf-8") == "keep this file"


def test_report_writer_refuses_symlink_output(tmp_path: Path) -> None:
    target = tmp_path / "important.html"
    output = tmp_path / "report.html"
    target.write_text("keep this report", encoding="utf-8")
    output.symlink_to(target)

    with pytest.raises(ValueError, match="must not be a symlink"):
        render_report(make_toy(500, seed=33), output)

    assert target.read_text(encoding="utf-8") == "keep this report"


def test_fairness_metrics_reject_missing_groups_and_nonbinary_labels() -> None:
    with pytest.raises(ValueError, match="group must not contain missing"):
        approval_rates(pd.DataFrame({"group": ["A", None], "approved": [1, 0]}))
    with pytest.raises(ValueError, match="binary 0/1"):
        disparate_impact(pd.DataFrame({"group": ["A", "B"], "approved": [1, 2]}))


def test_disparate_impact_rejects_single_observed_group() -> None:
    df = pd.DataFrame(
        {"group": pd.Categorical(["A", "A"], categories=["A", "B"]), "approved": [1, 0]}
    )

    with pytest.raises(ValueError, match="at least two observed groups"):
        disparate_impact(df)


def test_equalized_odds_rejects_invalid_scores_and_thresholds() -> None:
    df = pd.DataFrame(
        {"group": ["A", "A", "B", "B"], "approved": [0, 1, 0, 1], "score": [0.1, 0.9, 0.2, 0.8]}
    )
    invalid_scores = df.assign(score=[0.1, float("nan"), 0.2, 0.8])
    with pytest.raises(ValueError, match="finite numeric"):
        equalized_odds_gap(invalid_scores)
    with pytest.raises(ValueError, match="threshold must be a finite number"):
        equalized_odds_gap(df, threshold=float("nan"))


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_toy_data_rejects_invalid_sample_counts(n) -> None:
    with pytest.raises(ValueError, match="n must be a positive integer"):
        make_toy(n=n)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_toy_data_rejects_invalid_seeds(seed) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        make_toy(seed=seed)
