"""CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from fairaudit.data import make_toy
from fairaudit.report import render_report


def _validate_output_path(input_path: Path | None, output_path: Path) -> None:
    if output_path.is_symlink():
        raise ValueError(f"output path must not be a symlink: {output_path}")
    if output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")
    if input_path is None:
        return
    try:
        same_file = (
            input_path.exists()
            and output_path.exists()
            and os.path.samefile(input_path, output_path)
        )
    except OSError:
        same_file = False
    if same_file or input_path.resolve() == output_path.resolve():
        raise ValueError("output path must differ from the input CSV")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fairness and PII audit")
    parser.add_argument("--csv", type=Path, help="Input CSV (optional; else toy data)")
    parser.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    parser.add_argument("--protected", default="group", help="Protected group column in the CSV")
    parser.add_argument("--privileged", default="A", help="Privileged value in that column")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        _validate_output_path(args.csv, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    df = pd.read_csv(args.csv) if args.csv else make_toy()
    summary = render_report(df, args.output, protected=args.protected, privileged=args.privileged)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
