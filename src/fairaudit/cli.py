"""CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fairaudit.data import make_toy
from fairaudit.report import render_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fairness and PII audit")
    parser.add_argument("--csv", type=Path, help="Input CSV (optional; else toy data)")
    parser.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    parser.add_argument("--protected", default="group", help="Protected group column in the CSV")
    parser.add_argument("--privileged", default="A", help="Privileged value in that column")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv) if args.csv else make_toy()
    summary = render_report(df, args.output, protected=args.protected, privileged=args.privileged)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
