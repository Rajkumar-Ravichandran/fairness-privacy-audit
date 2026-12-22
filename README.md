# fairness-privacy-audit

Tabular **fairness metrics** with 95% Wilson intervals for group approval rates, a **PII regex scan**, a toy **approval prediction generalization gap**, and **HTML report**. The PII scan flags formatted email and SSN patterns, plus possible unformatted nine-digit SSNs in numeric columns. The unformatted check is a heuristic and can flag ordinary numeric IDs. The loss gap compares a label predictor's training and holdout loss; it is not a membership-inference attack or a privacy guarantee.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

Open `report.html` in a browser.

For another protected column, pass its name and privileged category:

```bash
audit --csv applicants.csv --protected gender --privileged woman -o report.html --json
```

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).
