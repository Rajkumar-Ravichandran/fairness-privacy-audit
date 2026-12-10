# fairness-privacy-audit

Tabular **fairness metrics**, **PII regex scan**, a toy **approval prediction generalization gap**, and **HTML report**. The loss gap compares a label predictor's training and holdout loss; it is not a membership-inference attack or a privacy guarantee.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check && make demo
```

Open `report.html` in a browser.
Group approval rates include 95% Wilson intervals to show their sampling uncertainty; treat them as descriptive context rather than a fairness determination.

For another protected column, pass its name and privileged category:

```bash
audit --csv applicants.csv --protected gender --privileged woman -o report.html --json
```

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).
