# fairness-privacy-audit

Tabular **fairness metrics**, **PII regex scan**, toy **membership-inference gap**, and **HTML report**.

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
