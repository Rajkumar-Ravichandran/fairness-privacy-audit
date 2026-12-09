# Fairness & Privacy Audit Kit — Plan (wave 3)

**Goal:** One tabular dataset; emit HTML report with group fairness metrics, a basic PII regex scan, and a toy approval-prediction generalization-gap diagnostic. The diagnostic is not a membership-inference attack.

**Deliverables:** `audit run data.csv --protected gender` → `report.html`; pytest on known skewed toy data.
