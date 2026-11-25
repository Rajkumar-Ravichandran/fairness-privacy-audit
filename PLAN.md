# Fairness & Privacy Audit Kit — Plan (wave 3)

**Goal:** One tabular dataset; emit HTML report with group fairness metrics + basic PII regex scan + optional membership-inference toy demo.

**Deliverables:** `audit run data.csv --protected gender` → `report.html`; pytest on known skewed toy data.