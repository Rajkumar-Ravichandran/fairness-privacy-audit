"""HTML report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Template

from fairaudit.fairness import approval_rates, disparate_impact, equalized_odds_gap
from fairaudit.mia import membership_risk_score
from fairaudit.pii import scan_frame

TEMPLATE = Template(
    """
<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Audit report</title>
<style>body{font-family:system-ui;max-width:800px;margin:2rem auto} table{border-collapse:collapse;width:100%}
th,td{border:1px solid #ccc;padding:.4rem}</style></head><body>
<h1>Fairness &amp; privacy audit</h1>
<h2>Approval rates with 95% Wilson intervals</h2>
{{ rates_table }}
<h2>Metrics</h2>
<ul>
<li>Disparate impact (minimum non-privileged / privileged group rate): <strong>{{ di }}</strong></li>
<li>Equalized odds gap (tpr+fpr spread): <strong>{{ eog }}</strong></li>
<li>Approval prediction generalization loss gap (test − train; positive = larger gap): <strong>{{ mia_gap }}</strong></li>
</ul>
<h2>PII findings</h2>
{{ pii_table }}
</body></html>
"""
)


def render_report(df, path: Path, *, protected: str = "group", privileged: str = "A") -> dict:
    rates = approval_rates(df, protected=protected)
    di = disparate_impact(df, privileged=privileged, protected=protected)
    eog = equalized_odds_gap(df, protected=protected)
    pii = scan_frame(df)
    mia = membership_risk_score(df)
    rates_table = rates.to_html(index=False)
    pii_rows = [{"column": f.column, "pattern": f.pattern, "count": f.count} for f in pii]
    pii_table = "<p>None</p>" if not pii_rows else pd.DataFrame(pii_rows).to_html(index=False)
    html = TEMPLATE.render(
        rates_table=rates_table,
        di=round(di, 4),
        eog=round(eog, 4),
        mia_gap=round(mia["gap"], 4),
        pii_table=pii_table,
    )
    path.write_text(html, encoding="utf-8")
    return {
        "protected": protected,
        "privileged": privileged,
        "disparate_impact": di,
        "equalized_odds_gap": eog,
        "pii_findings": len(pii),
        **mia,
    }
