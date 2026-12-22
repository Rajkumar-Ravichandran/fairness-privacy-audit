"""HTML report."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
from jinja2 import Template

from fairaudit.fairness import approval_rates, disparate_impact, equalized_odds_gap
from fairaudit.mia import membership_risk_score
from fairaudit.pii import scan_frame

TEMPLATE = Template(
    """
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Audit report</title>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;line-height:1.5;max-width:800px;margin:2rem auto;padding:0 1rem;color:#202938}
.table-scroll{max-width:100%;overflow-x:auto;overscroll-behavior-x:contain;margin:1rem 0}
table{border-collapse:collapse;width:max-content;min-width:100%;white-space:nowrap}
th,td{border:1px solid #ccc;padding:.5rem .65rem;text-align:left}
th{background:#f3f5f8}
.scroll-hint{margin:0 0 .35rem;font-size:.8rem;color:#566176}
.table-scroll:focus{outline:2px solid #3569a8;outline-offset:2px}
@media(min-width:640px){.scroll-hint{display:none}}
</style></head><body>
<h1>Fairness &amp; privacy audit</h1>
<h2>Approval rates (95% Wilson intervals)</h2>
<div class="table-scroll" role="region" aria-label="Approval rates by group" tabindex="0">
<p class="scroll-hint">Scroll horizontally to see all columns</p>{{ rates_table }}</div>
<h2>Metrics</h2>
<ul>
<li>Disparate impact (minimum non-privileged / privileged group rate): <strong>{{ di }}</strong></li>
<li>Equalized odds gap (tpr+fpr spread): <strong>{{ eog }}</strong></li>
<li>Approval prediction generalization loss gap (test − train; positive = larger gap): <strong>{{ mia_gap }}</strong></li>
</ul>
<h2>PII findings</h2>
<div class="table-scroll" role="region" aria-label="PII findings" tabindex="0">
<p class="scroll-hint">Scroll horizontally to see all columns</p>{{ pii_table }}</div>
</body></html>
"""
)


def render_report(df, path: Path, *, protected: str = "group", privileged: str = "A") -> dict:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"report output must not be a symlink: {path}")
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
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(html)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return {
        "protected": protected,
        "privileged": privileged,
        "disparate_impact": di,
        "equalized_odds_gap": eog,
        "pii_findings": len(pii),
        **mia,
    }
