# Case study — audit before deploy

**Toy data:** Group B has lower scores and approval rate.

**Output:** Disparate impact &lt; 0.85 triggers review; PII column scan lists email hits in `notes`.

**Skeptic:** “Regex is not DLP.”  
**Response:** Wave 3 ships **auditable artifacts**; enterprise DLP is out of scope.