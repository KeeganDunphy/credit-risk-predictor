import json, math
from pathlib import Path

p = Path(__file__).resolve().parent
r = json.loads((p / "reports/results.json").read_text())
d = json.loads((p / "web-data.json").read_text())
assert all(r.get("checks", {"ok": True}).values()), "A data or split check failed"
assert d["rows"], "No browser evidence rows"
assert len(d["rows"]) == 200
assert sum(x["actual"] for x in d["rows"]) == 60
assert all(0 <= x["probability"] <= 1 for x in d["rows"])
m = r["summary"]["test_metrics"]
assert sum(m[k] for k in ["tp", "tn", "fp", "fn"]) == 200
assert 5 * m["fn"] + m["fp"] == m["cost_units"]
print("Evidence checks passed")
