"""Bound arm B0: a dose coefficient of zero for every outcome (the value the claims are stated against)."""
import json
import sys
from pathlib import Path

NAMES = ["public", "preventive", "unmet", "gap", "uninsured"]
Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
Path(sys.argv[1], "metrics.json").write_text(json.dumps({f"test/{n}_b": 0.0 for n in NAMES}, indent=1))
