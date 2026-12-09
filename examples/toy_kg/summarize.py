"""Print the headline numbers of `lince evaluate` (JSON on stdin)."""

import json
import sys

res = json.load(sys.stdin)
print(f"{'profile':<10}{'accuracy':>10}{'cand. recall':>14}{'p50 ms':>9}")
for name, r in res.items():
    print(
        f"{name:<10}{r['accuracy']:>10.3f}{r['candidate_recall']:>14.3f}{r['latency_ms']['p50']:>9.1f}"
    )
