"""Collect and validate --nocapture output from the paired CPU traversal test."""

import csv
import json
import statistics
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_text()
assert "1 passed; 0 failed" in data and "DISCARD collision" not in data
items = [json.loads(line.partition("SIMD ")[2]) for line in data.splitlines() if "SIMD {" in line]
assert len(items) == 40
dest = Path(sys.argv[2]) / "round1"
(dest / "simd.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items))
with (dest / "simd.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["triangles", "coherent", "rays", "op", "baseline_ms", "neon_ms", "gain"])
    for n in [4096, 65536]:
        for coherent in [True, False]:
            for op in ["near_ms", "shadow_ms"]:
                medians = []
                for neon in [False, True]:
                    group = [x for x in items if (x["n"], x["coherent"], x["neon"]) == (n, coherent, neon)]
                    assert sorted(x["step"] for x in group) == [1, 2, 3, 4, 5]
                    medians.append(statistics.median(x[op] for x in group))
                a, b = medians
                writer.writerow([n, coherent, group[0]["rays"], op, round(a, 4), round(b, 4), round(a / b, 4)])
