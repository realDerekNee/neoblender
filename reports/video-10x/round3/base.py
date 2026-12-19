"""Use the original film driver from the sampling fix for the new shot."""

import sys
import time
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
import segments
import series
import time_run

out = Path(__file__).resolve().parent
tmp = time_run.root / ".experiment/r3"
old = time_run.root / ".experiment/r2"
tmp.mkdir(exist_ok=True)
segments.tmp = series.tmp = time_run.tmp = tmp

if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "ref":
            series.reference("duo")
            series.reference("duo", series.holdout)
        elif job == "fine64":
            start = time.perf_counter()
            segments.export("duo", "fine64", 64, 20, "fine")
            end = time.perf_counter() - start
            with (tmp / "original-wall.jsonl").open("a") as f:
                print(json.dumps(dict(seconds=end)), file=f)
        else:
            raise ValueError(job)
