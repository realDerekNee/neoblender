"""Prepare the held-out OpenUniverse asset and run the unchanged stock controls."""

import json
from pathlib import Path
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "production"))
import prepare
import series
import segments
import time_run

out = Path(__file__).resolve().parent
tmp = time_run.root / ".experiment/r4"
time_run.tmp = segments.tmp = series.tmp = tmp

if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare.prepare(Path(sys.argv[2]) / "race-spaceship3/web", tmp / "blind")
    elif sys.argv[1] == "run":
        start = time.perf_counter()
        segments.export("blind", "fine64", 64, 20, "fine")
        (tmp / "stock-wall.json").write_text(json.dumps({"wall": time.perf_counter() - start}))
        series.reference("blind", series.pairs + series.holdout)
    else:
        raise ValueError(sys.argv[1])
