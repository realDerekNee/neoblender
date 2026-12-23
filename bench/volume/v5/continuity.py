"""Use R4's unchanged common mask over every adjacent frame."""

from completion import verify, summary, motion, windows
from variants import film
from references import base, names
from formats import counts, glass
from edition import current as output_folder
from pathlib import Path
from evidence import table
import sys


def verify_all(out):
    rows = []
    costs = []
    hp = []
    for name in names:
        r = verify(name, film, base / output_folder, {**counts, "perfume": glass})
        costs.extend(summary(r))
        hp.append(motion(r))
        if name in windows:
            hp.append(motion(r, "region_"))
        print(
            name,
            costs[-2]["mean_change_pct"],
            costs[-1]["mean_change_pct"],
            hp[-1]["reduction_pct"],
            flush=True,
        )
        rows.extend(r)
    for key, group in [("sequence", rows), ("cost", costs), ("temporal", hp)]:
        table(out / (key + ".csv"), group)


if __name__ == "__main__":
    verify_all(Path(sys.argv[1]))
