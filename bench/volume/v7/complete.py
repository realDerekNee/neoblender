"""Advance only the seeds missing at R6, retaining the original renderer, ledger and watchdog."""

from pathlib import Path
import csv, json, sys
from references import short_batches, root, key, base, split, lease
from slot import dispatch


def run():
    lease.examples = base
    with Path("reports/renderer-volume/round6/proof/all-batches.csv").open() as f:
        old = list(csv.DictReader(f))
    assert len(old) == 292

    def runner(args, log):
        return dispatch(args, log, min_disk=8.25, NB_VOLUME_RESERVE_GIB="8")[0]

    for n, i in [("phone", 11), ("stage", 51), ("perfume", 51), ("stage", 11), ("perfume", 11)]:
        k = key(n, i)
        d = root / "hero" / k
        a = [json.loads(x) for x in (d / "timings.jsonl").read_text().splitlines()]
        assert 4 <= len(a) <= 8
        for j, r in enumerate(a[:4]):
            (q,) = [v for v in old if v["scene"] == n and v["frame"] == str(i) and v["i"] == str(j)]
            assert float(q["net"]) == r["net"] and r["seed"] == int(q["seed"])
        short_batches(k, 8, runner)
        if not (d / "holdout.png").is_file():
            split(k)
        print(k, "complete", flush=True)


if __name__ == "__main__":
    run()
