"""Localize excess temporal error on the raw fixture without changing the R11 gate."""

import csv
import json
import sys
from zipfile import ZipFile

import numpy as np

from compare import channels, csv_output, docs


def split(row, archive):
    prefix = "radius" + row["radius"] + "/"
    ref, still, video = (
        np.frombuffer(archive.read(prefix + k + ".rgba"), "u1").reshape(17, 128, 192, 4)[..., :3].astype("f8")
        for k in channels
    )
    # Identical mask to the moving MAE diagnostic. No threshold from the candidate.
    changing = np.max(np.abs(np.diff(ref, axis=0)), axis=-1) > 16
    base = np.diff(still - ref, axis=0) ** 2
    trial = np.diff(video - ref, axis=0) ** 2
    assert np.isclose(np.sqrt(trial.sum() / base.sum()), float(row["ratio"]), rtol=1e-12, atol=0)
    count = changing.size
    excess = int(trial.sum() - base.sum())
    records = []
    for tag, mask in (("changing", changing), ("other", ~changing)):
        s, t = base[mask], trial[mask]
        records.append(
            dict(
                branch=row["branch"],
                radius=row["radius"],
                region=tag,
                sites=int(mask.sum()),
                share=float(mask.mean()),
                still_rms=float(np.sqrt(s.mean())),
                video_rms=float(np.sqrt(t.mean())),
                ratio=float(np.sqrt(t.sum() / s.sum())) if s.sum() else "",
                excess_sse=int(t.sum() - s.sum()),
                excess_share=float((t.sum() - s.sum()) / excess) if excess else "",
            )
        )
    assert sum(r["excess_sse"] for r in records) == excess
    assert sum(r["sites"] for r in records) == count == 16 * 192 * 128
    # Dispatch budget read from completed queue logs, not a post-fence path counter.
    raw = archive.read(prefix + "log.txt").splitlines()
    (trace,) = (json.loads(line[len("transport "):]) for line in raw if line.startswith(b"transport {"))
    assert trace["motion"] and trace["compensated"] and trace["radius"] == int(row["radius"])
    assert len(trace["bins"]) == len(trace["outputs"]) == 17
    assert [x["frame"] for x in trace["outputs"]] == list(range(17))
    slots = sum(x[3] for x in trace["bins"])
    flags = np.array([x["rejected_borrowed_unused"] for x in trace["outputs"]], dtype="i8").sum(axis=0)
    return records, dict(
        branch=row["branch"],
        radius=row["radius"],
        queued_paths=slots,
        queued_per_pixel=slots / (17 * 128 * 192),
        rejected=int(flags[0]),
        borrowed=int(flags[1]),
        unused=int(flags[2]),
    )


def main(verify):
    regions, queue = [], []
    with (docs / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            with ZipFile(docs / (row["branch"] + "-motion.zip")) as z:
                parts, counts = split(row, z)
                regions.extend(parts)
                queue.append(counts)
    csv_output("regions.csv", regions, verify)
    csv_output("history.csv", queue, verify)


if __name__ == "__main__":
    main("--verify" in sys.argv)
