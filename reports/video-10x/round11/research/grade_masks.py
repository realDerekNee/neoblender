"""Apply already committed masks; the selector does not run in this process."""

from paired import run, here, keys, g
import csv
import numpy as np

results = []
for k in keys:
    with np.load(here / (k + "-masks.npz")) as archive:
        masks = {
            int(z): np.unpackbits(archive[z]).reshape(270, 480).astype(bool).repeat(4, 0).repeat(4, 1)
            for z in archive
        }
    assert set(masks) == {i + 1 for seq in g.pairs.values() for i in seq}
    assert all(np.mean(m) <= 0.05 for m in masks.values())
    (row,) = run(k, masks)
    results.append(row)
    print(k, row["passes_numbers"], flush=True)
with (here / "predicted.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
