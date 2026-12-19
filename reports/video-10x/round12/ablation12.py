"""Hold spp, sample order, materials and scheduling fixed; vary shader implementation only."""

from common12 import p, r, b, master
from packet_probe import compare
import run12 as app
import sys

versions = sys.argv[1:]
root = r / ("ablation-" + "-".join(versions))
root.mkdir()
stats = {}
with master("ablation-" + root.name) as (fd, meter):
    for k in ["pendant", "tea", "quay"]:
        d = r.parent / "r11" / k
        n = 2 if k == "quay" else 3
        logs = stats[k] = []
        for ix, exe in enumerate(versions):
            out = root / f"{k}-{ix}"
            out.mkdir()
            b.stock = r / exe
            batch, jobs = app.raw(fd, d, out, "film", 1920, 1080, 105, n, 4)
            ref = root / f"{k}-0" / "film-105-0.rgba"
            row = dict(exe=exe, jobs=jobs, digest=b.digest(batch[0][0]))
            if ref.exists():
                row["delta"] = compare(batch[0][0], ref, n)
            logs.append(row)
            print(k, exe, round(jobs[-1]["result"]["trace_ms"]), row.get("delta"), flush=True)
            b.save(root / "progress.json", stats)
b.save(
    p / (root.name + ".json"),
    dict(meter=meter, programs={name: b.digest(r / name) for name in versions}, stats=stats),
)
