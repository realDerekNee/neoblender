"""Localize reflection error on the timed films. No training or rendering."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

data = Path(os.environ["R3_DATA"])
out = Path(os.environ["R3_OUT"])
ref = np.load(data / "perfume_glass-small.npy", allow_pickle=False).astype(float)
assert ref.shape == (360, 640, 3)
rows = []
for test in ("gate", "matched", "ring", "color"):
    if not (data / test / "p").is_dir():
        continue
    for record in sorted((data / test / "p").glob("*/stats.json")):
        folder = record.parent
        row = json.loads(record.read_text())
        film, = folder.glob("*.f32")
        assert hashlib.sha256(film.read_bytes()).hexdigest() == row["output"]
        rgb = np.fromfile(film,dtype="<f4").reshape(ref.shape).astype(float)
        arm = folder.name[0] if folder.name[0].isupper() else "Cycles"
        squared = ((rgb - ref) ** 2).mean(-1)
        center = squared[285:, 275:355]
        band = squared[285:, 355:372]
        bottom = squared[358:, 275:355].sum()
        rows.append(dict(test=test, arm=arm, name=folder.name, seed=row["seed"], linear=row["output"],
                         center_mse=center.mean(), last_two_mass=bottom/center.sum(),
                         last_two_reflection_mass=bottom/squared[262:,247:392].sum(),
                         band_first_mass=band[:,0].sum()/band.sum(),
                         ref_penultimate=ref[-2,280:350].mean(), ref_final=ref[-1,280:350].mean(),
                         penultimate=rgb[-2,280:350].mean(), final=rgb[-1,280:350].mean()))
with (out / "ridges.csv").open("w") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for test,arm in sorted({(r["test"],r["arm"]) for r in rows}):
    group=[r for r in rows if r["test"]==test and r["arm"]==arm]
    assert len(group)==(1 if arm=="Cycles" else 6)
    print(test,arm,"rows",len(group),
          *(round(np.mean([x[k] for x in group]),5)
            for k in ("last_two_mass","last_two_reflection_mass","band_first_mass",
                      "ref_penultimate", "ref_final", "penultimate", "final")))
