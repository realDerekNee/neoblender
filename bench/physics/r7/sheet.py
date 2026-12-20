"""CPU-only strict transport. A ray exits a mirror corridor exactly at the R6 cutoff."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixtures import mat, plane, scene

root = Path(sys.argv[1])
root.mkdir(exist_ok=True, parents=True)
if len(sys.argv) == 2:
    sheet = mat(thickness=0., transmission=1., roughness=0., ior=10000.)
    cases = {}
    for n in (11, 12, 13):
        quads = {str(z): plane(z, sheet, x1=n*.5) for z in (0, 2)}
        cases[str(n)] = dict(scene(quads, env=1, lens=4000, eye=(0, 0, 1), aim=(.25, 0, 0)),
                             cycles=dict(transparent_max_bounces=0, glossy_bounces=0))
    (root / "plan.json").write_text(json.dumps(dict(cases=cases, reciprocity={})))
else:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sheet_hits", *sys.argv[2:]])
    for n in (11, 12, 13):
        images = [np.fromfile(root / label / f"{n}.f32", "<f4") for label in sys.argv[2:]]
        assert all(im.size == 24*24*3 and np.isfinite(im).all() for im in images)
        writer.writerow([n, *[float(im.mean()) for im in images]])
        assert np.array_equal(images[0], images[-1])
        if n == 12:
            assert not np.array_equal(images[0], images[1])
