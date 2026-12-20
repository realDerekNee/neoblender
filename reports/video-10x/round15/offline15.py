"""Use exactly the existing R14 reader, movie decoder, and R9 gate, in an isolated output tree."""

from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import sys
import shutil
import json
import numpy as np
from PIL import Image

docs = Path(__file__).resolve().parent
prior = docs.parent / "round14"
work = docs.parents[2] / ".experiment/r15"
sys.path.insert(0, str(prior))
import score14 as score  # noqa: E402

score.p = score.g.p = docs
score.r = score.g.r = work
score.g.references = score.references
score.g.audit = score.audit
from score14 import q, g, references, delivery, read, keys  # noqa: E402
import observed14  # noqa: E402
from compare_dev import unpack  # noqa: E402

boxes = {
    ("attic", 201): {"metal": (767, 184, 1071, 361), "eye": (605, 293, 909, 470)},
    ("cloister", 60): {"plinth": (1144, 767, 1448, 944)},
}


def pull_control(verify):
    # Reuse the exact previously measured 64 + truth controls for this one
    # camera. The renderer cannot read this directory. Assert file identity.
    old = prior / "r8"
    for pattern in (
        "base-build.json", "attic-64.*", "attic-64-logs.zip", "attic-64-observed.csv",
        "attic-ref256.json", "attic-truth-*.zip", "attic-references.csv",
    ):
        items = list(old.glob(pattern))
        assert items
        for f in items:
            new = docs / f.name
            if not verify and not new.exists():
                shutil.copyfile(f, new)
            assert q.sha(f) == q.sha(new)
    if not verify and not (docs / "attic-inputs.zip").exists():
        with ZipFile(old / "attic-inputs.zip") as blob:
            for n in (16, 60, 103, 201, 229):
                name = f"attic-64/{n:03}.png"
                (work / name).parent.mkdir(parents=True, exist_ok=True)
                src = blob.read(name)
                if not (work / name).exists():
                    (work / name).write_bytes(src)
                assert src == (work / name).read_bytes()


def detail(key, i, ref, im):
    y = g.assess6.luma(ref.astype("f"))
    err = g.assess6.luma(im.astype("f")) - y
    samples = []
    edges = np.hypot(*np.gradient(y)) > 12
    slope = np.hypot(*np.gradient(err))
    for region, (x0, y0, x1, y1) in boxes.get((key, i), {}).items():
        box = np.s_[y0:y1, x0:x1]
        mask = edges[box]
        samples.append(dict(
            region=region,
            edges=int(mask.sum()),
            mae=g.avg(abs(err[box])),
            edge_mae=g.avg(abs(err[box][mask])),
            gradient=g.avg(slope[box][mask]),
        ))
    return samples


def check_sealed(key, verify):
    if key == "attic":
        pull_control(verify)
    assert read("base-build")["head"].startswith("038fd21a")
    truth = references(key, verify)
    assert len(truth) == 20
    if (docs / (key+"-64.json")).exists():
        observed14.measure(key+"-64", verify or key == "attic")
    print("R8", key, len(truth), "references checked")


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    for name in [k for k in sys.argv if k in keys] or keys:
        check_sealed(name, verify)
