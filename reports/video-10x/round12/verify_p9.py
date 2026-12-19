"""Recompute P9 from the committed unencoded archives, including the primary-site history counters."""

from common12 import p, b
from p9 import assess
from zipfile import ZipFile
import numpy as np


def check():
    root = p / "p9"
    for f in sorted(root.glob("*.json")):
        record = b.read(f)
        version = f.stem
        for tag, row in record["cases"].items():
            z = root / (tag + ".zip")
            assert row["sha"] == b.digest(z)
            stats = assess(z)
            for kind, measurements in stats.items():
                for m, x in measurements.items():
                    assert np.isclose(x, row["metrics"][kind][m], rtol=1e-10, atol=1e-10)
            with ZipFile(z) as data:
                assert data.testzip() is None
                for field in ["reference", "still", "candidate"]:
                    assert len(data.read(field + ".rgba")) == 17 * 128 * 192 * 4
            out = row["report"]["outputs"]
            assert [x["frame"] for x in out] == list(range(17))
            if tag.endswith("-16") and version != "before":
                n = np.array([x["rejected_borrowed_unused"] for x in out])
                assert n.shape == (17, 3) and np.all(n[:, :2] > 0)
                print(tag, "rejected and borrowed", n.sum(axis=0))
                zero = record["cases"][version + "-0"]["metrics"]["candidate"]
                trial = stats["candidate"]
                assert trial["psnr"] >= zero["psnr"] - 0.3 and trial["temporal"] <= zero["temporal"] * 1.1
                assert trial["moving"] <= zero["moving"] * 1.1


if __name__ == "__main__":
    check()
