from pathlib import Path
import sys

p = Path(__file__).resolve().parent
root = p.parents[2]
r = root / ".experiment/r11"
sys.path.insert(0, str(p.parent / "round10"))
import bench as b  # noqa: E402

b.r = r
b.stock = r / "select"


def old(k):
    folder = "round9" if k in b.prior else "round10"
    d = r.parent / ("r9" if k in b.prior else "r10") / k
    inp = b.read(p.parent / folder / "inputs.json")[k]["inputs"]
    assert all(b.digest(d / f) == h for f, h in inp.items())
    return d
