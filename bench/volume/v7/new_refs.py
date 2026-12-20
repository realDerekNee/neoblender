"""Continuous, non-integer frame positions. Never feed these pixels to a tuning run."""

from slot import base, dispatch
from references import root, lease, short_batches, split, names
from products import shot
import sys, hashlib, json

times = [dict(phone=0.489, stage=0.387, perfume=0.526), dict(phone=0.723, stage=0.647, perfume=0.173)]
crops = dict(
    phone=[(814, 145), (1044, 516)], stage=[(101, 46), (300, 844)], perfume=[(819, 374), (556, 283)]
)


def k(n, j):
    return f"v7-test-{j}-{n}"


def run(j):
    lease.examples = base.parent / "vol6/final"

    def runner(args, log):
        return dispatch(args, log, min_disk=8.25, NB_VOLUME_RESERVE_GIB="8")[0]

    for n in names:
        phase = times[j][n]
        assert phase * 59 % 1 > 0.001
        src = shot(n, phase)
        assert all(shot(n, i / 59) != src for i in range(60))
        label = k(n, j)
        f = root / (label + ".nb")
        if f.exists():
            assert f.read_text() == src
        else:
            f.write_text(src)
        d = root / "hero" / label
        short_batches(label, 8, runner)
        if not (d / "holdout.png").exists():
            split(label)
        print(label, "held for review", hashlib.sha256(f.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        run(int(item))
