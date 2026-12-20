"""Screen fixed presets. A single failure rejects that preset for the entire shot.
Always keep all rows and mark incomplete contenders; no interpolation."""

from pathlib import Path
from ladder import data, run
from measure import measured
from references import names, frames, root, key
from slot import base
from evidence import table, load
import json, sys

fields = ("psnr", "ssim", "detail")


def cost(n, i, tag):
    d = base.parent / "vol6/final" if tag == "r6" else base / tag / "take"
    return next(r for r in load(d / n / "cost.jsonl") if int(r["name"]) == i - 1)


def ours(n, i, tag):
    d = base.parent / "vol6/final" if tag == "r6" else base / tag / "take"
    return d / n / f"{i-1:03d}.png"


def deltas(r, tag):
    n, i = r["scene"], r["frame"]
    cm = measured(n, i, r["path"])
    nm = measured(n, i, ours(n, i, tag))
    assert cm["target_sha"] == nm["target_sha"]
    return [round(cm[k] - nm[k], 6) for k in fields]


def available(n, cap, q):
    return {
        r["frame"]: r
        for r in data()
        if r["scene"] == n and r["max_spp"] == cap and int(round(r["threshold"] * 10000)) == q
    }


def screen(n, tag, choices):
    # Hard frames first. Every contender which hasn't failed needs the other ten.
    order = (31, 36, 6, 60, 16, 26, 21, 51, 1, 56, 46, 41, 11)
    assert sorted(order) == list(frames)
    for cap, q in choices:
        while True:
            tested = available(n, cap, q)
            complete = [
                i
                for i in order
                if i in tested
                and (root / "hero" / key(n, i) / "reference-2048.png").is_file()
                and ours(n, i, tag).is_file()
            ]
            failures = [i for i in complete if min(deltas(tested[i], tag)) < 0]
            print(
                n,
                cap,
                q,
                "tested",
                len(tested),
                "scored",
                len(complete),
                "rejected by",
                failures,
                flush=True,
            )
            if failures:
                break
            if len(tested) == 13:
                if len(complete) == 13:
                    print("matched", n, tag, cap, q)
                else:
                    print("pending full comparison", n, tag, cap, q)
                return
            todo = [i for i in order if i not in tested]
            # A near-midpoint failure can reject a candidate in one short lease.
            limit = (
                1
                if not complete
                else max(1, int(32 / (0.014 * cap + 1 if n == "phone" else 0.079 * cap + 1)))
            )
            run([(n, i, cap, q) for i in todo[:limit]])


if __name__ == "__main__":
    screen(sys.argv[1], sys.argv[2], [list(map(int, z.split(","))) for z in sys.argv[3:]])
