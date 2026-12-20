"""Render both frames in one process. The second frame rotates corners, not winding.

The first pair alone suffices. A perfectly absorbing quad covers a white
world. The second pair changes the number of triangles to force a fresh
build, then repeats the transition with the original rough glass.
"""
import argparse
import json
from pathlib import Path

from paired import HERE, SEEDS, accept, collect, np, prepare, render_batch, run
from repeat import read

FIXTURE = HERE/"r3/regressions/diagonal.json"


def schedule(dest, before, after, jobs):
    cases = read(FIXTURE)
    for device, probes in [("metal",[before, after]),("cpu",[before])]:
        target = dest/device
        prepare(target, cases)
        run(target, probes, device=device, batch=jobs)


def check(dest, before, after, replay=False, fixture=FIXTURE):
    cases = read(fixture)
    rows = []
    for device, probe in [("cpu",before), ("metal",before), ("metal",after)]:
        target = dest/device
        out = target/probe
        if read(target/"recipes.json") != cases or read(out/"source.json")["device"] != device:
            raise ValueError("device or case changed")
        order = [json.loads(r)["name"] for r in (out/"data.jsonl").read_text().splitlines()]
        if order != sorted(read(target/"plan.json")["cases"]):
            raise ValueError("invalid order")
        collect(target, cases, probe, save=not replay, relocated=replay)
        for k,v in cases.items():
            pair = [accept.rgb(out, f"{k}_0_{s}", v) for s in SEEDS]
            x = np.mean(pair, axis=0)
            white = int(np.count_nonzero((x == 1.).all(axis=-1)))
            row = dict(device=device, probe=probe, case=k, mean=float(x.mean()), white=white,
                       min=float(x.min()), max=float(x.max()))
            print(row)
            rows.append(row)
            if device == "metal" and probe == before:
                continue  # Keep evidence, but allow unaffected GPU/driver combinations.
            if k.startswith("a"):
                # Relative metrics cannot score two all-black images.
                if any(np.any(a != 0.) for a in pair):
                    raise ValueError("primary ray escaped a full-frame black plane")
            elif white or not 0.40 < x.mean() < 0.55:
                raise ValueError("discontinuous glass in reference mode")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        with render_batch() as batch:
            schedule(a.out, a.before, a.after, batch)
    check(a.out, a.before, a.after, a.check)
