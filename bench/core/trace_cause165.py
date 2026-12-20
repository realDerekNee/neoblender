"""One-variable diagnostic to distinguish an actual integration regression from SPP."""

import sys
import time
from pathlib import Path

import trace_layer165 as layer
from trace_port161 import SEEDS, dump, load, mb, pm, run_one


def batch(root):
    p = load(root / "round161/batch.json")
    jobs = []
    for i, s in enumerate(SEEDS):
        j = next(a for a in p["specs"] if a["label"] == f"int-fast-{s}")
        for mode in ((0, 1, 2), (1, 2, 0), (2, 0, 1))[i]:
            flags = j["flags"] | {"NB_TRIAL_LAYERS": str(mode)}
            jobs.append(
                j
                | {
                    "program": str(layer.EXE),
                    "flags": flags,
                    "label": f"int-{'ABC'[mode]}-{s}",
                }
            )
    return {"build": layer.prepare(root), "jobs": jobs}


def compute(root, ticket, until):
    mb.locked()
    d = root / "round165"
    p = batch(root)
    assert load(d / "batch.json") == p
    if not (d / "build.json").is_file():
        layer.build(root)
    assert pm.digest(layer.EXE) == load(d / "build.json")["exe"]
    for j in p["jobs"]:
        f = d / j["label"]
        if (f / "checked.json").exists():
            continue
        if time.monotonic() + 18 >= until:
            return
        data = run_one(d, j)
        log = (f / "gpu.log").read_text()
        mode = int(j["flags"]["NB_TRIAL_LAYERS"])
        assert len(data["limits"]) == 4 and log.count("materials=true") == 4
        assert ("nb: reciprocal layer trial" in log) == bool(mode)
        if mode:
            assert f"nb: reciprocal layer trial {mode}" in log
        dump(f / "checked.json", {"ticket": str(ticket)})
    dump(d / "done.json", {"ticket": str(ticket)})
    mb.locked()


def main(root, action):
    d = root / "round165"
    if action == "prepare":
        p = batch(root)
        if (d / "batch.json").exists():
            assert load(d / "batch.json") == p
        else:
            dump(d / "batch.json", p)
    elif action == "run":
        assert not (d / "done.json").exists() and (d / "PLAN.md").exists()
        mb.quiet.MAX_JOB_SECONDS = 210
        mb.batch(d / "trial", str(root), "worker")
    else:
        assert action == "worker"
        compute(root, d / "trial", time.monotonic() + 196)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
