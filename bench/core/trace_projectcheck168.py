"""Verify each arm's command, native scene and reference before accepting a crossover."""

import json
from pathlib import Path

from trace_projects163 import load, pm, validate_cycles


def check_control(d, p):
    a = validate_cycles(p, d / "cycles")
    b = validate_cycles(p, d / "ref", True)
    assert a["transport"] == b["transport"]
    hashes = {f"{r['spp']}-{r['seed']}.rgb": r["rgb_sha256"] for r in b["rows"]}
    assert len(set(hashes.values())) == 2
    assert load(d / "common.json") == {
        "inputs": hashes,
        "sha": pm.digest(d / "common.npy"),
    }
    return a


def check_launch(p, t, f, done, lease, i, s, arm):
    assert (i, s, arm, p["scene"]) == (
        done["index"],
        done["seed"],
        done["arm"],
        done["scene"],
    )
    build = load(t / "build.json")
    assert all(build[k] == v for k, v in p["bounded"].items())
    cmd = load(f / "trace/cmd.json")
    post = load(f / "post/cmd.json")
    assert cmd["flags"] == p["env"] | {p["sampler"]: str(int(arm == "B"))}
    assert cmd["argv"][2:] == [str(p["spp"]), str(s), str(p["runs"]), arm]
    assert post["flags"] == p["env"]
    request = json.loads(post["argv"][-1])
    assert (
        request["spp"],
        request["count"],
        request["blend"],
        request["compositor"],
    ) == (p["spp"], p["runs"], p["source"], "project")
    assert 0 < lease["seconds"] < 600
    end = lease["end_ns"]
    start = end - round(lease["seconds"] * 1e9)
    # Last film bytes can be hard links to a previous launch. Check the newly
    # written receipts, not the inode age of a duplicate.
    for fn in ("trace", "post"):
        assert load(f / fn / "stats.json")["exit"] == 0
        assert (
            start
            <= (f / fn / "cmd.json").stat().st_mtime_ns
            <= (f / fn / "result.json").stat().st_mtime_ns
            <= (f / "done.json").stat().st_mtime_ns
            <= end
        )
    return (build["exe"], str(Path(cmd["argv"][0])), Path(post["argv"][-3]).name)
