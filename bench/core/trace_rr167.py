"""Read only archived RR logs. Distinguish program changes from opposite ordering."""

import re
import sys
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_review165 import archived_rr
from trace_score161 import dump, load, pm, save


def contrast(root):
    dest = root / "round162"
    archived_rr(root)
    old = read(dest / "rr-archive.csv")
    surface = load(root / "round153/surface.json")
    assert surface == load(root / "round158/main/surface.json")
    assert surface["scene"] == load(dest / "rr-summary.json")["surface"]
    timings = []
    all_diffs = []
    for n in (153, 158, 159, 160):
        d = root / f"round{n}"
        p = load(d / "batch.json")
        plan = [
            r
            for r in p["cross" if n == 159 else "jobs"]
            if r["scene"] == "spring" and r["variant"] in ("base", "early", "end")
        ]
        records = [r for r in old if int(r["round"]) == n]
        assert len(records) == len(plan) * 3
        assert {r["input"] for r in plan} == {surface["source"]}
        assert len({r["hash"] for r in records}) == 1
        for rec in plan:
            mode = rec["variant"]
            job = rec["job"]
            assert job["spp"] == 8 and rec["flags"]["CORE_COMPARE_RR"] == (
                "early" if mode == "early" else "late"
            )
            path = d / "spring" / ("surface_" + job["tag"]) / "gpu.log"
            data = path.read_text()
            groups = re.findall(
                r"nb: commands n=(\d+) p50=([\d.]+) p99=([\d.]+) max=([\d.]+)", data
            )
            assert len(groups) == 5 and all(j[0] == "24" for j in groups)
            for r in records:
                if r["mode"] != mode:
                    continue
                _, a, b, c = groups[int(r["frame"])]
                timings.append(
                    r
                    | {
                        "adapter": p["adapter"],
                        "log": pm.digest(path),
                        "cmd_p50": a,
                        "cmd_p99": b,
                        "cmd_max": c,
                    }
                )
        for mode in ("early", "end"):
            if not any(r["mode"] == mode for r in records):
                continue

            def m(key, k, n=n):
                return median(
                    float(t[key])
                    for t in timings
                    if int(t["round"]) == n and t["mode"] == k
                )

            change = {
                "round": n,
                "seed": job["seed"],
                "variant": mode,
                "adapter": p["adapter"],
                "order": "/".join(v["variant"] for v in plan),
            }
            for field in (
                "ms",
                "trace",
                "gpu",
                "cmd_p50",
                "cmd_p99",
                "cmd_max",
                "denoise",
            ):
                change[field] = m(field, mode) - m(field, "base")
            change["percent"] = 100 * change["ms"] / m("ms", "base")
            all_diffs.append(change)
    save(dest / "rr-commands.csv", timings)
    save(dest / "rr-control.csv", all_diffs)
    native = root / "round163"
    ctl = load(native / "ticket3/capture.json")
    assert ctl["camera"][6][0] == 3 and ctl["camera"][8][1] == 10
    assert all(
        v["deferred"] == "True" and v["wave"] == "False"
        for v in read(native / "native.csv")
    )
    p = pm.work / "bounded-v2/crates/neoblender-render/src/huge/instanced.metal"
    s = p.read_text()
    assert "if(!layered && info.depth.x>=3u && info.depth.x<=4u && cam[6].x<=3.f)" in s
    assert "if(info.depth.x>3u && info.depth.x<=uint(cam[6].x)" in s
    assert "NB_LATE_SURFACE_RR" not in s
    dump(
        dest / "rr-scope.json",
        {
            "archive": surface,
            "full_project_source_sha": pm.digest(p),
            "full_camera": ctl["camera"][6:9],
            "full_deferred": True,
            "original_switch_present_on_full_project": False,
            "independent_repetitions_of_158": 0,
        },
    )


if __name__ == "__main__":
    contrast(Path(sys.argv[1]).resolve())
