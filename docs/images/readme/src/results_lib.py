"""Load results.json and keep only numbers measured on the final build.

Every number entry carries `build`. With "status": "final", entries whose build is not
final_build.commit are dropped, so a number the final integrated build did not re-measure cannot reach
the page. With "status": "draft" everything is kept and the would-be drops are listed.
"""
import json
import math
import sys


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def load(path, quiet=False):
    res = json.load(open(path))
    final = res.get("status") == "final"
    want = (res.get("final_build") or {}).get("commit")
    if final and not want:
        sys.exit("results.json: status is final but final_build.commit is empty")
    dropped = []

    def keep(entry, where):
        ok = entry.get("build") == want
        if not ok:
            dropped.append(f"{where}: {entry.get('id', '?')} (build {entry.get('build')})")
        return ok or not final

    res["suite"]["scenes"] = [s for s in res["suite"]["scenes"] if keep(s, "suite")]
    res["highlights"]["items"] = [h for h in res["highlights"]["items"] if keep(h, "records")]
    res["video"]["items"] = [v for v in res["video"]["items"] if keep(v, "video")]
    ff = res.get("first_frame")
    if ff:
        ff["scenes"] = [s for s in ff["scenes"] if keep(s, "first image")]
        if ff.get("edits") and not keep(ff["edits"] | {"id": "edits"}, "edits"):
            ff["edits"] = None
        if not ff["scenes"]:
            res["first_frame"] = None
    if res.get("compare") and not keep(res["compare"], "compare"):
        res["compare"] = None
    if res["suite"].get("show_failed") is False:
        res["suite"]["scenes"] = [s for s in res["suite"]["scenes"] if s["x"] is not None and s["x"] > 1.0]
    if not res["suite"]["scenes"]:
        sys.exit("results.json: no suite scene left on the final build")
    if dropped and not quiet:
        head = "dropped (not on the final build)" if final else "DRAFT: would be dropped at final"
        print(f"{head}: " + "; ".join(dropped), file=sys.stderr)
    return res
