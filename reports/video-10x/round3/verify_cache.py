"""Replay a recorded faulty plate in an isolated diagnostic run, outside delivery timing."""

import json
import shutil

import numpy as np
from deliver import part, sha, out, tmp
from measure import csvout


def run():
    original = tmp / "duo-window"
    comparison = tmp / "duo-final"
    trial = tmp / "check-damaged"
    plan = json.loads((original / "settings.json").read_text())
    root = trial / "views-000"
    shutil.copytree(original / "views-000", root)
    plans = sorted(root.glob("*.hdr32"))
    assert len(plans) == 16
    data = []
    for i, p in enumerate(plans):
        other = next((comparison / "views-000").glob(f"*-{i:02}.hdr32"))
        x, y = [np.fromfile(f, "f", offset=4).reshape(-1, 3) for f in [p, other]]
        data.append(
            dict(
                view=i,
                before=sha(p),
                other_run=sha(other),
                mean=float(x.mean(dtype="d")),
                mean_other=float(y.mean(dtype="d")),
                fraction_above_001=float(np.mean(abs(x - y) > 0.001)),
            )
        )
    # Preserve the original cache ID only in this fault replay. Production
    # delivery always derives a new ID covering the actual executable.
    params = dict(plan["params"], VERIFY=1)
    result = part(trial, "duo", 0, 240, 201, 2, plan["spp"], params, plans[0].name.split("-")[0], 0)
    for info, p in zip(data, plans, strict=True):
        info["after"] = sha(p)
    print(result)
    assert result["valid"] and result["reused"] == 16
    assert all(v["after"] == v["other_run"] for v in data)
    csvout(out / "damaged-view.csv", data)
    (out / "damaged-recheck.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    run()
