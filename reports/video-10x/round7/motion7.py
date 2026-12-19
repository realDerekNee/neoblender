"""Summarize the measured films, without interpreting true specular motion as flicker."""

import json
import sys
from statistics import mean
import numpy as np
from ship import p, stock, table, save


def summarize(tag):
    log = json.loads((p / (tag + "-video.json")).read_text())
    attempts = log["attempts"]
    (event,) = attempts[-1]["stats"]
    rows = table(p / (tag + "-highlights.csv"))
    motion = table(p / (tag + "-movement.csv"))
    bright = table(p / (tag + "-bright-pairs.csv"))
    assert len(rows) == 238 and len(motion) == 239 and len(bright) == 20

    def array(field, data=rows):
        return np.array([float(r[field]) for r in data])

    old, new = ([r for r in bright if r["method"] == method] for method in ("base", "new"))
    assert [r["first"] for r in old] == [r["first"] for r in new]
    pulse = array("pulse")
    return dict(
        tag=tag,
        attempts=len(attempts),
        measured=log["wall"],
        speed=stock["success"] / log["wall"],
        both=stock["wall"] / log["wall"],
        ring=event["packet_bytes"],
        complete_paths=mean(row[3] for row in event["bins"]) / (1920 * 1080),
        prior=array("prior").mean(),
        same=array("same").mean(),
        following=array("next").mean(),
        same_wins=sum(int(v) for v in (array("same") < np.minimum(array("prior"), array("next")))),
        approx_lag=array("cross").sum() / array("power").sum(),
        old_pulse=array("old_pulse").mean(),
        new_pulse=array("new_pulse").mean(),
        pulse_pct=100 * (array("new_pulse").sum() / array("old_pulse").sum() - 1),
        residual=pulse.mean(),
        p95=np.percentile(pulse, 95),
        max_residual=pulse.max(),
        peak=rows[pulse.argmax()]["frame"],
        delta=array("delta", motion).mean(),
        metal_delta=array("metal_delta", motion).mean(),
        old_bright=array("mae", old).mean(),
        new_bright=array("mae", new).mean(),
        old_bright_t=array("tmae", old).mean(),
        new_bright_t=array("tmae", new).mean(),
        improved_pairs=sum(int(v) for v in (array("tmae", new) < array("tmae", old))),
    )


if __name__ == "__main__":
    results = [summarize(tag) for tag in ("offset21", "fast21", "budget21", "budget21_b", "budget21_c")]
    file = p / "motion.csv"
    if "--verify" in sys.argv:
        for out, src in zip(results, table(file), strict=True):
            for k, v in out.items():
                assert abs(float(v) - float(src[k])) < 1e-6 if k != "tag" else src[k] == v
    else:
        save(file, results)
