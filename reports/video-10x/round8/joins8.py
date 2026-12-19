"""Compare both deliveries directly. A codec GOP boundary also affects the stock comparison."""

import json
import sys
import numpy as np
from gate8 import p, assess6
from film8 import store
from ship import decode, roi


def test(tag, verify=False):
    suffix = tag + "_retry"
    ordinary, retry = [json.loads((p / (stem + "-video.json")).read_text()) for stem in [tag, suffix]]
    assert ordinary["variant"] == retry["variant"] and ordinary["program"] == retry["program"]
    joins = {x["first"] for x in retry["attempts"][1:]}
    assert 120 in joins
    clips = [p / (stem + ".mp4") for stem in (tag, suffix)]
    last = None
    rows = []
    for i, (a, b) in enumerate(zip(*(decode(m) for m in clips), strict=True)):
        diff = assess6.luma(b.astype("f")) - assess6.luma(a.astype("f"))
        d = None if i == 0 else np.abs(diff - last)
        rows.append(
            dict(
                frame=i,
                resume=i in joins,
                group_start=i % 20 == 0,
                same_segment=ordinary["parts"][i // 20]["sha"] == retry["parts"][i // 20]["sha"],
                mae=np.abs(diff).mean(dtype="f8"),
                metal=np.abs(diff[roi]).mean(dtype="f8"),
                delta="" if d is None else d.mean(dtype="f8"),
                metal_delta="" if d is None else d[roi].mean(dtype="f8"),
            )
        )
        last = diff
    store(verify, tag + "-repeat", rows)
    print(tag, "whole", np.mean([v["mae"] for v in rows]), "metal", np.mean([v["metal"] for v in rows]))
    print("joins", [(v["frame"], round(float(v["metal_delta"]), 5)) for v in rows if v["resume"]])
    print("GOP", np.median([v["metal_delta"] for v in rows[1:] if v["group_start"]]))


if __name__ == "__main__":
    test(sys.argv[1], "--verify" in sys.argv)
