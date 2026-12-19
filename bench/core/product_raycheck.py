"""Brief instrumented replays only. The albedo/normal buffers hold counts, not a usable image."""

import json
import re
import sys

import numpy as np
from product_score import dest
from products import render
from score import csvout, pixels

offsets = [1452, 2942, 7532, 5246, 428, 5810, 2168]


def replay():
    for k in offsets:
        render(
            "round13",
            "raycheck",
            "phone_dark",
            f"ray{k}",
            2,
            1,
            raw=True,
            NB_REPLAY_OFFSET=k,
            NB_CORE_BANDS="auto",
            NB_DEBUG=1,
            NB_WAVEFRONT=0,
            NB_CORE_DIAGNOSTICS=1,
        )


def score():
    table = []
    for k in offsets:
        key = dest / f"phone_dark_ray{k}"
        log = key.with_suffix(".log").read_text().split("clear / flock")[-1]
        assert "DISCARD" not in log and "Metal retry" not in log
        (counts,) = re.findall(r"rt-input-check (\[.+?\])", log)
        steps, shadows, maximum, rays, shadow, hits = json.loads(counts)
        change = ""
        if k != 1452:

            def image(f):
                return pixels(json.loads(f.read_text())["png"])

            a = image(key.with_suffix(".jsonl"))
            b = image(dest / f"phone_dark_w{k}_auto.jsonl")
            change = int(np.any(a != b, axis=-1).sum())
        table.append(
            {
                "first": k,
                "last": k + 1,
                "paths": 2 * 1280 * 720,
                "segments": steps,
                "shadows": shadows,
                "max_steps": maximum,
                "bad_segments": rays,
                "bad_shadows": shadow,
                "bad_hits": hits,
                "changed_pixels": change,
            }
        )
    csvout(dest / "rays.csv", table)


if __name__ == "__main__":
    {"replay": replay, "score": score}[sys.argv[2]]()
