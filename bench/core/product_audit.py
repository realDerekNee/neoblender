"""Numerical controls. No outside result enters rendering or adaptive decisions."""

import json
import re
from statistics import median

import numpy as np
from product_score import Ref, dest, root, studio, subjects
from score import csvout, pixels


def raw(name):
    return np.fromfile(dest / (name + ".aov"), dtype="<f4", offset=8).reshape(3, 720, 1280, 3)


def audit():
    cases = []
    for start in (2942, 7532, 5246, 428, 5810, 2168):
        key = f"phone_dark_w{start}"
        a = raw(key + "_0")
        for band in ("0", "auto"):
            tag = key + "_" + band
            b = raw(tag)
            log = (dest / (tag + ".log")).read_text().split("clear / flock")[-1]
            commands = re.findall(r"commands n=(\d+) p50=([.0-9]+) p99=([.0-9]+) max=([.0-9]+)", log)
            assert len(commands) == 6 and np.isfinite(b).all()
            assert all(int(c[0]) == (1 if band == "0" else 5) for c in commands)
            diff = (a != b).any(-1).sum((1, 2))
            cases.append(
                {
                    "sample_first": start,
                    "sample_last": start + 1,
                    "bands": band,
                    "repeats": len(commands),
                    "buffers": int(commands[0][0]),
                    "p50_ms": median(float(c[1]) for c in commands[1:]),
                    "max_ms": max(float(c[3]) for c in commands[1:]),
                    "color_pixels": diff[0],
                    "albedo_pixels": diff[1],
                    "normal_pixels": diff[2],
                    "peak_linear": float(np.abs(a - b).max()),
                }
            )
    csvout(dest / "replay.csv", cases)
    # A recovered reference is useful for accuracy only. Never backfill
    # a time from the logs after quiet.py discarded a failed measurement.
    trace = (dest / "phone_dark_full.log").read_text()
    assert "recovery completed metal 8192" in trace and "DISCARD Metal retry" in trace
    png = dest / "phone_dark_full" / "phone_dark_8192spp.png"
    d = json.loads((studio / "eq5" / "results.json").read_text())
    controls = [
        ("round10", root / "round10" / "reference" / "phone_dark_8192spp.png"),
        ("eq5", d["phone_dark"]["nbref"]["png"]),
    ]
    stats = []
    for key, other in controls:
        v = np.abs(pixels(other) - pixels(png)) * 255
        stats.append(
            dict(
                baseline=key,
                spp=8192,
                device="metal",
                seconds="",
                unequal_pixels=int(np.any(v > 0, axis=-1).sum()),
                max_code=round(v.max()),
                **Ref(other).measure(png),
            )
        )
    csvout(dest / "long.csv", stats)
    print(stats)


def concentration():
    # Retrospective ONLY. How much of the aggregate drop in squared
    # error from 8 to 128 spp is localized in the best 5% of tiles?
    data = json.loads((studio / "eq5" / "results.json").read_text())
    rows = []
    for scene in subjects:
        info = data[scene]
        ref = pixels(info["nbref"]["png"])
        for method in ("nb_auto", "nb_quality", "nb_metal-nn"):

            def mse(spp, method=method, info=info, ref=ref):
                y = pixels(next(q["png"] for q in info[method] if q["spp"] == spp))
                return np.square(y - ref).mean(-1).reshape(90, 8, 160, 8).mean((1, 3))

            lo, hi = mse(8), mse(128)
            gain = np.sort((lo - hi).ravel())[::-1]
            row = {"scene": scene, "setting": method, "mse_8": lo.mean(), "mse_128": hi.mean()}
            for pct in (1, 5, 10, 25):
                top = gain[: int(len(gain) * pct / 100)]
                row[f"top{pct}_net_reduction_pct"] = round(100 * float(top.sum() / gain.sum()), 2)
            rows.append(row)
    csvout(dest / "concentration.csv", rows)


if __name__ == "__main__":
    import sys

    {"audit": audit, "concentration": concentration}[sys.argv[2]]()
