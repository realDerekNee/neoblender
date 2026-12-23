"""Compare fixed-count fused and wavefront paths on the same opaque films."""

import re
import sys
from statistics import median

import numpy as np
from product_score import dest
from products import render
from score import csvout, pixels, records

scenes = ("phone_dark", "speaker_light")


def run():
    for s in scenes:
        for wf in (1, 0):
            key = f"route{wf}"
            render(
                "round13",
                "v16",
                s,
                key,
                64,
                3,
                raw=True,
                NB_DEBUG=1,
                NB_WAVEFRONT=wf,
                NB_DUMP_AOV="@/" + s + "_" + key,
            )


def score():
    rows = []
    for s in scenes:
        for wf in (0, 1):
            p = dest / f"{s}_route{wf}"
            r = records(p.with_suffix(".jsonl"))[0]
            log = p.with_suffix(".log").read_text().split("clear / flock")[-1]
            assert "DISCARD" not in log and "Metal retry" not in log
            t = re.findall(r"commands n=(\d+).*?max=([.0-9]+)", log)
            kernel = list(map(float, re.findall(r"gpu kernel +([.0-9]+)", log)))
            assert len(t) == len(kernel) == 3
            a = np.fromfile(p.with_suffix(".aov"), "<f4", offset=8)
            assert np.isfinite(a).all() and a.size == 1280 * 720 * 9
            x = pixels(r["png"])
            if wf == 0:
                ref = a
                base = x
            d = np.abs(x - base) * 255
            delta = (ref - a).reshape(3, -1)
            rms = np.sqrt(np.mean(delta**2, axis=1))
            rows.append(
                {
                    "scene": s,
                    "mode": ("fused", "wavefront")[wf],
                    "spp": 64,
                    "commands": t[-1][0],
                    "max_ms": max(float(i[1]) for i in t[1:]),
                    "kernel_ms": median(kernel[1:]),
                    "max_code": round(float(d.max())),
                    "changed_pixels": int(np.any(d > 0, -1).sum()),
                    "different_floats": int(np.count_nonzero(ref != a)),
                    "rgb_rms": float(rms[0]),
                    "albedo_rms": float(rms[1]),
                    "normal_rms": float(rms[2]),
                    "max_abs": float(np.max(np.abs(ref - a))),
                }
            )
    csvout(dest / "routes.csv", rows)


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[2]]()
