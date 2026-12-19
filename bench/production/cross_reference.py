"""Diagnose legacy equal-sample films. Use certify.py for independent reference acceptance.

Pass the directories containing each renderer's *_512r.json and corresponding
film plus verify_display.py outputs. No image alignment, resampling or filtering.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from decompose import decompose
from PIL import Image, ImageChops
from score import check_transport, quality


def validate(jobs, engines, samples=512):
    if len(jobs) != len(engines) or tuple(engines[:2]) != ("cycles", "neo"):
        raise ValueError("need Cycles and Neo, in order")
    transport = None
    film = None
    used = {}
    for e, j in zip(engines, jobs):
        transport = check_transport(j, transport)
        identity = j["name"], j["width"], j["height"], j["frame"], j["exposure"]
        if (film is not None and identity != film) or j["height"] != 1080 or not math.isfinite(j["exposure"]):
            raise ValueError("incompatible film")
        film = identity
        if e == "cycles" and j.get("blender") != jobs[0].get("blender"):
            raise ValueError("different Blender versions")
        validate_batch(j, e, samples, used.get(e, set()))
        used.setdefault(e, set()).update(j["seeds"])
    return transport


def validate_batch(j, e, samples, used):
    count = j["chunks"]
    if (
        not j["ref"]
        or j.get("runs", 1) != 1
        or (e == "neo" and not j.get("agx_exact"))
        or j.get("denoise")
        or j.get("denoiser", "none") != "none"
        or j.get("probe")
        or j.get("experiment")
        or j["tag"] != f"{e}_{samples}r"
        or j["spp"] * count != samples
        or j["parts"] < 2
        or j["parts"] % 2
        or count % j["parts"]
        or len(j["seeds"]) != count
        or len(set(j["seeds"])) != count
        or used.intersection(j["seeds"])
    ):
        raise ValueError("not independent raw reference batches")


def db(mse):
    return 10 * math.log10(255**2 / mse) if mse > 0 else None


def compare(cycles, neo, repeat=None, samples=512):
    folders = [cycles, neo] + ([repeat] if repeat else [])
    engines = ["cycles", "neo"] + (["cycles"] if repeat else [])
    paths = [d / f"{e}_{samples}r.json" for d, e in zip(folders, engines)]
    jobs = [json.loads(p.read_text()) for p in paths]
    # The evaluated frame lives in the export used for this film. Follow
    # links to the original capture rather than trusting a staging directory.
    capture = json.loads(paths[1].resolve().with_name("scene.json").read_text())
    for key in ("frame", "width", "height", "exposure"):
        if jobs[1].setdefault(key, capture[key]) != capture[key]:
            raise ValueError(f"capture mismatch: {key}")
    limits = capture["limits"]
    source = [*limits["clamp"], limits["blur"]]
    if jobs[1].get("source_controls", source) != source:
        raise ValueError("capture mismatch: source clamp or filter")
    mode, controls = validate(jobs, engines, samples)
    if mode == "scene" and controls is not None and controls != source:
        raise ValueError("source and reference settings differ")
    w, h = jobs[0]["width"], jobs[0]["height"]

    def read(p, suffix=".png"):
        with Image.open(p.with_suffix(suffix)) as im:
            if im.size != (w, h):
                raise ValueError("mismatched reference dimensions")
            return im.convert("RGB")

    images = [read(p) for p in paths]
    deltas = [
        max(hi for _, hi in ImageChops.difference(im, read(p, ".blender.png")).getextrema())
        for p, im in zip(paths[:2], images[:2])
    ]
    if max(deltas) > 1:
        raise ValueError("raw film differs from Blender development")
    halves = [np.asarray(read(p, f".{ab}.png"), np.float32) for p in paths[:2] for ab in "ab"]
    if any(np.array_equal(a, b) for a in halves[:2] for b in halves[2:]):
        raise ValueError("shared reference data")
    noise = decompose(*halves)
    c, n = images[:2]
    if np.array_equal(c, n):
        raise ValueError("identical cross-engine inputs")
    raw, ssim, detail = quality(n, c)
    row = dict(
        scene=jobs[0]["name"],
        frame=capture["frame"],
        exposure=capture["exposure"],
        display_max_error=deltas,
        width=w,
        height=h,
        spp=samples,
        profile=mode,
        controls=controls,
        legacy=",".join(e for e, j in zip(engines, jobs) if "controls" not in j),
        raw_db=raw,
        ssim=ssim,
        detail_db_on_cycles=detail,
        reference_status="diagnostic",
        raw_mse=255**2 * 10 ** (-raw / 10),
        **noise,
        noise_only_db_est=db(noise["cycles_noise"] + noise["neo_noise"]),
        signal_db_est=db(noise["signal_mse"]),
    )
    # An independent second Cycles film is stronger evidence than extrapolation
    # from 256 spp. Neither this nor a denoised output can pass the raw gate.
    if repeat:
        alt = images[2]
        if np.array_equal(c, alt) or np.array_equal(n, alt):
            raise ValueError("identical repeat")
        row["cycles_repeat_db"], row["cycles_repeat_ssim"] = quality(alt, c)[:2]
        row["vs_repeat_db"], row["vs_repeat_ssim"] = quality(n, alt)[:2]
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cycles", type=Path)
    p.add_argument("neo", type=Path)
    p.add_argument("--repeat", type=Path)
    p.add_argument("--samples", type=int, default=512)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
