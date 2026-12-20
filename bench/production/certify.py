"""Check full-resolution raw output against a disjoint Cycles pair.

The last completed PNG pair can diagnose work in progress. Only the actual
stopping pair is eligible for certification. No alignment, crop or denoising.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from cross_reference import validate_batch
from PIL import Image
from reference_ladder import digest, inputs, status
from score import check_transport, quality, reference_gate


def error_stats(ca, cb, neo, na, nb):
    """Signed, noise-subtracted cross product in 8-bit display codes squared.

    Spatial variation (including nonuniform material errors) enters a
    conservative block standard error. This is a screen, not a proof of IID.
    """
    films = [np.asarray(im, dtype=np.float32) for im in (ca, cb, neo, na, nb)]
    for i, a in enumerate(films):
        if (
            a.shape != films[0].shape
            or a.ndim != 3
            or a.shape[-1] != 3
            or not a.size
            or not np.isfinite(a).all()
            or any(np.array_equal(a, b) for b in films[:i])
        ):
            raise ValueError("incompatible or duplicate films")
    a, b, n, x, y = films

    def psnr(u, v):
        return 10 * math.log10(255**2 / float(np.mean((u - v) ** 2, dtype=np.float64)))

    c = psnr(a, b)
    da, db = psnr(n, a), psnr(n, b)
    paired = ((a - x) * (b - y) + (a - y) * (b - x)) * 0.5
    signed = float(paired.mean(dtype=np.float64))
    h, w, _ = paired.shape
    starts = (np.arange(0, h, 32), np.arange(0, w, 32))
    # Include partial tiles, including the right edge of portrait/square films.
    sums = paired.mean(axis=2, dtype=np.float64) - signed
    blocks = np.add.reduceat(np.add.reduceat(sums, starts[0], axis=0), starts[1], axis=1)
    if blocks.size < 2:
        raise ValueError("not enough blocks")
    se = math.sqrt(float(np.sum(blocks**2)) * blocks.size / (blocks.size - 1)) / (h * w)
    upper = abs(signed) + 1.96 * se
    return dict(
        cycles_repeat_db=c,
        neo_to_a_db=da,
        neo_to_b_db=db,
        stable_mse=signed,
        stable_se=se,
        stable_upper_mse=upper,
        stable_rms_upper=math.sqrt(upper),
        reference_ready=c > 40,
        cross_pass=min(da, db) >= c,
        stable_pass=upper <= 0.25,
        passes=reference_gate(c, da, db, upper),
    )


def compare_pair(folder, neo_job):
    job = json.loads(neo_job.read_text())
    name = job["name"]
    state = status(folder, name, inputs(name))
    if not state["history"]:
        raise ValueError("no developed pair yet")
    cy = state["settings"]
    transport = check_transport(dict(cy, profile="scene"))
    check_transport(job, transport)
    count = job["spp"] * job["chunks"]
    validate_batch(job, "neo", count, set())
    capture = json.loads(neo_job.resolve().with_name("scene.json").read_text())
    for k in ("width", "height", "frame", "exposure"):
        if capture[k] != cy[k] or job.get(k, capture[k]) != cy[k]:
            raise ValueError(f"mismatched film: {k}")
    limits = capture["limits"]
    if [*limits["clamp"], limits["blur"]] != cy["controls"] or job["source_controls"] != cy[
        "source_controls"
    ]:
        raise ValueError("capture settings differ")
    seeds = []
    for k in range(job["parts"]):
        part = json.loads(neo_job.resolve().with_suffix(f".p{k}.json").read_text())
        if (
            part["part"] != k
            or part["chunks"] * job["parts"] != job["chunks"]
            or any(
                part.get(key) != job.get(key)
                for key in (
                    "tag",
                    "name",
                    "spp",
                    "ref",
                    "parts",
                    "controls",
                    "agx_exact",
                    "denoiser",
                    "width",
                    "height",
                    "exposure",
                    "sun_sampling",
                    "light_sampling",
                    "cubic_ribbons",
                    "profile",
                    "applied_profile",
                )
            )
            or part["seeds"] != list(range(part["seed"], part["seed"] + part["chunks"]))
        ):
            raise ValueError("inconsistent Neo chunks")
        seeds += part["seeds"]
    if seeds != job["seeds"]:
        raise ValueError("different Neo seed manifest")
    last = state["history"][-1]
    refs = [folder / f"cycles-{last['spp']}-{k}.png" for k in "AB"]
    if [digest(p) for p in refs] != last["png"]:
        raise ValueError("damaged reference images")

    def read(path):
        with Image.open(path) as im:
            if im.height != 1080 or im.size != (cy["width"], cy["height"]) or im.format != "PNG":
                raise ValueError("not the original film size")
            return im.convert("RGB")

    a, b = map(read, refs)
    neo, x, y, replay = [read(neo_job.with_suffix(s)) for s in (".png", ".a.png", ".b.png", ".blender.png")]
    if np.abs(np.asarray(neo, np.int16) - np.asarray(replay, np.int16)).max() > 1:
        raise ValueError("Neo display differs from Blender development")
    row = error_stats(a, b, neo, x, y)
    if abs(row["cycles_repeat_db"] - last["db"]) > 1.0e-7 or row["reference_ready"] != state["complete"]:
        raise ValueError("unverified reference threshold")
    return dict(
        name=name,
        frame=cy["frame"],
        width=cy["width"],
        height=cy["height"],
        cycles_spp_each=last["spp"],
        neo_spp=count,
        controls=cy["controls"],
        neo_to_a_ssim=quality(neo, a)[1],
        neo_to_b_ssim=quality(neo, b)[1],
        **row,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("neo_job", type=Path)
    args = p.parse_args()
    print(json.dumps(compare_pair(**vars(args)), indent=2, allow_nan=False))
