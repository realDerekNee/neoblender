"""Compare two timed full-resolution raw films on the same disjoint Cycles pair.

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


def error_stats(ca, cb, neo, na, nb, cycles, *, prefixes=None, repeat=None):
    """Signed, noise-subtracted cross product in 8-bit display codes squared.

    Spatial variation (including nonuniform material errors) enters a
    conservative block standard error. This is a screen, not a proof of IID.
    """
    images = [ca, cb, neo, na, nb, cycles]
    if prefixes is not None:
        u, v = prefixes
        images += [u, v]
    if repeat is not None:
        if prefixes is None:
            raise ValueError("matched repeat requires Cycles prefixes")
        images.append(repeat)
    films = [np.asarray(im, dtype=np.float32) for im in images]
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
    a, b, n, x, y, timed = films[:6]
    floor = 0.0
    if prefixes is not None:
        # Prefix U is a subset of A, V of B. The two *differences* are
        # independent. Swapping U and V introduces a shared-noise term.
        floor = float(np.mean((a - films[6]) * (b - films[7]), dtype=np.float64))

    def psnr(u, v):
        return 10 * math.log10(255**2 / float(np.mean((u - v) ** 2, dtype=np.float64)))

    c = psnr(a, b)
    da, db = psnr(n, a), psnr(n, b)
    ta, tb = psnr(timed, a), psnr(timed, b)
    half = ((a - x) * (b - y) + (a - y) * (b - x)) * 0.5
    paired = half
    if repeat is not None:
        other = films[-1]
        paired = ((a - n) * (b - other) + (a - other) * (b - n)) * 0.5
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
    # With an independent full repeat, compare central estimates at the
    # same sample budget. Keep the round-23 bound for a half-film screen.
    tested = max(0.0, signed) if repeat is not None else upper
    return dict(
        cycles_repeat_db=c,
        neo_to_a_db=da,
        neo_to_b_db=db,
        cycles_to_a_db=ta,
        cycles_to_b_db=tb,
        margin_a_db=da - ta,
        margin_b_db=db - tb,
        cycles_stable_mse=floor if prefixes is not None else None,
        cycles_stable_rms=math.sqrt(max(0, floor)) if prefixes is not None else None,
        stable_limit_rms=math.sqrt(max(0.25, floor)),
        stable_method="full_repeat" if repeat is not None else "split_bound",
        split_mse=float(half.mean(dtype=np.float64)),
        stable_rms=math.sqrt(max(0, signed)),
        stable_mse=signed,
        stable_se=se,
        stable_upper_mse=upper,
        stable_rms_upper=math.sqrt(upper),
        reference_ready=c > 40,
        cross_pass=da >= ta and db >= tb,
        stable_pass=tested <= max(0.25, floor),
        passes=reference_gate(c, da, db, ta, tb, tested, cycles_stable_mse=floor),
    )


def timed_job(path, engine, state):
    """Match a timed film to the reference and its actual constituent runs."""
    job = json.loads(path.read_text())
    cy = state["settings"]
    transport = check_transport(dict(cy, profile="scene"))
    check_transport(job, transport)
    count = job["spp"] * job["chunks"]
    used = {
        seed for batch in state["batches"] for seed in range(batch["first"], batch["first"] + batch["chunks"])
    }
    validate_batch(job, engine, count, used if engine == "cycles" else set())
    if (
        count <= 0
        or job["name"] != state["name"]
        or job.get("profile") != "scene"
        or job.get("source_controls") != cy["source_controls"]
    ):
        raise ValueError("different scene or source settings")
    if engine == "neo":
        capture = json.loads(path.with_name("scene.json").read_text())
        limits = capture["limits"]
        if [*limits["clamp"], limits["blur"]] != cy["controls"]:
            raise ValueError("capture settings differ")
        for k in ("width", "height", "frame", "exposure"):
            if capture[k] != cy[k] or job.get(k, capture[k]) != cy[k]:
                raise ValueError(f"mismatched film: {k}")
    elif any(job.get(k) != v for k, v in cy.items()):
        raise ValueError("different Cycles configuration or film")
    seeds, times = [], []
    for k in range(job["parts"]):
        part = json.loads(path.with_suffix(f".p{k}.json").read_text())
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
                    "source_controls",
                    "device",
                    "blender",
                    "frame",
                    "runs",
                    "denoise",
                    "probe",
                    "experiment",
                    "region",
                    "smooth_falloff",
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
            or len(part["ms"]) != part["chunks"]
        ):
            raise ValueError(f"inconsistent {engine} chunks")
        seeds += part["seeds"]
        times += part["ms"]
    if seeds != job["seeds"] or times != job["ms"] or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError(f"different {engine} seed or timing manifest")
    return job


def check_repeat(job, other):
    for key in (
        "name",
        "spp",
        "chunks",
        "parts",
        "frame",
        "width",
        "height",
        "exposure",
        "controls",
        "profile",
        "device",
        "smooth_falloff",
        "sun_sampling",
        "light_sampling",
        "cubic_ribbons",
        "agx_exact",
    ):
        if job.get(key) != other.get(key):
            raise ValueError(f"Neo repeat changed {key}")
    if set(job["seeds"]).intersection(other["seeds"]):
        raise ValueError("Neo repeat overlaps timed film")


def compare_pair(folder, neo_job, cycles_job, neo_repeat=None):
    neo_job, cycles_job = neo_job.resolve(strict=True), cycles_job.resolve(strict=True)
    name = json.loads(neo_job.read_text())["name"]
    state = status(folder, name, inputs(name))
    if not state["history"]:
        raise ValueError("no developed pair yet")
    cy = state["settings"]
    neo_run = timed_job(neo_job, "neo", state)
    cycles_run = timed_job(cycles_job, "cycles", state)
    last = state["history"][-1]

    def read(path):
        with Image.open(path) as im:
            if im.height != 1080 or im.size != (cy["width"], cy["height"]) or im.format != "PNG":
                raise ValueError("not the original film size")
            return im.convert("RGB")

    def pair(entry):
        refs = [folder / f"cycles-{entry['spp']}-{k}.png" for k in "AB"]
        if [digest(p) for p in refs] != entry["png"]:
            raise ValueError("damaged reference images")
        return tuple(map(read, refs))

    a, b = pair(last)
    count = cycles_run["spp"] * cycles_run["chunks"]
    prefix = next((r for r in state["history"] if r["spp"] == count and count < last["spp"]), None)
    if not prefix:
        raise ValueError("no earlier Cycles pair at the timed sample budget")
    neo, x, y, replay = [read(neo_job.with_suffix(s)) for s in (".png", ".a.png", ".b.png", ".blender.png")]
    if np.abs(np.asarray(neo, np.int16) - np.asarray(replay, np.int16)).max() > 1:
        raise ValueError("Neo display differs from Blender development")
    timed = read(cycles_job.with_suffix(".png"))
    if not np.array_equal(timed, read(cycles_job.with_suffix(".blender.png"))):
        raise ValueError("Cycles display differs from Blender development")
    other = None
    if neo_repeat is not None:
        path = neo_repeat.resolve(strict=True)
        check_repeat(neo_run, timed_job(path, "neo", state))
        for f in neo_job.parent.iterdir():
            if (
                f.name == "scene.json"
                or f.suffix in (".bin", ".hdr")
                or (f.name.startswith("map") and f.suffix == ".png")
            ):
                twin = path.parent / f.name
                if not twin.samefile(f) and digest(twin) != digest(f):
                    raise ValueError(f"changed repeat asset {f.name}")
        other = read(path.with_suffix(".png"))
        replay = read(path.with_suffix(".blender.png"))
        if np.abs(np.asarray(other, np.int16) - np.asarray(replay, np.int16)).max() > 1:
            raise ValueError("Neo repeat differs from Blender development")
    row = error_stats(a, b, neo, x, y, timed, prefixes=pair(prefix), repeat=other)
    if abs(row["cycles_repeat_db"] - last["db"]) > 1.0e-7 or row["reference_ready"] != state["complete"]:
        raise ValueError("unverified reference threshold")
    return dict(
        name=name,
        frame=cy["frame"],
        width=cy["width"],
        height=cy["height"],
        cycles_spp_each=last["spp"],
        neo_spp=neo_run["spp"] * neo_run["chunks"],
        cycles_timed_spp=cycles_run["spp"] * cycles_run["chunks"],
        neo_ms=sum(neo_run["ms"]),
        cycles_ms=sum(cycles_run["ms"]),
        controls=cy["controls"],
        neo_to_a_ssim=quality(neo, a)[1],
        neo_to_b_ssim=quality(neo, b)[1],
        cycles_to_a_ssim=quality(timed, a)[1],
        cycles_to_b_ssim=quality(timed, b)[1],
        **row,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("neo_job", type=Path)
    p.add_argument("cycles_job", type=Path)
    p.add_argument("--neo-repeat", type=Path)
    args = p.parse_args()
    print(json.dumps(compare_pair(**vars(args)), indent=2, allow_nan=False))
