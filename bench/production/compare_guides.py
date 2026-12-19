"""Compare guide policies, rejecting changes to either raw radiance plane."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_probes import buffers
from PIL import Image
from score import ROOT, SCENES


def check_radiance(previous, current):
    if previous.shape != current.shape or not np.array_equal(previous[0], current[0]):
        raise ValueError("radiance changed between guide policies")


def paired_probe(folder, engine):
    meta = json.loads((folder / f"{engine}_probe32.json").read_text())
    seeds = meta.get("seeds", [])
    if (
        not meta.get("probe")
        or not meta["ref"]
        or meta["spp"] != 32
        or len(set(seeds)) != 2
        or len(seeds) != 2
    ):
        raise ValueError("expected a two-seed 32-sample raw probe")
    planes = [buffers(folder / f"{engine}_probe32-{k}.aov") for k in range(2)]
    for item in planes:
        if item.shape[1:3] != (meta["height"], meta["width"]) or not np.isfinite(item).all():
            raise ValueError(f"invalid probe in {folder}")
    if np.array_equal(planes[0][0], planes[1][0]):
        raise ValueError("duplicate radiance across probe seeds")
    return seeds, planes


def isolate_guides(home, legacy, current, output):
    """Stage a separate OIDN-only control. Never modify or retime a measured render."""
    old, new = [json.loads((home / tag / "neo_probe32.json").read_text()) for tag in (legacy, current)]
    if old.get("experiment") != "legacy" or new.get("experiment"):
        raise ValueError("expected a legacy probe and an unmodified probe")
    for key in (
        "name",
        "height",
        "width",
        "spp",
        "seeds",
        "light_sampling",
        "smooth_falloff",
        "diffuse",
        "no_walk",
        "exposure",
    ):
        if old[key] != new[key]:
            raise ValueError(f"different {key} in guide control")
    _, a = paired_probe(home / legacy, "neo")
    _, b = paired_probe(home / current, "neo")
    mismatches = [int(np.any(x[0] != y[0], axis=2).sum()) for x, y in zip(a, b, strict=True)]
    # No timing from either source describes this offline combination.
    out = home / output
    out.mkdir(exist_ok=False)
    record = {k: new[k] for k in ("name", "width", "height", "spp", "seeds", "probe", "ref", "exposure")}
    record.update(offline=True, rgb_from=current, guides_from=legacy, different_pixels=mismatches)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        with (out / f"neo_probe32-{i}.aov").open("xb") as f:
            np.array([new["width"], new["height"]], "<u4").tofile(f)
            y[0].tofile(f)
            x[1:].tofile(f)
    (out / "neo_probe32.json").write_text(json.dumps(record, indent=2))
    print(out, "source RGB pixels differing per seed", mismatches)


def report(scene, before, after):
    home = ROOT / scene
    source = home / before
    data = json.loads((source / "neo_probe32.json").read_text())
    if data.get("offline"):
        if data.get("rgb_from") != after:
            raise ValueError("offline control for a different RGB source")
        source = home / after
    seeds, cycles = paired_probe(source, "cycles")
    seed1, old = paired_probe(home / before, "neo")
    seed2, new = paired_probe(home / after, "neo")
    if seeds != seed1 or seed1 != seed2:
        raise ValueError("seed mismatch")
    for a, b in zip(old, new, strict=True):
        check_radiance(a, b)
    for engine, tag, planes in [("cycles", source.name, cycles), ("neo", before, old), ("neo", after, new)]:
        guide_mae = np.abs(((planes[0][1:] + planes[1][1:]) - (cycles[0][1:] + cycles[1][1:])) * 0.5).mean(
            axis=(1, 2, 3)
        )
        for guide in ["raw", "rgb", "albedo", "both"]:

            def read(i):
                with Image.open(home / tag / f"{engine}_probe32-{i}-{guide}.png") as image:
                    return np.array(image.convert("RGB"), np.float32)

            x, y = read(0), read(1)
            if x.shape != planes[0].shape[1:] or x.shape != y.shape:
                raise ValueError("image size mismatch")
            yield dict(
                scene=scene,
                engine=engine,
                variant=tag,
                channels=guide,
                seed0=seeds[0],
                seed1=seeds[1],
                paired_variance=np.mean((x - y) ** 2, dtype=np.float64) * 0.5,
                albedo_mae=guide_mae[0],
                normal_mae=guide_mae[1],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--isolate",
        action="store_true",
        help="write offline Neo replay inputs to a fresh round instead of a CSV",
    )
    p.add_argument("--scenes", nargs="+", choices=list(SCENES), default=["classroom", "monster"])
    args = p.parse_args()
    if args.isolate:
        if not args.output.name.isalnum() or args.output != Path(args.output.name):
            p.error("a fresh round name is required")
        for scene in args.scenes:
            isolate_guides(ROOT / scene, args.before, args.after, args.output)
        raise SystemExit(0)
    rows = [r for scene in args.scenes for r in report(scene, args.before, args.after)]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
