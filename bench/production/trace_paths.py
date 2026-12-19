"""Replay rare events on the actual film, preserving pixel, seed and sample numbers."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from compare_probes import buffers
from run import quiet, require_panoramas, require_scene_transport


def peaks(folder, count):
    job = json.loads((folder / "neo_probe32.json").read_text())
    if (
        job["spp"] != 32
        or job.get("no_walk")
        or job.get("diffuse") is not None
        or job.get("experiment")
        or job.get("region")
        or job["seeds"] != [job["seed"], job["seed"] + 41]
        or not job["probe"]
    ):
        raise ValueError("use a paired full-frame 32 spp Neo probe")
    a, b = [buffers(folder / f"neo_probe32-{i}.aov")[0] for i in range(2)]
    power = np.mean((a - b) ** 2, axis=2, dtype=float) * 0.5
    if not np.isfinite(power).all() or not power.sum() > 0 or not 0 < count <= power.size:
        raise ValueError("invalid variance map or count")
    top = np.argpartition(power.ravel(), -count)[-count:]
    order = top[np.argsort(-power.ravel()[top])]
    rows = []
    for rank, j in enumerate(order):
        y, x = map(int, np.unravel_index(j, power.shape))
        i = int(b[y, x].sum() > a[y, x].sum())
        rows.append(
            dict(
                rank=rank + 1,
                x=x,
                y=y,
                seed=job["seeds"][i],
                rgb=[a, b][i][y, x].tolist(),
                fraction=power[y, x] / power.sum(),
            )
        )
    return rows


def interface_rehits(logs, material):
    """Count consecutive exact hits and A-B-A face loops in *all* traced paths."""
    names = (logs / "materials.txt").read_text().splitlines()
    if names.count(material) != 1:
        raise ValueError("missing or ambiguous interface")
    mat_id = names.index(material) + 1
    rows = []
    files = sorted(logs.glob("paths-*.bin"))
    manifest = logs / "pixels.json"
    if manifest.exists():
        expected = [f"paths-{r['x']}-{r['y']}-{r['seed']}.bin" for r in json.loads(manifest.read_text())]
        if sorted(expected) != [f.name for f in files]:
            raise ValueError("incomplete or mixed trace directory")
    for path in files:
        _, x, y, seed = path.stem.split("-")
        data = np.fromfile(path, "<f4").reshape(32, 64, 20, 4)
        xyz, faces = data[:, :, 4, :3], data[:, :, 4, 3]
        hit = (data[:, :, 0, 3] != 0) & (data[:, :, 5, 3] == mat_id) & (faces > 0)
        if not np.isfinite(xyz[hit]).all() or not np.isfinite(faces[hit]).all():
            raise ValueError("invalid surface coordinates")
        pairs = hit[:, :-1] & hit[:, 1:]
        repeat = pairs & (xyz[:, :-1] == xyz[:, 1:]).all(2)
        loop = repeat[:, :-1] & repeat[:, 1:] & (faces[:, :-2] == faces[:, 2:])
        loop &= faces[:, :-2] != faces[:, 1:-1]
        rows.append(
            dict(
                x=int(x),
                y=int(y),
                seed=int(seed),
                samples=len(data),
                hits=int(hit.sum()),
                transitions=int(pairs.sum()),
                same_point=int(repeat.sum()),
                aba=int(loop.sum()),
                affected=int(loop.any(axis=1).sum()),
            )
        )
    if not rows or not any(r["hits"] for r in rows):
        raise ValueError("no traced rays reached the interface")
    return rows


def decode(folder, logs):
    """Validate against the *rendered* pair and dump the peak sample of every logged pixel.

    slots: 0-3 entry, 4-7 surface, 8 roulette, 9-13 visible light,
    14-15 BSDF light hit, 16-17 background or emission, 18-19 continuation.
    A negative light tag in slot 14 denotes a BSDF hit on the solar disk.
    """
    j = json.loads((folder / "neo_probe32.json").read_text())
    lamps = json.loads((folder / "scene.json").read_text())["lights"]
    materials = (logs / "materials.txt").read_text().splitlines()
    probes = {seed: buffers(folder / f"neo_probe32-{i}.aov")[0] for i, seed in enumerate(j["seeds"])}
    events = []
    for r in json.loads((logs / "pixels.json").read_text()):
        x, y, seed = [r[k] for k in ("x", "y", "seed")]
        paths = np.fromfile(logs / f"paths-{x}-{y}-{seed}.bin", "<f4").reshape(32, 64, 20, 4)
        # A distant emitter has infinite travel distance, not infinite energy.
        distance = paths[:, :, 12, 3]
        distance[np.isposinf(distance)] = 0
        if not np.isfinite(paths).all():
            raise ValueError("nonfinite path record")
        if np.all(paths[:, 0, 3, 3] == -1):
            rgb = paths[:, 0, 3, :3]
        else:
            # Initial v1 recordings used monotonically accumulating RGB.
            # Only decode those when the full pixel is reproduced below.
            rgb = paths[:, :, [3, 12, 16], :3].max((1, 2))
        expected = probes[seed][y, x]
        error = np.max(abs(rgb.mean(0) - expected))
        if not np.allclose(rgb.mean(0), expected, rtol=2.0e-6, atol=1.0e-6):
            raise ValueError(f"pixel replay differs at {x},{y}: {error}")
        sample = int(np.argmax(rgb.sum(1)))
        for step, b in enumerate(paths[sample]):
            if not b[0, 3]:
                break
            mid = int(b[5, 3]) - 1
            lamp = int(b[9, 0]) - 1
            label = int(b[19, 3]) - 1
            light = lamps[lamp] if 0 <= lamp < len(lamps) else None
            pdf = b[9, 2]
            angle = light["kind"].get("angle_deg", 0) if light else 0
            if angle and not b[13, 3]:
                # Legacy SUN stored integrated energy and a discrete PMF.
                # Use the same float32 cutoff as the Metal emitter.
                cosine = np.float32(np.cos(np.deg2rad(angle) / 2))
                if cosine < 0.999999:
                    pdf = float(pdf) / (2 * np.pi * (1 - float(cosine)))
            events.append(
                dict(
                    rank=r["rank"],
                    x=x,
                    y=y,
                    seed=seed,
                    sample=sample,
                    step=step,
                    bounce=int(b[1, 3]),
                    material=materials[mid] if mid >= 0 else "",
                    roughness=b[6, 3],
                    throughput_r=b[2, 0],
                    after_rr_r=b[8, 0],
                    label=["diffuse", "glossy", "transmission", "straight"][label] if label >= 0 else "",
                    outgoing_pdf=b[18, 3],
                    lamp=light["id"] if light else lamp if lamp >= 0 else "",
                    p_select=b[9, 1],
                    light_pdf_sr=pdf,
                    bsdf_pdf_sr=b[9, 3],
                    f_cos_r=b[10, 0],
                    visibility=b[10, 3],
                    light_value_r=b[11, 0],
                    mis_enabled=int(b[13, 3]),
                    mis_light=b[11, 3],
                    reverse_sun_r=b[14, 0] if b[14, 3] < 0 else 0,
                    mis_reverse_sun=b[15, 2] if b[14, 3] < 0 else 0,
                    cumulative_r_after_nee=b[12, 0],
                    sample_r=rgb[sample, 0],
                    pixel_r=expected[0],
                    max_rgb_error=error,
                )
            )
    return events


def export_csv(folder, logs):
    rows = decode(folder, logs)
    with (logs / "events.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("logs", type=Path)
    p.add_argument("--binary", default="target/release/examples/production")
    p.add_argument("--count", type=int, choices=range(1, 129), default=10, metavar="N")
    p.add_argument(
        "--rank-from", type=Path, help="choose coordinates on a different paired probe, validate on folder"
    )
    p.add_argument("--decode-only", action="store_true")
    p.add_argument("--interface", help="count exact surface loops for this material in existing path logs")
    args = p.parse_args()
    if args.interface:
        if args.interface not in json.loads((args.folder / "scene.json").read_text())["materials"]:
            p.error("interface is absent from the snapshot")
        print(json.dumps(interface_rehits(args.logs, args.interface), indent=2))
        return
    if args.decode_only:
        export_csv(args.folder, args.logs)
        return
    require_scene_transport(os.environ)
    require_panoramas(args.folder)
    args.logs.mkdir(exist_ok=True, parents=True)
    rows = peaks(args.rank_from or args.folder, args.count)
    (args.logs / "pixels.json").write_text(json.dumps(rows, indent=2))
    j = json.loads((args.folder / "neo_probe32.json").read_text())
    if args.rank_from:
        rank = json.loads((args.rank_from / "neo_probe32.json").read_text())
        if any(j[k] != rank[k] for k in ("seeds", "width", "height", "name", "controls")):
            raise ValueError("mismatched probe coordinates, seeds or settings")
    peaks(args.folder, 1)
    os.environ["NB_STILL_SUN"] = j.get("sun_sampling", os.environ.get("NB_STILL_SUN", "off"))
    os.environ["NB_STILL_GLOBAL_LIGHTS"] = j.get("light_sampling", "auto")
    os.nice(12)
    os.environ.update(
        NB_STILL_PATHS=str(args.logs.resolve()),
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="60",
        NB_RENDER_CORE="1",
        NB_ADAPTIVE="0",
        RAYON_NUM_THREADS="3",
    )
    quiet.ALLOWED.add("production")
    for seed in j["seeds"]:
        points = [[r["x"], r["y"]] for r in rows if r["seed"] == seed]
        if not points:
            continue
        job = dict(
            seed=seed,
            spp=32,
            cubic_ribbons=j.get("cubic_ribbons", False),
            height=j["height"],
            smooth_falloff=j.get("smooth_falloff", True),
            ref=True,
            tag="trace",
            out=str(args.folder.resolve()),
            profile=j["profile"],
            trace_pixels=points,
            runs=1,
        )
        print(seed, len(points), flush=True)
        for _ in range(4):
            code = quiet.main([args.binary, json.dumps(job)])
            if code != 75:
                break
        if code:
            raise SystemExit(code)
        for x, y in points:
            if (args.logs / f"paths-{x}-{y}-{seed}.bin").stat().st_size != 32 * 64 * 20 * 16:
                raise ValueError("unexpected trace length")

    export_csv(args.folder, args.logs)


if __name__ == "__main__":
    main()
