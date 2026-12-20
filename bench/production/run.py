"""Guarded, serial launcher. Run from repository root on macOS."""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import quiet
from snapshot import Snapshot

sys.path.pop(0)  # Keep production.score ahead of the unrelated core scorer.

SCENES = {
    "classroom": "classroom/classroom",
    "monster": "monster_under_the_bed_sss_demo_by_metin_seven",
    "flat": "flat-archiviz",
    "fur": "hair_nodes-animal_fur_examples",
}
ROOT = Path("target/production").resolve()
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def require_panoramas(folder):
    """A missing probe panorama otherwise renders successfully using a fallback sky."""
    scene = json.loads((folder / "scene.json").read_text())
    env = scene["environment"]
    for field, name in (("hdri_path", "world.hdr"), ("camera_panorama", "camera.hdr")):
        path = folder / name
        if env.get(field) and (not path.is_file() or not path.stat().st_size):
            raise ValueError(f"missing captured panorama {path}")
    return scene


def light_proposal(scene, override=None):
    """A ray-selective pane exposes different integrands to the two MIS techniques."""
    if override is not None:
        return override
    if (
        scene.get("use_light_tree") is False
        and scene.get("portals")
        and not scene.get("sky_visibility")
        and any(m.get("camera_glossy") for m in scene["materials"].values())
    ):
        return "portal-diffuse"
    return "auto"


@contextlib.contextmanager
def sampling_environment(proposal):
    # The launcher runs scenes serially. The next scene must see the
    # original environment even after a failed or discarded lease.
    key = "NB_STILL_GLOBAL_LIGHTS"
    if proposal != "portal-diffuse" or key in os.environ:
        yield
        return
    os.environ[key] = proposal
    try:
        yield
    finally:
        os.environ.pop(key, None)


def require_scene_transport(env):
    """An audit binary may override even explicitly supplied scene settings."""
    for name in ("PHYSICS_REFERENCE", "PHYSICS_UNCLAMPED"):
        if env.get("NB_" + name, env.get("HB_" + name)) == "1":
            raise ValueError(f"unset the audit override {name} before measuring a production profile")


def require_profile(profile, env):
    if profile == "audit":
        if env.get("NB_PHYSICS_REFERENCE") != "1":
            raise ValueError("audit requires explicit NB_PHYSICS_REFERENCE=1")
    else:
        require_scene_transport(env)


@contextlib.contextmanager
def scene_transport(limits, profile):
    """Set R6 toggles per subprocess. Numeric thresholds still come from the capture."""
    if limits is None:
        yield
        return
    switches = {
        "NB_CLAMP_INDIRECT": limits["clamp"][1] > 0 and profile not in ("physical", "no-indirect"),
        "NB_FILTER_GLOSSY": limits["blur"] > 0 and profile not in ("physical", "no-glossy"),
    }
    previous = {k: os.environ.get(k) for k in switches}
    try:
        os.environ.update({k: str(int(v)) for k, v in switches.items()})
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cycles", "capture", "neo"))
    p.add_argument("scenes", nargs="+", choices=list(SCENES))
    p.add_argument(
        "--profile",
        choices=["scene", "physical", "audit", "no-indirect", "no-glossy"],
        default="scene",
        help="scene or reduced controls. audit disables both clamps and filtering, with full glossy depth",
    )
    p.add_argument("--round", default="r1")
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--passes", default="8,32,64,256r")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--chunks", default=1, type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw-seed", type=int, default=117)
    p.add_argument("--parts", type=int, default=1, help="release the shared lease between raw batches")
    p.add_argument(
        "--no-walk", action="store_true", help="probe only, disable constant Principled subsurface weight"
    )
    p.add_argument(
        "--smooth-falloff",
        action=argparse.BooleanOptionalAction,
        help="apply captured quadratic Light Falloff smoothing in Neo (default on)",
    )
    p.add_argument("--probe", action="store_true", help="dump raw radiance, albedo and normals at two seeds")
    p.add_argument(
        "--tree", choices=["scene", "off", "on"], default="scene", help="Cycles light tree for a probe"
    )
    p.add_argument(
        "--diffuse", type=int, choices=range(0, 13), help="override diffuse bounce limit for a probe"
    )
    p.add_argument(
        "--mute-light", choices=("POINT", "AREA", "SUN"), help="mute one light type in a Cycles probe"
    )
    p.add_argument(
        "--no-lamp-mis", action="store_true", help="disable MIS on Cycles analytic lamps in a probe"
    )
    p.add_argument(
        "--pattern",
        choices=["scene", "SOBOL_BURLEY", "TABULATED_SOBOL", "BLUE_NOISE"],
        default="scene",
        help="override the Cycles sequence on probe runs",
    )
    p.add_argument("--fresh", action="store_true", help="bypass scene cache lookup on capture")
    p.add_argument(
        "--region",
        nargs=4,
        type=int,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Neo crop in full film coordinates, for diagnosis only",
    )
    p.add_argument(
        "--adaptive", type=float, help="Neo candidate only, first convergence test after 16 samples"
    )
    args = p.parse_args()
    if args.mode == "neo":
        require_profile(args.profile, os.environ)
    if args.adaptive is not None and (
        args.mode != "neo"
        or args.probe
        or not 0 < args.adaptive <= 0.25
        or not all(v.isdigit() and 16 < int(v) <= 64 for v in args.passes.split(","))
    ):
        p.error(
            "use --adaptive on Neo denoised trials only, with 17 to 64 samples and threshold in (0, 0.25]"
        )
    if args.region and (args.mode != "neo" or min(args.region) < 0 or min(args.region[2:]) == 0):
        p.error("use Neo and a non-empty region with non-negative coordinates")
    if (args.pattern != "scene" or args.no_lamp_mis or args.mute_light) and not (
        args.mode == "cycles" and args.probe
    ):
        p.error("--pattern, --mute-light and --no-lamp-mis require a Cycles probe")
    if args.mode == "capture" and args.profile != "scene":
        p.error("capture once with source values, select the transport profile on render")
    if args.smooth_falloff is not None and args.mode != "neo":
        p.error("--smooth-falloff requires Neo")
    if args.mode == "neo" and os.getenv("NB_STILL_PROBE") not in (
        None,
        "nee",
        "lamp",
        "balance",
        "rr",
        "full",
        "independent",
        "legacy",
        "walk-qmc",
        "dwivedi",
        "walk-both",
        "walk-cap",
    ):
        p.error("unrecognized NB_STILL_PROBE")
    if args.no_walk and not args.probe:
        p.error("--no-walk is a diagnostic only")
    if args.probe and (
        args.mode == "capture"
        or args.chunks != 1
        or args.parts != 1
        or not args.passes.isdigit()
        or not 1 <= int(args.passes) <= 32
    ):
        p.error("probe needs one 1–32 spp render budget")
    if (args.tree != "scene" and args.mode != "cycles") or (
        (args.tree != "scene" or args.diffuse is not None) and not args.probe
    ):
        p.error("light tree is a Cycles probe option, bounce limits require a probe")
    if not args.round.isalnum() or args.round in ("", ".", ".."):
        p.error("use an alphanumeric round name")
    if not 8 <= args.height <= 1080 or not 1 <= args.runs <= 5 or not 1 <= args.chunks <= 32:
        p.error("height 8-1080, 1-5 runs, 1-32 chunks required")
    if not 1 <= args.parts <= 32 or (args.parts > 1 and args.chunks < 2):
        p.error("split raw references into batches of at least two chunks")
    os.nice(12)
    os.environ.update(
        RAYON_NUM_THREADS="5",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        NB_RENDER_CORE="1",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="120",
        NB_BENCH_MEASURE_LAUNCH="1",
    )
    quiet.ALLOWED.add("production")
    for name in args.scenes:
        src = Path("target/scenes", SCENES[name] + ".blend").resolve(strict=True)
        base = ROOT / name / args.round
        base.mkdir(parents=True, exist_ok=True)
        limits = None
        if args.mode == "neo":
            captured = require_panoramas(base)
            proposal = light_proposal(captured, os.getenv("NB_STILL_GLOBAL_LIGHTS"))
            limits = captured["limits"]
        passes = ["scene"] if args.mode == "capture" else args.passes.split(",")
        for band, part in ((b, k) for b in passes for k in range(args.parts)):
            ref = band.endswith("r")
            spp = 0 if band == "scene" else int(band.rstrip("r"))
            if (
                (args.chunks > 1 and not ref)
                or (args.mode != "capture" and not 1 <= spp <= 512)
                or args.chunks * args.parts * spp > 4096
            ):
                p.error("chunk only raw references, with 1-512 samples per chunk and at most 4096 total")
            # The fused shader subdivides dispatches. Only extend short
            # non-fiber trials, never the high-resolution raw batches.
            cap = 128 if args.mode == "neo" and not ref and name in ("classroom", "monster") else 64
            if (args.height > 540 and ref and spp > 32) or (args.height > 240 and spp > cap):
                p.error("use smaller reference chunks at high resolution on a shared desktop")
            if ref and args.chunks > 1:
                band = str(spp * args.chunks * args.parts) + "r"
            job = dict(
                chunks=args.chunks,
                height=args.height,
                name=name,
                spp=spp,
                ref=ref,
                runs=1 if ref else args.runs,
                seed=args.raw_seed + part * args.chunks if ref else args.seed,
                part=part,
                parts=args.parts,
                out=str(base),
                tag=args.mode + "_" + band,
            )
            if args.mode != "capture":
                job["profile"] = args.profile
            if args.mode == "neo":
                if "NB_STILL_PROBE" in os.environ:
                    if not args.probe:
                        p.error("NB_STILL_PROBE requires a raw probe")
                    job["experiment"] = os.environ["NB_STILL_PROBE"]
                job["smooth_falloff"] = args.smooth_falloff is not False
                if name == "fur":
                    job["cubic_ribbons"] = os.environ.get("NB_PRODUCTION_SPLINE", "1") == "1"
                job["sun_sampling"] = os.environ.get("NB_STILL_SUN", "split")
                if job["sun_sampling"] not in ("off", "mis", "split"):
                    p.error("NB_STILL_SUN must be off, mis or split")
                job["light_sampling"] = proposal
            if args.probe:
                if args.mode == "cycles":
                    job["pattern"] = args.pattern
                    job["no_lamp_mis"] = args.no_lamp_mis
                    job["mute_light"] = args.mute_light
                job.update(
                    probe=True,
                    no_walk=args.no_walk,
                    tree=args.tree,
                    diffuse=args.diffuse,
                    tag=args.mode + "_probe" + band,
                    runs=2,
                    ref=True,
                    seed=args.seed,
                )
            if args.adaptive is not None:
                job.update(
                    adaptive=args.adaptive, adaptive_min=12, core_pack=os.environ.get("NB_CORE_PACK", "auto")
                )
            if args.region:
                job.update(
                    region=args.region,
                    film_height=args.height,
                    tag="crop_" + "-".join(map(str, args.region)) + "_" + job["tag"],
                )
            log = base / (job["tag"] + (f".p{part}" if args.parts > 1 else "") + ".log")
            if args.mode == "capture":
                lookup = time.perf_counter()
                snapshot = Snapshot(base.parent, src, args.height, BLENDER)
                cached = None if args.fresh else snapshot.restore(base)
                lookup_ms = (time.perf_counter() - lookup) * 1000
                if cached is not None:
                    record = dict(
                        job, **cached, cache_hit=True, cache_key=snapshot.version, capture_wall_ms=lookup_ms
                    )
                    log.with_suffix(".json").write_text(json.dumps(record, indent=2))
                    print(name, "verified input cache hit", lookup_ms, flush=True)
                    continue
            if (
                args.parts > 1
                and log.with_suffix(".json").exists()
                and (
                    part + 1 < args.parts
                    or ((base / f"{job['tag']}.png").exists() and (base / f"{job['tag']}.json").exists())
                )
                and (base / f"{job['tag']}.{part}.linear").exists()
            ):
                prev = json.loads(log.with_suffix(".json").read_text())
                if all(prev.get(k) == v for k, v in job.items() if not (args.region and k == "height")):
                    print("resuming after", log, flush=True)
                    continue
            if args.mode == "neo":
                cmd = ["target/release/examples/production", json.dumps(job)]
                if args.probe:
                    os.environ["NB_DUMP_AOV"] = str(base / "probe")
                elif ref and args.chunks > 1:
                    os.environ["NB_DUMP_AOV"] = str(base / "sample")
                else:
                    os.environ.pop("NB_DUMP_AOV", None)
                if args.adaptive is not None:
                    os.environ.update(NB_ADAPTIVE=str(args.adaptive), NB_ADAPTIVE_MIN="12")
                else:
                    os.environ["NB_ADAPTIVE"] = "0" if ref or args.probe or args.height > 540 else "0.01"
            else:
                cmd = [
                    BLENDER,
                    "-b",
                    "--factory-startup",
                    "-Y",
                    "--disable-depsgraph-on-file-load",
                    "-t",
                    "5",
                    str(src),
                    "--python-exit-code",
                    "2",
                    "-P",
                    "bench/production/" + args.mode + ".py",
                    "--",
                    json.dumps(job),
                ]
            print(name, band, flush=True)
            for _attempt in range(4):
                with (
                    log.open("w") as f,
                    contextlib.redirect_stdout(f),
                    sampling_environment(job.get("light_sampling")),
                    scene_transport(limits, args.profile),
                ):
                    code = quiet.main(cmd)
                if code != 75:
                    break
                time.sleep(2)
            if code:
                print(log.read_text()[-1200:])
                raise SystemExit(code)
            child_done_ns = time.time_ns()
            rows = [json.loads(s[7:]) for s in log.read_text().splitlines() if s.startswith("RESULT ")]
            if len(rows) != 1:
                raise RuntimeError(str(log))
            print(rows[0], flush=True)
            if args.mode != "capture":
                if rows[0].get("applied_profile") != job["profile"]:
                    raise RuntimeError("missing or mismatched profile, rebuild the benchmark")
                seeds = [job["seed"] + i if ref else job["seed"] for i in range(job["runs"] * job["chunks"])]
                if args.probe:
                    seeds = [args.seed, args.seed + 41]
                if rows[0].get("seeds") != seeds or len(rows[0]["ms"]) != len(seeds):
                    raise RuntimeError(f"wrong seeds or sample count: {log}")
            if args.mode == "capture":
                from concurrent.futures import ThreadPoolExecutor

                from PIL import Image

                side = rows[0]["atlas_side"]
                count = rows[0]["tiles"]

                def split(i, base=base, side=side, count=count):
                    with Image.open(base / f"tiles{i}.tga") as atlas:
                        assert atlas.width == atlas.height == 384 * side
                        for k in range(min(side * side, count - i * side * side)):
                            x, y = k % side * 384, (side - 1 - k // side) * 384
                            atlas.crop((x, y, x + 384, y + 384)).save(
                                base / f"map{i * side * side + k}.png", compress_level=1
                            )

                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(split, range((count + side * side - 1) // (side * side))))
                from height_fields import finish

                finish(base, json.loads((base / "scene.json").read_text())["materials"])
                start = rows[0].pop("launch_ns")
                cached_ok = snapshot.save(base, rows[0])
                rows[0].update(
                    child_wall_ms=(child_done_ns - start) / 1e6,
                    capture_wall_ms=(time.time_ns() - start) / 1e6 + lookup_ms,
                    cache_hit=False,
                    cache_saved=cached_ok,
                    cache_key=snapshot.version,
                    lookup_ms=lookup_ms,
                )
            record = dict(job, **rows[0])
            if args.mode == "neo" and not args.probe and record.get("launch_to_png_ms") is not None:
                captured = json.loads((base / "capture_scene.json").read_text())
                if "capture_wall_ms" in captured:
                    record["file_to_png_ms"] = record["launch_to_png_ms"] + captured["capture_wall_ms"]
            log.with_suffix(".json").write_text(json.dumps(record, indent=2))
            if part + 1 == args.parts and args.parts > 1:
                records = [
                    json.loads((base / (job["tag"] + f".p{k}.json")).read_text()) for k in range(args.parts)
                ]
                if args.profile == "audit":
                    from score import require_audit_parts

                    require_audit_parts(record, records)
                for k in ("ms", "seeds", "denoise_ms", "trace_ms"):
                    if k in record:
                        record[k] = [v for z in records for v in z[k]]
                assert len(set(record["seeds"])) == args.chunks * args.parts
                record.update(seed=args.raw_seed, chunks=args.chunks * args.parts)
                (base / (job["tag"] + ".json")).write_text(json.dumps(record, indent=2))
            time.sleep(1.5)


if __name__ == "__main__":
    main()
