"""Render a .blend with Neo Metal and a standalone compositor. Run from repository root."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from composite import composite, histogram
from film import develop, requested_passes, write_exr

HERE = Path(__file__).resolve().parent
PROD = HERE.parent / "production"
BINARY = Path("target/release/examples/production").resolve()
BLENDER = os.getenv("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def parent_has_lease():
    """An entire short fixture can run as a direct child of this worktree's lock.sh."""
    root = HERE.parents[1]
    lock = Path(os.getenv("NB_BENCH_LOCK", root.parent.parent / ".gpu-bench.lock"))
    local = root / "target" / "layers.lock"
    try:
        owner = str(os.getppid())
        return local.read_text().strip() == owner and lock.read_text().strip() == owner
    except FileNotFoundError:
        return False


def checked(cmd, log, lease=False, env=None):
    command = ([HERE / "lock.sh"] if lease and not parent_has_lease() else []) + cmd
    with log.open("w") as f:
        ret = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    s = log.read_text(errors="replace")
    if ret.returncode or "Metal retry" in s:
        raise RuntimeError(f"{log}: failed with {ret.returncode}\n{s[-2200:]}")
    return s


def blender(src, script, job, log, lease, *, debug_cycles=False):
    env = dict(
        os.environ,
        NB_BENCH_LAUNCH_NS=str(time.time_ns()),
        NB_PACK_IMAGES="1",
        NB_COMPRESS_GEOMETRY="1",
        NB_MATERIAL_NODES="1",
    )
    env.pop("PYTHONPATH", None)
    return checked(
        [
            BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "4",
            "--python-exit-code",
            "2",
            *(["--debug-cycles"] if debug_cycles else []),
            src,
            "-P",
            script,
            "--",
            job,
        ],
        log,
        lease,
        env,
    )


def inspect(src, folder):
    file = folder / "graph.json"
    blender(src, HERE / "inspect_scene.py", file, folder / "inspect.log", False)
    info = json.loads(file.read_text())
    with src.open("rb") as f:
        info["source_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    file.write_text(json.dumps(info, indent=2))
    return info


def adapt_legacy_scattering(spec):
    """The fixed-material walk rejects mixed closures. Keep compiled node programs intact."""
    changed = False
    for name, mat in spec["materials"].items():
        if "node_graph" in mat or "subsurface_weight" not in mat:
            continue
        if mat.get("transmission", 0) <= 0 and mat.get("metallic", 0) <= 0:
            continue
        weight = mat.pop("subsurface_weight")
        spec["notes"].append(
            [name, f"mixed legacy BSDF, subsurface weight {weight:g} omitted, transmission and metal retained"]
        )
        changed = True
    return changed


def side_inputs(folder, spec):
    """Pack the unlit color charts bottom-up like Blender image.pixels."""
    from PIL import Image

    for mat in spec["materials"].values():
        job = mat.get("side_input")
        if not job:
            continue
        index, side, tile = job["index"], job["side"], job["tile"]
        if not (0 <= index < spec["node_images"] and 0 <= tile < spec["tiles"]):
            raise ValueError("sided material index outside atlas")
        with Image.open(folder / f"map{tile}.png") as image:
            if image.size != (side, side):
                raise ValueError("sided input size changed")
            pixels = image.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
            (folder / f"node{index}.rgba").write_bytes(pixels)


def discard_geometry(d):
    """Release only derived geometry and unlit textures after film verification."""
    for pattern in (
        "geometry.bin",
        "motion.bin",
        "instances.bin",
        "attr*.rgba",
        "overlay.bin",
        "curves.bin",
        "node*.rgba",
        "attr*.bin",
        "emission*.bin",
        "tiles*.tga",
        "map*.png",
    ):
        for path in d.glob(pattern):
            path.unlink()


def render(folder, spp, seed):
    spec = json.loads((folder / "scene.json").read_text())
    if any("projection" in row for row in spec["layer_blocks"]):
        import motion

        motion.prepare(folder, spec)
    if adapt_legacy_scattering(spec):
        (folder / "scene.json").write_text(json.dumps(spec, indent=2))
    if spec["tiles"]:
        sys.path.insert(0, str(HERE.parent / "material_nodes"))
        from render import tiles

        tiles(folder, spec["tiles"])
        side_inputs(folder, spec)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_")) or k == "NB_BENCH_LOCK"}
    env.update(NB_RENDER_CORE="1", NB_ADAPTIVE="0", NB_PACK_IMAGES="1", NB_DEBUG="1")
    # Scene-specific clamping needs an explicit opt-in with the reciprocal core.
    if any(value > 0 for value in spec.get("limits", {}).get("clamp", ())):
        env["NB_CLAMP_INDIRECT"] = "1"
    if spec.get("limits", {}).get("blur", 0.) > 0:
        env["NB_FILTER_GLOSSY"] = "1"
    (folder / "integrator.json").write_text(json.dumps(dict(
        switches={k: env.get(k, "0") for k in ("NB_CLAMP_INDIRECT", "NB_FILTER_GLOSSY", "NB_ADAPTIVE")},
        limits=spec.get("limits"), bounces=spec.get("bounces"),
        transparent=spec.get("transparent_bounces"), volume=spec.get("volume_bounces"),
    ), indent=2))
    world = spec.get("environment", {})
    if spec.get("film_transparent") and world.get("hdri_path") and world.get("camera_panorama"):
        # Transparent Combined subtracts all primary misses. Leave the
        # lighting panorama in the environment slot for indirect rays.
        # The independent camera panorama is not a lighting replacement.
        env["NB_NO_CAMERA_BG"] = "1"
    job = {
        "out": str(folder),
        "height": spec["height"],
        "spp": spp,
        "seed": seed,
        "ref": True,
        "runs": 1,
        "tag": "neo",
        "layer": True,
    }
    def dispatch(scene, args, log):
        dispatch_film(scene, args, log, env)

    dispatch(spec, job, folder / "metal.log")
    if any(row["flags"] & 4 for row in spec["layer_blocks"]):
        from catcher import baseline

        baseline(folder, spec, job, dispatch)
        spec["catcher_seed"] = seed
        (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def dispatch_film(spec, job, log_path, env):
    log = checked([BINARY, json.dumps(job)], log_path, True, env)
    (result,) = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("RESULT ")]
    expected = {"device": "metal", "view_layer": spec["view_layer"], "samples": job["spp"]}
    if spec.get("emissive_fields"):
        expected["emissive_fields"] = len(spec["emissive_fields"])
    if result != expected:
        raise RuntimeError(f"unexpected render {result}")


def render_one(src, job, spp, seed):
    """Do capture and tracing under a single lease, before CPU assembly."""
    d = Path(job["out"])
    if parent_has_lease():
        blender(src, PROD / "capture.py", json.dumps(job), d / "capture.log", True)
        render(d, spp, seed)
    else:
        checked(
            [sys.executable, HERE / "one_layer.py", src, json.dumps(job), str(spp), str(seed)],
            d / "worker.log",
            True,
        )


def assemble(folder, graph, layers, all_passes=False):
    images, headers, records = {}, {}, []
    started = time.perf_counter()
    layer_seconds = {}
    for row, d in zip([l for l in graph["layers"] if l["enabled"]], layers, strict=True):
        spec = json.loads((d / "scene.json").read_text())
        if row["name"] != spec["view_layer"] or spec["frame"] != graph["frame"]:
            raise ValueError("snapshot does not match layer/frame")
        layer_start = time.perf_counter()
        values, meta, record = develop(d)
        audit = json.loads((d / "audit.json").read_text())
        record.update(
            material_paths=dict(Counter(a.get("path", "fixed") for a in audit.values())),
            approximated=sum(bool(a.get("approximations")) for a in audit.values()),
            notes=spec["notes"],
            baked_tiles=spec["tiles"],
            emission_fields=[
                {k: x[k] for k in ("name", "side", "mask")} for x in spec.get("emissive_fields", [])
            ],
            displacement_fields=spec.get("displacement_fields", 0),
        )
        if not all_passes:
            values, meta = requested_passes(row, values, meta)
        record["channels"] = list(values)
        images.update(values)
        headers.update(meta)
        records.append(record)
        layer_seconds[row["name"]] = time.perf_counter() - layer_start
    graph_start = time.perf_counter()
    seen = Counter()
    result = composite(graph, images, seen)
    images["Composite.Combined"] = result
    packed = time.perf_counter()
    exr = write_exr(folder / "neo.exr", images, headers)
    report = {
        "seconds": dict(develop_layers=layer_seconds, develop=graph_start - started,
                        composite=packed - graph_start, **exr),
        "frame": graph["frame"],
        "enabled": records,
        "nodes": histogram(graph["graph"]),
        "evaluated": seen,
        "transport": "Metal",
        "compositor": "NumPy/SciPy",
        "autoexec": False,
    }
    (folder / "layer-report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("blend", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--height", type=int, help="omit to use project resolution")
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--inspect", action="store_true")
    p.add_argument(
        "--all-passes",
        action="store_true",
        help="keep diagnostic planes in addition to project passes",
    )
    p.add_argument(
        "--expand-instances",
        action="store_true",
        help="use the ordinary flat mesh path even for repeated instances",
    )
    p.add_argument(
        "--discard-geometry",
        action="store_true",
        help="free snapshot storage after each successful layer",
    )
    a = p.parse_args()
    src = a.blend.resolve(strict=True)
    folder = a.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    graph = inspect(src, folder)
    if a.inspect:
        print(histogram(graph["graph"]).most_common())
        return
    if not BINARY.is_file():
        raise FileNotFoundError(BINARY)
    _, h, percent = graph["size"]
    height = a.height or h * percent // 100
    if a.spp < 1 or height < 1 or not (0 <= a.seed <= 2**31 - 1):
        p.error("invalid image size, sample count or seed")
    layers = []
    for i, row in enumerate(graph["layers"]):
        if not row["enabled"]:
            continue
        if shutil.disk_usage(folder).free < 650 * 2**20:
            raise RuntimeError("insufficient scratch space")
        d = folder / str(i)
        d.mkdir()
        layers.append(d)
        print("Capturing", row["name"], flush=True)
        job = {
            "height": height,
            "out": str(d),
            "view_layer": row["name"],
            "instances": not a.expand_instances,
        }
        render_one(src, job, a.spp, a.seed)
        if a.discard_geometry:
            # Keep scratch until the film has been validated and can be reopened.
            _, _, verified = develop(d)
            if verified["spp"] != a.spp:
                raise ValueError("wrong sample count")
            discard_geometry(d)
    assemble(folder, graph, layers, a.all_passes)
    if a.reference:
        from compare import score

        reference = folder / "reference"
        reference.mkdir()
        job = {"height": height, "out": str(reference), "spp": a.spp, "seed": a.seed}
        blender(src, HERE / "reference.py", json.dumps(job), reference / "cycles.log", True)
        score(reference, folder / "neo.exr")


if __name__ == "__main__":
    main()
