"""Matched-seed film runs. Keep the captured render depsgraph fixed across seeds.

Use a separate lease per layer. A worker may be resumed after a failure only
by explicitly selecting a previous capture. Write no reference input here.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run
from film import develop


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(folder):
    """Lossless scratch reduction after releasing the shared render lease."""
    source = folder / "layer.nbf"
    path = folder / "layer.nbf.gz"
    with source.open("rb") as f, gzip.open(path, "xb", compresslevel=1) as out:
        shutil.copyfileobj(f, out, 1 << 20)
    with gzip.open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest(source):
            raise ValueError("lossless film verification failed")
    source.unlink()


def peers():
    # Capture executable names only. Timing contaminated by other jobs
    # remains in the report and is never used to claim speedup.
    lines = subprocess.check_output(["ps", "-axo", "pid,comm"], text=True).splitlines()
    return [s.split()[0] for s in lines if Path(s.split()[-1]).name.lower() in ("blender", "production")]


def worker(a, graph):
    if not run.parent_has_lease():
        raise RuntimeError("paired worker requires the film lease")
    row = graph["layers"][a.layer]
    if not row["enabled"]:
        raise ValueError("disabled view layer")
    capture = a.out / "capture" / str(a.layer)
    if not a.reuse:
        # Capture size depends on the scene. Check again before each
        # dispatch with the actual resolution and Cryptomatte depth.
        if shutil.disk_usage(a.out).free < 900 * 2**20:
            raise RuntimeError("scratch space changed while waiting for the lease")
        capture.mkdir(parents=True)
        job = {"height": a.height, "out": str(capture), "view_layer": row["name"], "instances": True}
        other = peers()
        start = time.perf_counter()
        run.blender(a.source, run.PROD / "capture.py", json.dumps(job), capture / "capture.log", True)
        wall = time.perf_counter() - start
        stats = [json.loads(line[7:]) for line in (capture/"capture.log").read_text(errors="replace").splitlines()
                 if line.startswith("RESULT ")]
        (capture / "capture-time.json").write_text(json.dumps({
            "seconds": wall, "other_render_pids": other, "export": stats[-1],
            "source_sha256": graph["source_sha256"], "job": job
        }, indent=2))
    timing = json.loads((capture / "capture-time.json").read_text())
    spec = json.loads((capture / "scene.json").read_text())
    if (timing["source_sha256"], spec["view_layer"], spec["frame"], spec["height"]) != (
        graph["source_sha256"], row["name"], graph["frame"], a.height
    ):
        raise ValueError("wrong layer capture")
    if a.capture_only:
        return
    for seed in a.seeds:
        size = (26 + 3*spec["crypto_depth"]) * spec["width"] * spec["height"] * 12
        if shutil.disk_usage(a.out).free < size + 300 * 2**20:
            raise RuntimeError("not enough space for another raw film")
        dest = a.out / f"{a.tag}-{seed}" / str(a.layer)
        dest.mkdir(parents=True)
        other = peers()
        binary = digest(run.BINARY)
        start = time.perf_counter()
        run.render(capture, a.spp, seed)
        elapsed = time.perf_counter() - start
        if binary != digest(run.BINARY):
            raise RuntimeError("renderer changed during tracing")
        for filename in ("layer.nbf", "metal.log"):
            (capture / filename).rename(dest / filename)
        if (capture / "catcher.npz").exists():
            for filename in ("catcher.npz", "catcher.log"):
                (capture / filename).rename(dest / filename)
        for filename in ("scene.json", "audit.json"):
            shutil.copyfile(capture / filename, dest / filename)
        for path in capture.glob("deform*.npy"):
            shutil.copyfile(path, dest / path.name)
        record = dict(capture=timing, trace_seconds=elapsed, other_render_pids=other,
                      renderer_sha256=binary, seed=seed, spp=a.spp)
        (dest / "time.json").write_text(json.dumps(record, indent=2))
        print(row["name"], seed, elapsed, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs=2, default=[42, 83])
    p.add_argument("--tag", default="neo")
    p.add_argument("--layer", type=int)
    p.add_argument("--capture-only", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--archive", action="store_true", help="verify and gzip each newly rendered film outside timing")
    p.add_argument("--discard-geometry", action="store_true", help="release this run's scratch after checking both films")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.discard_geometry and (a.reuse or a.capture_only or a.assemble):
        p.error("can only discard a freshly rendered capture")
    graph = json.loads(a.graph.read_text())
    if digest(a.source) != graph["source_sha256"] or a.seeds[0] == a.seeds[1] or a.spp < 1:
        raise ValueError("source or sampling mismatch")
    if a.worker:
        return worker(a, graph)
    a.out.mkdir(parents=True, exist_ok=True)
    ids = [i for i, row in enumerate(graph["layers"]) if row["enabled"]]
    if a.assemble:
        if not run.parent_has_lease():
            return run.checked([sys.executable, *sys.argv], a.out / f"{a.tag}-assembly.log", True)
        all_times = {}
        for seed in a.seeds:
            folder = a.out / f"{a.tag}-{seed}"
            layers = [folder / str(i) for i in ids]
            records = [json.loads((d / "time.json").read_text()) for d in layers]
            for record in records:
                if (record["seed"], record["spp"], record["capture"]["source_sha256"]) != (
                        seed, a.spp, graph["source_sha256"]):
                    raise RuntimeError("unmatched run")
            (folder / "graph.json").write_text(json.dumps(graph, indent=2))
            start = time.perf_counter()
            report = run.assemble(folder, graph, layers)
            if any(r["spp"] != a.spp for r in report["enabled"]):
                raise RuntimeError("wrong film sample count")
            all_times[seed] = dict(layers=records, assembly_seconds=time.perf_counter() - start)
        (a.out / f"{a.tag}-timings.json").write_text(json.dumps(all_times, indent=2))
        return
    for i in ids if a.layer is None else [a.layer]:
        if shutil.disk_usage(a.out).free < 750 * 2**20:
            raise RuntimeError("insufficient free scratch space")
        print("Queued", i, flush=True)
        cmd = [sys.executable, *sys.argv, "--layer", str(i), "--worker"]
        run.checked(cmd, a.out / f"{a.tag}-{i}.log", lease=True)
        if not a.capture_only:
            for seed in a.seeds:
                d = a.out / f"{a.tag}-{seed}" / str(i)
                if a.archive:
                    archive(d)
                if develop(d)[2]["spp"] != a.spp:
                    raise RuntimeError("invalid sample count")
            if a.discard_geometry:
                run.discard_geometry(a.out / "capture" / str(i))
        print("Verified", i, flush=True)


if __name__ == "__main__":
    main()
