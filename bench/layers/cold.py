"""Time an entire cold .blend-to-multilayer-EXR frame under one GPU ticket.

Start at process launch, before opening the file, end after composition and
save. Include graph inspection, any worker synchronization and teardown.
Exclude the queue and subsequent comparisons. No reusable on-disk input.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from compact_film import compact
import paired
import run


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def share_inputs(source, dest):
    """Link immutable unlit data only. Each film and each volume file is independent."""
    patterns = ("geometry.bin", "overlay.bin", "instances.bin", "curves.bin", "attr*.rgba",
                "attr*.bin", "node*.rgba", "tiles*.tga", "camera.hdr", "world.hdr", "audit.json")
    for pattern in patterns:
        for path in source.glob(pattern):
            if path.name in ("geometry.bin", "instances.bin") and not path.is_symlink() and path.is_fifo():
                # The Blender worker creates one private input pipe per member.
                if (dest / path.name).is_symlink() or not (dest / path.name).is_fifo():
                    raise ValueError("unpaired mesh stream")
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError("unexpected export page")
            os.link(path, dest / path.name)


def product_limits(source):
    """Apply just the R6 product choices, preserving exported project settings elsewhere."""
    diffuse, _, transmission = source["bounces"]
    return dict(source, bounces=[diffuse, 8, transmission], blur=0., clamp=[0., 0.])


def capture(args, folder, start, binary, peers):
    cmd = [run.BLENDER, "-b", "--factory-startup", "-Y", "-t", "4", "--python-exit-code", "2",
           args.source, "-P", run.PROD / "resident_layers.py", "--",
           json.dumps(dict(out=str(folder), height=args.height, share=not args.isolated,
                           share_holdouts=args.share_holdouts, pipe_geometry=args.compact,
                           bulk_mesh=args.bulk_mesh, parallel_charts=args.parallel_charts,
                           direct_mesh=args.direct_mesh))]
    env = dict(os.environ, NB_BENCH_LAUNCH_NS=str(time.time_ns()), NB_PACK_IMAGES="1",
               NB_COMPRESS_GEOMETRY="1", NB_MATERIAL_NODES="1")
    env.pop("PYTHONPATH", None)
    records, futures = {}, []
    origin = start
    stats = None
    with (folder / "capture.log").open("x") as log, ThreadPoolExecutor(max_workers=1) as pool:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", env=env) as proc:
            try:
                for line in proc.stdout:
                    log.write(line)
                    if line.startswith("RESULT "):
                        stats = json.loads(line[7:])
                    if not line.startswith("NB_LAYER_BATCH "):
                        continue
                    log.flush()
                    batch = json.loads(line.split(" ", 1)[1])
                    graph = json.loads((folder / "graph.json").read_text())
                    root = folder / str(batch[0])
                    if not stats:
                        raise ValueError("missing batch timing")
                    for i in batch:
                        d = folder / str(i)
                        if i in records or not graph["layers"][i]["enabled"]:
                            raise ValueError("invalid view index")
                        if i != batch[0]:
                            share_inputs(root, d)
                        spec = json.loads((d / "scene.json").read_text())
                        source_limits = spec["limits"]
                        if args.r6_product:
                            spec["limits"] = product_limits(source_limits)
                            save(d / "scene.json", spec)
                        name = graph["layers"][i]["name"]
                        if (spec["view_layer"], spec["frame"], spec["height"]) != (name, graph["frame"], args.height):
                            raise ValueError("exported another layer, frame or size")
                        job = dict(height=args.height, view_layer=name, instances=True, out=str(d))
                        other = [p for p in paired.peers() if p != str(proc.pid)]
                        elapsed = time.perf_counter() - origin
                        receipt = dict(seconds=elapsed, other_render_pids=peers if i == batch[0] else other,
                                       source_sha256=graph["source_sha256"], job=job, batch=batch,
                                       export=stats if i == batch[0] else None,
                                       project_limits=source_limits, effective_limits=spec["limits"],
                                       total_bounces=spec["bounces"], transparent_bounces=spec.get("transparent_bounces"),
                                       volume_bounces=spec.get("volume_bounces"))
                        print("Captured", name, round(elapsed, 3), flush=True)
                        t = time.perf_counter()
                        stream = args.compact and not any(row["flags"] & 4 for row in spec["layer_blocks"])
                        archive_tail = 0.
                        if stream:
                            archive_tail = compact(d, lambda: run.render(d, args.spp, args.seed))
                        else:
                            run.render(d, args.spp, args.seed)
                        trace = time.perf_counter() - t
                        if binary != paired.digest(run.BINARY):
                            raise RuntimeError("renderer changed during cold frame")
                        records[i] = dict(capture=receipt, trace_seconds=trace, other_render_pids=other,
                                          renderer_sha256=binary, seed=args.seed, spp=args.spp,
                                          streamed_film=stream, archive_tail_seconds=archive_tail)
                        save(d / "time.json", records[i])
                        print("Rendered", name, round(trace, 3), flush=True)
                        # Bound active scratch. Accounting includes any overlap with compression.
                        if args.compact and not stream:
                            futures.append(pool.submit(paired.archive, d))
                        origin = time.perf_counter()
                    for i in batch:
                        run.discard_geometry(folder / str(i))
                    stats = None
                    proc.stdin.write("NEXT\n")
                    proc.stdin.flush()
            finally:
                if proc.poll() is None:
                    proc.stdin.close()
                    if sys.exc_info()[0] is not None:
                        proc.terminate()
            if proc.wait() or not records:
                raise RuntimeError(f"Blender capture failed, see {log.name}")
        for future in futures:
            future.result()
    pages = folder / "pages"
    for path in pages.iterdir():
        if not path.name.isdecimal():
            raise ValueError("unexpected page")
        path.unlink()
    pages.rmdir()
    return graph, records


def run_frame(a):
    folder = a.out.resolve()
    a.source = a.source.resolve(strict=True)
    if not run.parent_has_lease():
        raise RuntimeError("missing shared GPU lease")
    folder.mkdir(parents=True, exist_ok=False)
    peers = paired.peers()
    if a.cycles:
        job = dict(out=str(folder), height=a.height, spp=a.spp, seed=a.seed, metal=True)
        start = time.perf_counter()
        run.blender(a.source, run.HERE / "reference.py", json.dumps(job), folder / "cycles.log", True, debug_cycles=True)
        wall = time.perf_counter() - start
        meta = json.loads((folder / "reference.json").read_text())
        if not meta["metal_devices"] or (meta["seed"], meta["samples"]) != (a.seed, a.spp):
            raise ValueError("Cycles settings mismatch")
        meta.update(cold_seconds=wall, other_render_pids=peers)
        save(folder / "reference.json", meta)
    else:
        binary = paired.digest(run.BINARY)
        start = time.perf_counter()
        graph, records = capture(a, folder, start, binary, peers)
        ids = [i for i, data in enumerate(graph["layers"]) if data["enabled"]]
        if set(records) != set(ids):
            raise ValueError("incomplete frame")
        begin = time.perf_counter()
        report = run.assemble(folder, graph, [folder / str(i) for i in ids], a.all_passes)
        end = time.perf_counter()
        if any(row["spp"] != a.spp for row in report["enabled"]):
            raise RuntimeError("wrong sample count")
        wall = end - start
        save(folder / "cold.json", dict(layers=[records[i] for i in ids], assembly_seconds=end-begin,
                                        cold_seconds=wall, compact=a.compact, isolated=a.isolated,
                                        share_holdouts=a.share_holdouts, bulk_mesh=a.bulk_mesh, parallel_charts=a.parallel_charts,
                                        direct_mesh=a.direct_mesh, output=report["seconds"],
                                        transport="r6-product" if a.r6_product else "project",
                                        other_render_pids=peers, engine="Neo", seed=a.seed, spp=a.spp))
    print("COLD", a.seed, a.spp, wall, flush=True)
    return wall


def plan_samples(plan, seconds):
    if set(plan) != {"estimated_setup", "estimated_per_spp"}:
        raise ValueError("invalid timing plan")
    overhead, cost = plan["estimated_setup"], plan["estimated_per_spp"]
    if not (0 <= overhead < 86400 and 0 < cost < 86400):
        raise ValueError("invalid calibration")
    return max(1, min(512, round((seconds - overhead)/cost)))


def run_trial(a):
    """Optional back-to-back timing under one lease. No state shared between engines."""
    plan_path = a.out.with_name(a.out.name + ".pair.json")
    if a.cycles or not plan_path.exists():
        run_frame(a)
        return
    if a.out.name != f"neo-{a.seed}" or a.spp != 16:
        raise ValueError("paired timing requires an explicitly named Neo 16 spp trial")
    plan = json.loads(plan_path.read_text())
    for feature in ("bulk_mesh", "parallel_charts"):
        if feature in plan:
            if type(plan[feature]) is not bool:
                raise ValueError(f"{feature} in pair plan must be a boolean")
            setattr(a, feature, plan.pop(feature))
    plan_samples(plan, 1)
    baseline = a.out.with_name(f"cycles-{a.seed}")
    if baseline.exists():
        raise FileExistsError(baseline)
    seconds = run_frame(a)
    samples = plan_samples(plan, seconds)
    deferred = seconds > 300
    save(a.out / "plan.json", dict(**plan, seconds=seconds, samples=samples, deferred=deferred))
    if deferred:
        print("DEFER CYCLES", a.seed, samples, flush=True)
        return
    # The next renderer launches immediately without comparison, ref image
    # access, or any round trip through the person running the benchmark.
    other = argparse.Namespace(**vars(a))
    other.cycles, other.out, other.spp = True, baseline, samples
    run_frame(other)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cycles", action="store_true")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--compact", action="store_true", help="compress finished films concurrently, inside timing")
    p.add_argument("--bulk-mesh", action="store_true", help="use first-frame indexed expansion (up to 6M base triangles)")
    p.add_argument("--direct-mesh", action="store_true", help="patch bulk mesh in place and pipe placements")
    p.add_argument("--parallel-charts", action="store_true", help="two first-frame CPU material hosts")
    p.add_argument("--r6-product", action="store_true", help="Neo unclamped, no glossy filter, eight glossy events")
    p.add_argument("--isolated", action="store_true", help="evaluate each render layer independently")
    p.add_argument("--share-holdouts", action="store_true", help="try same-frame holdout subset export")
    p.add_argument("--all-passes", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.spp < 1 or a.height < 1 or a.out.exists():
        p.error("use a new output path and positive height and samples")
    if a.direct_mesh and (a.cycles or not a.compact or not a.bulk_mesh):
        p.error("--direct-mesh requires a compact native bulk export")
    if a.worker:
        return run_trial(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.call([run.HERE / "lock.sh", sys.executable, "-u", *sys.argv, "--worker"])


if __name__ == "__main__":
    sys.exit(main())
