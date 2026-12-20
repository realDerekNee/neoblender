"""First request on idle Blender hosts, with no .blend or renderer state loaded.

Run under the shared queue. One invocation measures one first open. Inputs
always arrive after the clock starts. Optionally the empty renderer loads a
shipped pack alongside Blender. The host never waits for a Metal ready signal.
The scratch directory cannot contain a generation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from pack import valid_bundle_hits
from pool import Hosts, Job, chart_threads
from resident import SCENE_FILES, driver, request


def stage(hosts, keys, src):
    # Stop inside each fresh host immediately after open_mainfile. In particular
    # the world worker cannot start rendering while the other hosts are loading.
    for key in keys:
        proc = hosts.processes[key]
        proc.stdin.write(json.dumps(dict(open_only=True, src=str(src))) + "\n")
        proc.stdin.flush()
    for key in keys:
        for line in hosts.processes[key].stdout:
            if line.strip() == "NB_ARMED":
                break
        else:
            raise RuntimeError("could not prepare idle host for first render")


def read_open(log, start, barrier=False, request_ns=None):
    records = [json.loads(x[8:]) for x in log.read_text().splitlines() if x.startswith("NB_OPEN ")]
    if len(records) != 1:
        raise ValueError("need exactly one open in each host")
    m = records[0]
    earliest = request_ns if barrier else start
    if (m["sequence"] != 1 or m["start"] != start or bool(m.get("staged")) != barrier
            or not earliest <= m["opening"] <= m["opened"] or (barrier and m["opened"] > start)):
        raise ValueError("host reused or file outside the requested timing interval")
    return m


def geometry_digest(folder, first, count):
    """Hash the logical byte order after timing, as if one host had exported it."""
    h = hashlib.sha256()
    with (folder / "geometry.bin").open("rb") as f, (folder / "collection.raw").open("rb") as group:
        if group.seek(0, 2) != count * 96 or f.seek(0, 2) < first * 96 or min(first, count) < 0:
            raise ValueError("invalid parallel geometry range")
        group.seek(0)
        f.seek(0)
        left = first * 96
        while left:
            data = f.read(min(left, 1 << 20))
            if not data:
                raise ValueError("truncated mesh")
            h.update(data)
            left -= len(data)
        for stream in (group, f):
            while chunk := stream.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()


def static_digest(folder, spec):
    """Hash the logical concatenation without constructing a second whole mesh."""
    first, count = spec["collection_range"]
    slots = {key: (start, n) for key, start, n in spec["static_blocks"]}
    if len(slots) != len(spec["static_blocks"]):
        raise ValueError("duplicate static slot")
    digest = hashlib.sha256()
    position = 0
    with ((folder/"geometry.bin").open("rb") as main, (folder/"static.raw").open("rb") as static,
          (folder/"collection.raw").open("rb") as group):
        for index, (_, n, *_) in enumerate(spec["blocks"]):
            if first <= position < first + count:
                source = group
                if position+n > first+count:
                    raise ValueError("partial collection slot")
            elif index in slots:
                start, expected = slots.pop(index)
                if n != expected or start < 0:
                    raise ValueError("inconsistent static slot")
                source = static
                source.seek(start*96)
            else:
                source = main
            left = n*96
            while left:
                buf = source.read(min(1<<20, left))
                if not buf:
                    raise ValueError("truncated mesh range")
                digest.update(buf)
                left -= len(buf)
            position += n
        if slots or group.read(1) or main.read(1) or position != spec["triangles"]:
            raise ValueError("unconsumed geometry")
    return digest.hexdigest()


def digest(folder):
    # Validation runs after both images have been written.
    result = {}
    for pattern in ("*.bin", "world.hdr", "tiles*.tga", "mip*.tga", "*.png"):
        for path in sorted(folder.glob(pattern)):
            if path.name == "geometry.bin" and (folder / "collection.raw").exists():
                spec = json.loads((folder / "scene.json").read_text())
                result[path.name] = (static_digest(folder, spec) if "static_blocks" in spec
                                     else geometry_digest(folder, *spec["collection_range"]))
                continue
            h = hashlib.sha256()
            with path.open("rb") as f:
                for buf in iter(lambda: f.read(1 << 20), b""):
                    h.update(buf)
            result[path.name] = h.hexdigest()
    return result


def measure(args, *, launched_ns=None):
    cycles = args.engine == "cycles"
    if not cycles and (not args.still_only or not args.pipeline_pack or args.shader_cache):
        raise ValueError("supply a read-only pipeline pack and --still-only")
    if cycles and (args.install_on_start or args.shader_cache or args.pipeline_pack or args.still_only or args.world_worker
                   or args.material_workers or args.camera_only_bakes or args.overlap_geometry or args.share_source or args.parallel_open or args.scene_only or args.subdivision_host or args.isolate_subdivision or args.worker_plan or args.page_route is not None
                   or args.split_collection
                   or args.early_bvh or args.bulk_mesh or args.shared_upload or args.short_pacing
                   or args.render_graph_only or args.group_bands or args.fine_bands or args.bounded_bands or args.static_mesh or args.stream_mesh
                   or args.residual or args.preview_pages or args.native_stream or args.defer_full or args.keep_charts or args.parallel_bands):
        raise ValueError("Cycles uses its own renderer")
    if getattr(args, "texture_detail", False) and (not args.source_colors or args.residual):
        raise ValueError("display detail requires direct texture input and no second display filter")
    if args.source_colors and (cycles or not args.stream_mesh or not args.install_on_start
                               or args.worker_plan or args.split_collection or args.material_workers):
        raise ValueError("source colors require a single fresh streamed graph with ordinary chart workers")
    if args.native_source and (cycles or args.parallel_open or args.barrier):
        raise ValueError("native input requires an unarmed first-open request")
    if args.stack_preview and (cycles or not args.worker_plan or not args.stream_mesh
                               or not args.preview_pages or args.keep_charts):
        raise ValueError("stacking requires a planned CPU preview with explicit page sizes")
    if args.background_refine and (cycles or not args.worker_plan or not args.stream_mesh or args.defer_full):
        raise ValueError("background refinement needs immediate streamed worker upgrades")
    if args.scene in ("spring", "junk-shop") and not cycles:
        raise ValueError("use instanced_preview.py for captures over the flat triangle budget")
    driver.setup(args)
    extended = False
    if args.pipeline_pack:
        manifest = args.pipeline_pack / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text()).get("extended") is True:
            from launch import check_pack
            check_pack(args.pipeline_pack)
            extended = True
    os.environ.pop("NB_FIRST_FRAME_STAGE_ATTRIBUTES", None)
    if args.stage_attributes:
        if cycles or not args.stream_mesh or not args.shared_upload:
            raise ValueError("early UV upload requires a shared native Metal stream")
        os.environ["NB_FIRST_FRAME_STAGE_ATTRIBUTES"] = "1"
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    tag = "cycles" if cycles else "first"
    with tempfile.TemporaryDirectory(dir=dest) as tmp, Hosts() as hosts:
        begin = time.time_ns()
        renderer = None
        if args.install_on_start:
            # A fresh, single-use renderer. Both variants load without any
            # hint, scene ID, previous frame, texture or camera information.
            payload = json.dumps(dict(install_on_start=True, request_ns=begin))
            renderer = hosts.enter_context(subprocess.Popen(
                [driver.BINARY, payload], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True))
            hosts.callback(Hosts.stop, renderer)
        workers = 2 if cycles else args.chart_workers
        keys, launched = hosts.prepare(args.scene, chart_threads(workers, args.world_worker), cycles=cycles,
                                       workers=workers, world=args.world_worker, split=bool(args.split_collection),
                                       subdivision=args.subdivision_host)
        ready = time.time_ns()
        if launched_ns is not None and (args.barrier or cycles or not 0 < launched_ns <= begin):
            raise ValueError("invalid installed cold-start clock")
        assert launched
        start = request_ns = time.time_ns()
        src, folder, job = request(Path(tmp), dict(name=args.scene, height=args.height, seed=42, tag=tag,
                                   spp=4 if cycles else args.spp, early_materials=not cycles), first_open=True)
        folder.mkdir()
        job.update(blender_pool=True, engine=args.engine, host_start=False, cache_hit=False,
                   scene_resident=False, still_only=args.still_only, pipeline_pack=not cycles,
                   archive=False, short_pacing=args.short_pacing, shared_upload=args.shared_upload,
                   early_bvh=args.early_bvh, group_bands=args.group_bands, fine_bands=args.fine_bands, bounded_bands=args.bounded_bands)
        job["bulk_mesh"] = args.bulk_mesh and not cycles
        job["render_graph_only"] = args.render_graph_only and not cycles
        job["barrier"] = args.barrier
        if renderer is not None:
            job.update(install_on_start=True, device_launch_ns=begin, device_pid=renderer.pid)
        if not cycles:
            if extended:
                job["extended_pack"] = True
            if args.stage_attributes:
                job["stage_attributes"] = True
            if args.parallel_bands:
                job["parallel_bands"] = args.parallel_bands
            if args.page_route is not None:
                from chart_stream import validate_route
                validate_route(args.page_route, args.preview_pages, workers - int(bool(args.world_worker)))
                job["page_route"] = args.page_route
            job["chart_workers"] = workers
            job["world_worker"] = args.world_worker
            job["material_workers"] = args.material_workers
            job["camera_only_bakes"] = args.camera_only_bakes
            if args.source_colors:
                job["source_colors"] = True
                if getattr(args, "texture_detail", False):
                    job["texture_detail"] = True
            if args.stream_mesh and not args.overlap_geometry:
                raise ValueError("streaming requires --overlap-geometry")
            if (args.residual or args.defer_full or args.keep_charts) and not args.stream_mesh:
                raise ValueError("residual and deferred full charts require streamed geometry")
            if args.preview_pages:
                if not args.stream_mesh:
                    raise ValueError("preview pages require a streamed render")
                job["preview_pages"] = args.preview_pages
            if args.native_stream and (not args.stream_mesh or args.split_collection):
                raise ValueError("native streaming requires a single unsplit stream")
            job.update(stream_mesh=args.stream_mesh, keep_charts=args.keep_charts, native_stream=args.native_stream, residual=args.residual, defer_full=args.defer_full)
            job["overlap_geometry"] = args.overlap_geometry
            if args.static_mesh:
                if not args.split_collection:
                    raise ValueError("static mesh reading requires a split collection")
                job["static_mesh"] = True
            if args.split_collection:
                if not args.material_workers or not args.overlap_geometry or args.scene != "monster":
                    raise ValueError("split mesh requires Monster, local material workers and geometry overlap")
                job["split_collection"] = args.split_collection
            if args.worker_plan:
                if args.scene != "classroom" or not args.native_stream or not args.render_graph_only:
                    raise ValueError("worker planning requires full classroom readers")
                job["worker_plan"] = True
                if args.stack_preview:
                    job["stack_preview"] = True
                if args.background_refine:
                    job["background_refine"] = True
            if args.isolate_subdivision:
                if not args.subdivision_host:
                    raise ValueError("isolated subdivision needs serial mesh workers")
                job["isolate_subdivision"] = True
            if args.subdivision_host:
                if args.scene != "classroom" or not args.native_stream or not args.render_graph_only:
                    raise ValueError("parallel subdivision requires the unsplit native classroom stream")
                job["subdivision_host"] = args.subdivision_host
            if args.scene_only:
                if not (args.share_source and args.split_collection and args.static_mesh) or args.parallel_open:
                    raise ValueError("scene-only loading needs a single shared split input")
                # A press always operates on Blender's actual open Main.
                job["scene_only"] = not args.barrier
            if args.parallel_open and not (args.share_source and args.split_collection):
                raise ValueError("parallel open requires shared input and split workers")
            if args.native_source and not args.share_source:
                from shared_blend import expand_zstd, large_zstd
                if large_zstd(src):
                    if args.material_workers or args.subdivision_host:
                        raise ValueError("relocated images require full readers")
                    expanded = Path(tmp) / src.name
                    job["native_source"] = True
                    job["image_source"] = str(src)
                    job["zstd_input"] = expand_zstd(src, expanded, request_ns)
                    src = expanded
            if args.share_source:
                if not args.material_workers or args.scene != "monster":
                    raise ValueError("shared gzip input requires local Monster material workers")
                from shared_blend import expand_native, expand_once
                expanded = Path(tmp) / src.name
                if args.parallel_open and not args.barrier:
                    # The primary reads the original file while the auxiliary
                    # copy is being prepared. The button benchmark still arms
                    # the original R7 path synchronously before the barrier.
                    job["parallel_open"] = True
                else:
                    if args.native_source:
                        job["native_source"] = True
                    expand = expand_native if args.native_source else expand_once
                    job["shared_input"] = expand(src, expanded, request_ns)
                    src = expanded
            if args.overlap_geometry and not (args.bulk_mesh and args.early_bvh):
                raise ValueError("geometry overlap requires --bulk-mesh and --early-bvh")
            if args.material_workers and (args.world_worker or not args.render_graph_only):
                raise ValueError("material workers need a single full render host and inline world")
        if args.barrier:
            # Never charge material extraction to the excluded idle interval.
            stage(hosts, keys[:1] if args.material_workers else keys, src)
            start = time.time_ns()
        logs = []
        if cycles:
            log = folder / "cycles.log"
            with Job(hosts.processes[keys[0]], src, start, job, False) as host, log.open("w") as f:
                for line in host.stdout:
                    f.write(line)
            result, _ = driver.inspect_log(log, host.returncode)
            logs.append(log)
            if not result["device"] or not result["denoise"] or result["seeds"] != [42]:
                raise ValueError("unexpected Cycles path")
        else:
            try:
                captured, result = hosts.capture(src, folder, job, start, args.mip, renderer=renderer)
            except Exception:
                # A worker may exit before PREVIEW. Preserve its output before
                # TemporaryDirectory releases the scratch scene. Never replay.
                for log_path in folder.glob("*.log"):
                    try:
                        shutil.copyfile(log_path, dest / log_path.name)
                    except OSError:
                        pass
                raise
            if (job["host_start"] or result["device"] != "metal"
                    or not valid_bundle_hits(result["first_stages"], bool(renderer), extended)):
                raise ValueError("expected a first render with a shipped binary")
            logs = [folder / "capture.log"] + [folder / f"first-charts{i}.log" for i in range(job["chart_workers"])]
            if args.subdivision_host:
                logs.extend(folder / f"subdivision{i}.log" for i in range(args.subdivision_host))
            if args.split_collection:
                logs.append(folder / "collection.log")
            driver.record(folder / "first-capture.json", captured, job)
        opened = [read_open(p, start, args.barrier and not (i and args.material_workers), request_ns)
                  for i, p in enumerate(logs)]
        if len({x["pid"] for x in opened}) != len(keys):
            raise ValueError("missing host")
        stamp = opened[0]
        if args.barrier:
            result["first_command_ms"] = result["file_to_png_ms"]
            result["file_to_png_ms"] += (start-request_ns)/1e6
            if result.get("refinement"):
                result["refinement"]["file_to_full_ms"] += (start-request_ns)/1e6
        if launched_ns is not None:
            result.update(launch_ns=launched_ns, host_begin_ns=begin,
                          process_to_png_ms=(request_ns-launched_ns)/1e6 + result["file_to_png_ms"],
                          process_to_full_ms=(request_ns-launched_ns)/1e6 + result["refinement"]["file_to_full_ms"])
        result["request_ns"] = request_ns
        result.update(hosts=opened, prepared_ns=ready, startup_ms=(ready-begin)/1e6,
                      file_open_ms=(stamp["opened"]-stamp["opening"])/1e6,
                      after_open_ms=result["file_to_png_ms"]-(stamp["opened"]-request_ns)/1e6,
                      sha256=digest(folder))
        driver.record(folder / (tag+".json"), result, job)
        for file in folder.iterdir():
            if file.suffix in (".log", ".png", ".json"):
                shutil.copyfile(file, dest/file.name)
        print("MEASURED", args.scene, args.engine, *(round(result[k], 2) for k in
              ("startup_ms", "file_open_ms", "after_open_ms", "file_to_png_ms")), flush=True)


def main(*, launched_ns=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=SCENE_FILES)
    p.add_argument("engine", choices=("neo", "cycles"))
    p.add_argument("dest", type=Path)
    p.add_argument("--height", type=int, choices=(180, 360), default=360,
                   help="use 180 only for the separate native edit-resolution diagnostic")
    p.add_argument("--spp", type=int, default=9)
    p.add_argument("--mip", type=int, choices=driver.MIP_SIZES, default=192)
    p.add_argument("--page-route", type=lambda s: [int(v) for v in s.split(",")],
                   help="optional worker index for each predicted and final texture page")
    p.add_argument("--chart-workers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--world-worker", type=int, default=0, choices=range(1, 12),
                   help="reserve the last worker for panorama generation, with this many threads")
    p.add_argument("--bulk-mesh", action="store_true")
    p.add_argument("--stage-attributes", action="store_true",
                   help="pack immutable UVs while waiting for charts and parallelize scene bounds")
    p.add_argument("--overlap-geometry", action="store_true",
                   help="upload positions and submit the opaque BVH before the preview chart barrier")
    p.add_argument("--material-workers", action="store_true", help="UV workers read local materials only")
    p.add_argument("--worker-plan", action="store_true", help="predict UV pages on the first chart host")
    p.add_argument("--subdivision-host", type=int, nargs="?", choices=[1, 2], default=0, const=1, help="isolate render subdivision on a serial graph")
    p.add_argument("--isolate-subdivision", action="store_true", help="only evaluate the assigned meshes on each auxiliary graph")
    p.add_argument("--scene-only", action="store_true", help="read one local scene on the empty main host")
    p.add_argument("--parallel-open", action="store_true", help="open the original on the main host during auxiliary expansion")
    p.add_argument("--share-source", action="store_true", help="expand a self-contained gzip .blend once per request")
    p.add_argument("--native-source", action="store_true", help="share bounded native expansion for gzip or large Zstandard projects")
    p.add_argument("--static-mesh", action="store_true", help="read independent geometry on the mesh host")
    p.add_argument("--split-collection", help="evaluate a static mesh collection in an independent reader")
    p.add_argument("--texture-detail", action="store_true", help="bounded display detail recovery after denoising")
    p.add_argument("--source-colors", action="store_true", help="read eligible direct RGB textures at native resolution")
    p.add_argument("--camera-only-bakes", action="store_true", help="omit light sampling tables in unlit charts")
    p.add_argument("--render-graph-only", action="store_true")
    p.add_argument("--install-on-start", action="store_true", help="load both still pipelines beside startup, before any file is known")
    p.add_argument("--stack-preview", action="store_true",
                   help="bake compatible predicted pages in one CPU render")
    p.add_argument("--background-refine", action="store_true",
                   help="lower the priority of these single-use CPU hosts after preview delivery")
    p.add_argument("--barrier", action="store_true", help="pause all hosts after file open until first render")
    driver.shader_options(p)
    measure(p.parse_args(), launched_ns=launched_ns)


if __name__ == "__main__":
    main()
