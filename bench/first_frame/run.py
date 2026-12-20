"""Run from the worktree root under the shared gpu-lock.sh lease."""
import argparse
from contextlib import ExitStack, nullcontext, suppress
import json
import os
import queue
import threading
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import cache

MIP_SIZES = (48, 96, 128, 144, 160, 192, 224, 256)
BINARY = "target/release/examples/production"
PROD = Path("bench/production")
sys.path.insert(0, str(PROD.resolve()))
from run import BLENDER, SCENES


def split_tiles(folder, side, count):
    def split(index):
        with Image.open(folder / f"tiles{index}.tga") as atlas:
            assert atlas.width == atlas.height == 384 * side
            for k in range(min(side * side, count - index * side * side)):
                x, y = k % side * 384, (side - 1 - k // side) * 384
                atlas.crop((x, y, x + 384, y + 384)).save(
                    folder / f"map{index * side * side + k}.png", compress_level=1
                )

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(split, range((count + side * side - 1) // (side * side))))


def metric_totals(output):
    stages = {}
    for line in output.splitlines():
        if line.startswith("NB_STAGE "):
            _, k, v = line.split()
            stages[k] = stages.get(k, 0.) + float(v)
    return stages


def inspect_log(log, rc):
    output = log.read_text()
    if rc or any(s in output for s in ("ErrorHang", "InnocentVictim", "Metal retry", "ErrorTimeout", "ImpactingInteractivity")):
        raise RuntimeError(f"{log}\n{output[-2000:]}")
    rows = [json.loads(line[7:]) for line in output.splitlines() if line.startswith("RESULT ")]
    if len(rows) != 1:
        raise RuntimeError(f"no unique result in {log}\n{output[-1000:]}")
    return rows[0], metric_totals(output)


def blender(src, script, job):
    charts = script == "chart_stream"
    file = Path(__file__).with_name("chart_stream.py") if charts else PROD / (script + ".py")
    # OpenSubdiv on the render graph can evaluate a face-varying UV one
    # float apart across parallel exports. Keep full and live geometry on
    # the same deterministic schedule. The unlit worker remains parallel.
    threads = job["bake_threads"] if charts else (1 if script == "capture" else 5)
    if script == "capture" and job.get("live"):
        threads = 10
    elif script == "capture" and job.get("parallel_geometry") and job["name"] == "monster":
        threads = 6
    marker = "import os,time;os.environ['NB_FILE_OPEN_NS']=str(time.time_ns())"
    return [BLENDER, "-b", "--factory-startup", "-Y", "--disable-depsgraph-on-file-load",
            "-t", str(threads), "--python-exit-code", "2", "--python-expr", marker, str(src), "-P", str(file), "--",
            json.dumps(job)]


def launch(cmd, log, start, interactive=False):
    with log.open("w") as f:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env=dict(os.environ, NB_BENCH_LAUNCH_NS=str(start))) as proc:
            for line in proc.stdout:
                f.write(line)
                if interactive and (line.startswith("LIVE_READY") or line.startswith("EDIT ")):
                    print(line, end="", flush=True)
    return inspect_log(log, proc.returncode)


class Events:
    """Continuously drain mixed Blender logs and forward only protocol records."""

    def __init__(self, proc, log):
        self.inbox = queue.Queue()

        def drain():
            try:
                for line in proc.stdout:
                    log.write(line)
                    if line.startswith(("MIP ", "PAGE ", "PREVIEW ")):
                        self.inbox.put(line)
            finally:
                self.inbox.put(None)
                log.flush()

        self.thread = threading.Thread(target=drain, daemon=True)
        self.thread.start()

    def finish(self, proc):
        # A failed renderer can leave the chart readers waiting for their
        # next page. Close stdin first. Popen.__exit__ alone closes stdout
        # first and can deadlock against the reader thread.
        if proc.stdin is not None:
            with suppress(BrokenPipeError):
                proc.stdin.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.thread.join()

    def receive(self, event):
        line = self.inbox.get(timeout=120)
        if line is None or not line.startswith(event + " "):
            raise RuntimeError(f"missing or unexpected {event} message")
        return json.loads(line[len(event)+1:])


class ChartWorkers:
    """Independent CPU workers. Original page numbers determine filenames."""

    def __init__(self, stack, folder, job, src, env, open_job=None):
        self.workers = []
        self.route = job.get("page_route", [])
        self.next_page = 0
        self.next_hint = 0
        self.widths = job.get("preview_pages", [])
        self.events = []
        self.pages = []
        self.upgrading = False
        self.page_workers = job["chart_workers"] - int(bool(job.get("world_worker")))
        if self.page_workers < 1:
            raise ValueError("need at least one UV worker")
        progressive = bool(job.get("mip_size"))
        for slot in range(job["chart_workers"]):
            log = folder / (job["tag"] + f"-charts{slot}.log")
            output = stack.enter_context(log.open("w"))
            chart = dict(job, chart_slot=slot)
            if slot == self.page_workers:
                chart["bake_threads"] = job["world_worker"]
            proc = stack.enter_context(open_job(chart) if open_job else subprocess.Popen(
                blender(src, "chart_stream", chart),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE if progressive else output,
                stderr=subprocess.STDOUT, text=True, env=env))
            if progressive:
                self.events.append(Events(proc, output))
                stack.callback(self.events[-1].finish, proc)
            self.workers.append((proc, log))

    def owner(self, page):
        from chart_stream import owner
        return owner(page, self.page_workers, getattr(self, "route", ()))

    def hint(self, line):
        data = json.loads(line)
        if not self.events or not data.get("hint") or data["page"] != self.next_hint or self.next_page:
            raise ValueError("late or out-of-order chart hint")
        proc, _ = self.workers[self.owner(self.next_hint)]
        self.next_hint += 1
        proc.stdin.write(line)
        proc.stdin.flush()

    def submit(self, line):
        if json.loads(line)["page"] != self.next_page:
            raise ValueError("missing or duplicate chart page")
        if self.events:
            self.pages.append(line)
        proc, _ = self.workers[self.owner(self.next_page)]
        self.next_page += 1
        proc.stdin.write(line)
        proc.stdin.flush()

    def preview(self, expected):
        if self.widths and len(self.widths) != len(self.pages):
            raise ValueError("preview widths must match the evaluated page count")
        for proc, _ in self.workers:
            proc.stdin.write("PREVIEW\n")
            proc.stdin.flush()
        return self.combine([log.receive("MIP") for log in self.events], expected)

    def start_full(self):
        if self.upgrading:
            return
        self.upgrading = True
        for page, line in enumerate(self.pages):
            proc = self.workers[self.owner(page)][0]
            proc.stdin.write(line)
            proc.stdin.flush()

    def refine(self, renderer, expected):
        self.start_full()
        for page in range(len(self.pages)):
            got = self.events[self.owner(page)].receive("PAGE")
            if got != page:
                raise ValueError("out-of-order texture upgrade")
            renderer.stdin.write(f"{page}\n")
            renderer.stdin.flush()
        return self.finish(expected)

    def finish(self, expected):
        for proc, _ in self.workers:
            proc.stdin.close()
        for events in self.events:
            events.thread.join()
        return self.combine([inspect_log(log, proc.wait())[0] for proc, log in self.workers], expected)

    @staticmethod
    def combine(rows, expected):
        if sum(r["tiles"] for r in rows) != expected:
            raise ValueError("incomplete material stream")
        first = [r["first_chart_ms"] for r in rows if r["first_chart_ms"] is not None]
        return dict(worker_plan_ms=rows[0].get("worker_plan_ms", 0.), world_worker_ms=rows[-1]["world_worker_ms"], environment=rows[-1]["environment"],
                    tile_render_ms=sum(r["tile_render_ms"] for r in rows),
                    material_ms=sum(r["material_ms"] for r in rows),
                    charts_done_ms=max(r["charts_done_ms"] for r in rows),
                    first_chart_ms=min(first, default=None),
                    early_pages=sum(r.get("early_pages", 0) for r in rows),
                    reused_pages=sum(r.get("reused_pages", 0) for r in rows),
                    worker_bake_ms=[r["material_ms"] for r in rows],
                    page_times=[t for r in rows for t in r.get("page_times", [])])


def predict_glass(src):
    """Cheap speculation only. Never use raw bytes for render settings."""
    with src.open("rb") as f:
        if f.read(7) != b"BLENDER":
            return False
        # Common uncompressed files store material graphs near the end.
        f.seek(max(0, f.seek(0, os.SEEK_END) - (8 << 20)))
        block = f.read(8 << 20)
    return b"ShaderNodeBsdfGlass" in block or b"ShaderNodeBsdfRefraction" in block


def pipeline(src, folder, job, start, open_job=None, open_renderer=None):
    """Start Metal alongside Blender, hand off as soon as scene.json and the last atlas are closed."""
    capture_log = folder / "capture.log"
    metal_log = folder / (job["tag"] + ".log")
    job["pipeline"] = True
    env = dict(os.environ, NB_BENCH_LAUNCH_NS=str(start))
    charts = full_charts = None
    hint_ms = geometry_ready_ms = None
    progressive = bool(job.get("mip_size"))
    with ExitStack() as stack, metal_log.open("w") as f, capture_log.open("w") as cap:
        # Dispatch the main graph before even the shader hint scan. Only
        # resident hosts use this order: a one-shot launch may itself block.
        primary = stack.enter_context(open_job(job)) if open_job and job.get("stream_mesh") else None
        if job.get("eager_shaders"):
            job["predicted_glass"] = predict_glass(src)
        payload = dict(job, direct=True, await_capture=True)
        baker = ChartWorkers(stack, folder, job, src, env, open_job) if job.get("stream_charts") else None
        process = open_renderer(payload) if open_renderer else subprocess.Popen(
            [BINARY, json.dumps(payload)], stdin=subprocess.PIPE, stdout=subprocess.PIPE if progressive else f,
            stderr=subprocess.STDOUT, env=env, text=True)
        with process as worker:
            events = Events(worker, f) if progressive else None
            try:
                if primary is not None:
                    capture = nullcontext(primary)
                elif open_job:
                    capture = open_job(job)
                else:
                    capture = subprocess.Popen(blender(src, "capture", job), stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, env=env, text=True)
                with capture as proc:
                    for line in proc.stdout:
                        cap.write(line)
                        if baker and line.startswith("CHART_HINT "):
                            baker.hint(line[11:])
                        if baker and line.startswith("CHART "):
                            baker.submit(line[6:])
                        if baker and line.startswith("PREWARM "):
                            hint_ms = (time.time_ns() - start) / 1e6
                            worker.stdin.write(line[8:])
                            worker.stdin.flush()
                        if line.startswith("MESH_PREFIX "):
                            if not job.get("native_stream"):
                                raise ValueError("unexpected partial mesh")
                            worker.stdin.write(f"prefix {int(line[12:])}\n")
                            worker.stdin.flush()
                        if line.strip() == "POSITIONS_READY":
                            worker.stdin.write("positions\n")
                            worker.stdin.flush()
                        if line.strip() == "GEOMETRY_READY":
                            geometry_ready_ms = (time.time_ns()-start)/1e6
                            worker.stdin.write("geometry\n")
                            worker.stdin.flush()
                        if line.startswith("RESULT "):
                            result_ms = (time.time_ns() - start) / 1e6
                            result = json.loads(line[7:])
                            preview_ms = result_ms
                            if baker:
                                charts = (baker.preview if progressive else baker.finish)(result["tiles"])
                                preview_ms = (time.time_ns() - start) / 1e6
                                scene_file = folder / "scene.json"
                                scene = json.loads(scene_file.read_text())
                                scene["environment"].update(charts.pop("environment"))
                                scene_file.write_text(json.dumps(scene))
                            ready = (time.time_ns() - start) / 1e6
                            side = result["atlas_side"]
                            worker.stdin.write(f"{side}\n")
                            worker.stdin.flush()
                            if events:
                                if job.get("stream_mesh") and not job.get("defer_full"):
                                    # Full charts have distinct paths. Do not block
                                    # the first PNG on either their I/O or upload.
                                    baker.start_full()
                                preview = events.receive("PREVIEW")
                                print("PREVIEW", json.dumps(preview), flush=True)
                                full_charts = baker.refine(worker, result["tiles"])
            finally:
                if events:
                    events.finish(worker)
                else:
                    worker.stdin.close()
    capture, _ = inspect_log(capture_log, proc.returncode)
    if job.get("bulk_mesh") and baker:
        finished = [float(line.split()[1]) for line in capture_log.read_text().splitlines()
                    if line.startswith("GRAPH_FINISHED ")]
        if len(finished) != 1 or not finished[0] > 0:
            raise ValueError("incomplete Blender render graph after geometry handoff")
        capture["graph_finished_ms"] = finished[0]
    row, metrics = inspect_log(metal_log, worker.returncode)
    if charts is not None:
        capture["plan_ms"] = capture["stages"].get("plan_ms", 0.)
        capture["stages"]["tile_render_ms"] = charts.pop("tile_render_ms")
        capture["world_ms"] += charts["world_worker_ms"]
        capture.update(charts)
    if full_charts is not None:
        capture["refinement"] = full_charts
        trace = metal_log.read_text().split("PREVIEW ", 1)
        row.update(preview=preview, first_stages=metric_totals(trace[0]), refinement_stages=metric_totals(trace[1]))
    capture.update(capture_ms=ready, shader_hint_ms=hint_ms, geometry_ready_ms=geometry_ready_ms,
                   result_ms=result_ms, preview_join_ms=preview_ms, split_ms=0.)
    row.update(stages=metrics, direct=True, file_to_png_ms=row["launch_to_png_ms"])
    return capture, row


def record(path, row, job):
    result = dict(job, **row)
    path.write_text(json.dumps(result, indent=2))
    print(path, {k: result[k] for k in ("file_to_png_ms", "capture_ms", "cached", "cache_hit", "stages")
                 if k in result}, flush=True)


def preview_pages(value):
    """Optional per-page tile widths in canonical atlas order."""
    try:
        widths = [int(token) for token in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated preview widths") from exc
    if not 1 <= len(widths) <= 1024 or any(w not in MIP_SIZES for w in widths):
        raise argparse.ArgumentTypeError("invalid preview page size or count")
    return widths


def shader_options(parser):
    parser.add_argument("--shader-cache", type=Path, help="local Metal binary archive directory")
    parser.add_argument("--pipeline-pack", type=Path, help="read-only Metal binaries produced by pack.py")
    parser.add_argument("--shared-upload", action="store_true", help="pack directly into new shared Metal buffers")
    parser.add_argument("--early-bvh", action="store_true", help="overlap the first opaque AS with shading setup")
    parser.add_argument("--residual", action="store_true", help="edge-aware residual filter after the Metal UNet")
    parser.add_argument("--keep-charts", action="store_true", help="reuse scratch shader scenes for full charts")
    parser.add_argument("--defer-full", action="store_true", help="start full charts after the first PNG")
    parser.add_argument("--preview-pages", type=preview_pages, help="comma-separated tile widths by page, overrides the preview mip")
    parser.add_argument("--native-stream", action="store_true", help="run both mesh planes on four native queues")
    parser.add_argument("--stream-mesh", action="store_true", help="build from positions while exporting corners")
    parser.add_argument("--bounded-bands", action="store_true", help="serial 12K path budget, no pre-encoding")
    parser.add_argument("--fine-bands", action="store_true", help="bound both preview and full dispatches to 16K paths")
    parser.add_argument("--local-edits", action="store_true", help="bulk mesh patches and one reversible BLAS on shared uploads")
    parser.add_argument("--group-bands", action="store_true", help="group bounded grids of one sample into fewer serial commands")
    parser.add_argument("--parallel-bands", choices=("8x4", "8x8", "16x4", "16x8", "32x4"),
                        help="allow disjoint Classroom grids in one command to execute concurrently")
    parser.add_argument("--short-pacing", action="store_true", help="shorter idle intervals for small serial renders")
    parser.add_argument("--still-only", action="store_true", help="compile without wavefront or history kernels")


def check_schedule(args):
    # Do not resubmit the Classroom concurrent schedule after the display
    # driver reported ErrorHang. Other scheduling choices remain explicit.
    if getattr(args, "parallel_bands", None) == "16x8" and getattr(args, "scene", None) == "classroom":
        raise ValueError("disabled Classroom 16x8 concurrent grids after ErrorHang")
    if (getattr(args, "scene", None) == "sponza" and getattr(args, "fine_bands", False)
            and getattr(args, "group_bands", False)):
        raise ValueError("disabled grouped fine bands after a corrupt Sponza preview")
    if (getattr(args, "scene", None) == "sponza" and getattr(args, "height", 0) == 360
            and getattr(args, "spp", 0) == 13 and getattr(args, "bounded_bands", False)
            and getattr(args, "group_bands", False)):
        raise ValueError("disabled Sponza grouped bounded 13 spp after ErrorHang")
    if (getattr(args, "scene", None) == "bistro" and getattr(args, "spp", 0) == 32
            and args.height == 360 and args.bounded_bands and args.group_bands):
        raise ValueError("disabled Bistro 360/32 grouped bounded trace after ErrorHang")
    # This exact forced-compile route stopped at the first Metal trace in
    # R8. Do not retry automatically or silently change its benchmark tier.
    if (getattr(args, "uncached_shaders", False) and args.mode == "fast"
            and args.scene == "monster" and args.height == 360 and args.spp == 11
            and args.bounded_bands and args.group_bands and args.stream_mesh):
        raise ValueError("disabled R8 Monster 360 forced-compile grouped trace after ErrorHang")


def setup(args):
    check_schedule(args)
    for key in ("NB_FIRST_FRAME_BUNDLE", "NB_FIRST_FRAME_ARCHIVE", "NB_FIRST_FRAME_STILL", "NB_FIRST_FRAME_INTERACTIVE",
                "NB_FIRST_FRAME_VARIANT", "NB_NN_SALT"):
        os.environ.pop(key, None)
    os.environ.update(RAYON_NUM_THREADS="5", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
                      NB_RENDER_CORE="1", NB_BENCH_STOP_ON_RESET="1", NB_ADAPTIVE="0",
                      NB_FIRST_FRAME_TIMING="1", NB_CORE_PACED="1", NB_CORE_BANDS="first-frame" if getattr(args, "height", 360) > 180 else "small",
                      NB_FIRST_FRAME_SINGLE_AS="1", NB_FIRST_FRAME_SHORT="1")
    os.environ.pop("NB_FIRST_FRAME_SHARED_UPLOAD", None)
    os.environ.pop("NB_FIRST_FRAME_PREBUILD", None)
    os.environ.pop("NB_FIRST_FRAME_PREENCODE", None)
    os.environ.pop("NB_FIRST_FRAME_GROUP_BANDS", None)
    os.environ.pop("NB_FIRST_FRAME_RETAIN_BLAS", None)
    os.environ.pop("NB_FIRST_FRAME_PARALLEL_BANDS", None)
    if shape := getattr(args, "parallel_bands", None):
        if not (args.scene == "classroom" and args.height == 360 and args.spp <= 12
                and args.fine_bands and args.group_bands and args.stream_mesh
                and not getattr(args, "uncached_shaders", False)):
            raise ValueError("concurrent rows require grouped fine 360-line Classroom grids")
        os.environ["NB_FIRST_FRAME_PARALLEL_BANDS"] = shape
    if getattr(args, "local_edits", False):
        if not args.shared_upload or getattr(args, "mode", None) not in ("live", "warm"):
            raise ValueError("local edits require a resident shared upload")
        os.environ["NB_FIRST_FRAME_RETAIN_BLAS"] = "1"
    if getattr(args, "group_bands", False):
        if not (args.short_pacing and (args.bounded_bands or args.fine_bands)):
            raise ValueError("grouped bands require short pacing and a bounded or fine grid")
        os.environ["NB_FIRST_FRAME_GROUP_BANDS"] = "1"
    if getattr(args, "bounded_bands", False):
        if getattr(args, "fine_bands", False):
            raise ValueError("choose one band budget")
        os.environ["NB_CORE_BANDS"] = "first-frame-bounded"
    elif getattr(args, "overlap_geometry", False) and getattr(args, "fine_bands", False):
        os.environ["NB_FIRST_FRAME_PREENCODE"] = "1"
    if getattr(args, "fine_bands", False):
        os.environ["NB_CORE_BANDS"] = "first-frame-fine"
    if getattr(args, "early_bvh", False):
        if not args.shared_upload or getattr(args, "mode", "fast") != "fast":
            raise ValueError("--early-bvh requires a fresh stream and --shared-upload")
        os.environ["NB_FIRST_FRAME_PREBUILD"] = "1"
    if getattr(args, "shared_upload", False):
        os.environ["NB_FIRST_FRAME_SHARED_UPLOAD"] = "1"
    if args.still_only:
        os.environ["NB_FIRST_FRAME_STILL"] = "1"
    if args.short_pacing:
        os.environ["NB_FIRST_FRAME_INTERACTIVE"] = "1"
    if args.shader_cache:
        os.environ["NB_FIRST_FRAME_ARCHIVE"] = str(args.shader_cache.resolve())
    if args.pipeline_pack:
        if not args.still_only:
            raise ValueError("--pipeline-pack requires --still-only")
        pack = args.pipeline_pack.resolve(strict=True)
        if not pack.is_dir() or (args.shader_cache and pack == args.shader_cache.resolve()):
            raise ValueError("use a separate read-only pipeline pack directory")
        os.environ["NB_FIRST_FRAME_BUNDLE"] = str(pack)


def main(*, launched_ns=None):
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=["classroom", "monster"])
    p.add_argument("mode", choices=["capture", "cycles", "neo", "cold", "direct", "live", "fast", "warm"])
    p.add_argument("folder", type=Path)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--spp", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag")
    p.add_argument("--structural", action="store_true")
    p.add_argument("--through", type=int, choices=range(5), default=0)
    p.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    p.add_argument("--bake-threads", type=int, choices=range(1, 13), default=8)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--mip-size", type=int, choices=MIP_SIZES)
    p.add_argument("--parallel-geometry", action="store_true")
    p.add_argument("--bulk-mesh", action="store_true")
    p.add_argument("--render-graph-only", action="store_true")
    p.add_argument("--stream-charts", action="store_true")
    p.add_argument("--chart-workers", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--world-worker", type=int, choices=range(1, 12),
                   help="dedicate the last chart worker to the world, with this many threads")
    p.add_argument("--eager-shaders", action="store_true")
    p.add_argument("--early-materials", action="store_true", help="start the first charts before geometry is ready")
    p.add_argument("--uncached-shaders", action="store_true")
    shader_options(p)
    a = p.parse_args()
    if a.uncached_shaders and (a.shader_cache or a.pipeline_pack):
        p.error("archive reuse is incompatible with --uncached-shaders")
    max_samples = 128 if a.height <= 360 and a.mode == "direct" else 32
    if not 1 <= a.spp <= max_samples or not 8 <= a.height <= 1080 or a.seed < 0:
        p.error(f"expected 1–{max_samples} spp, 8–1080 high and a nonnegative seed")
    if a.tag and (not a.tag.replace("-", "").isalnum() or a.tag in ("capture", "inputs", "scene", "dependencies")):
        p.error("invalid output tag")
    if a.through and a.mode not in ("capture", "cold", "fast"):
        p.error("--through applies to a fresh export only")
    if a.stream_charts and (a.mode != "fast" or a.through):
        p.error("--stream-charts requires fast and the original scene")
    if a.world_worker and a.chart_workers < 2:
        p.error("--world-worker requires two or more chart workers")
    budget = (a.chart_workers - int(bool(a.world_worker))) * a.bake_threads + (a.world_worker or 0)
    if a.chart_workers > 1 and (not a.stream_charts or budget > 12):
        p.error("use --stream-charts with at most 12 total bake threads")
    if a.interactive and a.mode != "live":
        p.error("--interactive requires live")
    src = Path("target/scenes", SCENES[a.scene] + ".blend").resolve(strict=True)
    folder = a.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    setup(a)
    suite = "structural.json" if a.structural else "edits.json"
    edits = json.loads(Path(__file__).with_name(suite).read_text())[a.scene]
    if a.through > len(edits):
        p.error("edit index past the end of this sequence")
    tag = a.tag or ("neo" if a.mode == "cold" else a.mode)
    job = dict(out=str(folder), name=a.scene, height=a.height, spp=a.spp, seed=a.seed, first_frame=True, smooth_falloff=True,
               runs=1, ref=False, chunks=1, parts=1, part=0, tag=tag, edits=edits[:a.through],
               still_only=a.still_only, archive=bool(a.shader_cache), pipeline_pack=bool(a.pipeline_pack),
               short_pacing=a.short_pacing, shared_upload=a.shared_upload, early_bvh=a.early_bvh,
               group_bands=a.group_bands, fine_bands=a.fine_bands, bounded_bands=a.bounded_bands)
    if a.parallel_bands:
        job["parallel_bands"] = a.parallel_bands
    if a.keep_charts and not a.stream_mesh:
        p.error("retaining CPU chart scenes requires a streamed preview")
    if a.preview_pages:
        if not a.stream_mesh:
            p.error("preview pages require a streamed render")
        job["preview_pages"] = a.preview_pages
    if a.native_stream and not a.stream_mesh:
        p.error("native lanes require --stream-mesh")
    if (a.residual or a.defer_full) and not a.stream_mesh:
        p.error("residual and deferred full charts require streamed geometry")
    if a.stream_mesh:
        job["keep_charts"] = a.keep_charts
        if not (a.mode == "fast" and a.bulk_mesh and a.early_bvh and a.stream_charts and a.mip_size):
            p.error("streamed meshes require fresh bulk geometry, early BVH and progressive charts")
        job.update(stream_mesh=True, native_stream=a.native_stream, overlap_geometry=True, residual=a.residual, defer_full=a.defer_full)
    if a.eager_shaders:
        if not a.stream_charts:
            p.error("--eager-shaders requires --stream-charts")
        job["eager_shaders"] = True
    if a.mip_size:
        if not a.stream_charts:
            p.error("--mip-size requires --stream-charts")
        job["mip_size"] = a.mip_size
    if a.early_materials:
        if not a.mip_size:
            p.error("--early-materials requires --mip-size")
        job["early_materials"] = True
    if a.render_graph_only:
        if not a.stream_charts:
            p.error("--render-graph-only requires --stream-charts")
        job["render_graph_only"] = True
    if a.world_worker:
        job["world_worker"] = a.world_worker
    if a.parallel_geometry or a.bulk_mesh:
        if a.mode not in ("capture", "fast"):
            p.error("parallel geometry requires a fresh capture or fast")
        job["parallel_geometry"] = True
        job["bulk_mesh"] = a.bulk_mesh
    total = time.time_ns()
    if launched_ns is not None:
        if not 0 < launched_ns <= total or a.mode not in ("cycles", "fast"):
            raise ValueError("only a fresh Cycles or fast launch can include driver startup")
        job.update(fresh_process=True, setup_ms=(total-launched_ns)/1e6)
        total = launched_ns
    if a.uncached_shaders:
        os.environ.update(NB_FIRST_FRAME_VARIANT=str(total), NB_NN_SALT=str(total))
        job["variant"] = total
    initial = cache.inputs(src, BLENDER)
    if a.mode in ("warm", "live"):
        side = cache.restore(folder, initial, a.height)
        job.update(cache_hit=side is not None, lookup_ms=(time.time_ns() - total) / 1e6)
    elif a.mode == "direct":
        side = json.loads((folder / "capture.json").read_text())["atlas_side"]
    else:
        side = None

    def save_capture(row):
        if not job["edits"] and initial == cache.inputs(src, BLENDER):
            try:
                row["cached"] = cache.publish(folder, initial, total, dict(row, height=a.height))
            except (OSError, ValueError):
                row["cached"] = False
        record(folder / "capture.json", row, dict(job, tag="capture"))
        if job.get("pipeline"):
            (folder / (tag + "-capture.json")).write_bytes((folder / "capture.json").read_bytes())

    log = folder / (tag + ".log")
    if a.mode == "cycles":
        row, _ = launch(blender(src, "cycles", job), log, total)
    elif a.mode == "fast" or (a.mode == "warm" and not side):
        job.update(bake_threads=a.bake_threads, stream_charts=a.stream_charts, chart_workers=a.chart_workers)
        captured, row = pipeline(src, folder, job, total)
        save_capture(captured)
    else:
        if a.mode in ("cold", "capture") or (a.mode == "live" and not side):
            captured, _ = launch(blender(src, "capture", job), folder / "capture.log", total)
            side = captured["atlas_side"]
            split = time.perf_counter()
            if a.mode != "live":
                split_tiles(folder, side, captured["tiles"])
            captured.update(split_ms=1000*(time.perf_counter()-split), capture_ms=(time.time_ns()-total)/1e6)
            save_capture(captured)
            if a.mode == "capture":
                return
        if a.mode in ("live", "direct", "warm"):
            job.update(direct=True, atlas=side)
        if a.mode == "live":
            job.update(live=True, local_edits=a.local_edits, interactive=a.interactive, sequence=edits, repeat=a.repeat)
            cmd = blender(src, "capture", job)
        else:
            cmd = [BINARY, json.dumps(job)]
        start = time.time_ns()
        row, metrics = launch(cmd, log, start, a.interactive)
        row["stages"] = metrics
        if a.mode != "live":
            row["file_to_png_ms"] = (start-total)/1e6 + row["launch_to_png_ms"]
    record(log.with_suffix(".json"), row, job)


if __name__ == "__main__":
    main()
