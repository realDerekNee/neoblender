"""Run from the worktree root under the shared gpu-lock.sh lease."""
import argparse
from contextlib import ExitStack
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import cache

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
    return [BLENDER, "-b", "--factory-startup", "-Y", "--disable-depsgraph-on-file-load",
            "-t", str(threads), str(src), "--python-exit-code", "2", "-P", str(file), "--",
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


class ChartWorkers:
    """Independent CPU workers. Original page numbers determine filenames."""

    def __init__(self, stack, folder, job, src, env):
        self.workers = []
        self.next_page = 0
        for slot in range(job["chart_workers"]):
            log = folder / (job["tag"] + f"-charts{slot}.log")
            output = stack.enter_context(log.open("w"))
            proc = stack.enter_context(subprocess.Popen(
                blender(src, "chart_stream", dict(job, chart_slot=slot)),
                stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, text=True, env=env))
            self.workers.append((proc, log))

    def submit(self, line):
        if json.loads(line)["page"] != self.next_page:
            raise ValueError("missing or duplicate chart page")
        proc, _ = self.workers[self.next_page % len(self.workers)]
        self.next_page += 1
        proc.stdin.write(line)
        proc.stdin.flush()

    def finish(self, expected):
        for proc, _ in self.workers:
            proc.stdin.close()
        rows = [inspect_log(log, proc.wait())[0] for proc, log in self.workers]
        if sum(r["tiles"] for r in rows) != expected:
            raise ValueError("incomplete material stream")
        first = [r["first_chart_ms"] for r in rows if r["first_chart_ms"] is not None]
        return dict(world_worker_ms=rows[-1]["world_worker_ms"], environment=rows[-1]["environment"],
                    tile_render_ms=sum(r["tile_render_ms"] for r in rows),
                    material_ms=sum(r["material_ms"] for r in rows),
                    charts_done_ms=max(r["charts_done_ms"] for r in rows),
                    first_chart_ms=min(first, default=None),
                    worker_bake_ms=[r["material_ms"] for r in rows])


def pipeline(src, folder, job, start):
    """Start Metal alongside Blender, hand off as soon as scene.json and the last atlas are closed."""
    capture_log = folder / "capture.log"
    metal_log = folder / (job["tag"] + ".log")
    job["pipeline"] = True
    payload = dict(job, direct=True, await_capture=True)
    env = dict(os.environ, NB_BENCH_LAUNCH_NS=str(start))
    charts = None
    with ExitStack() as stack, metal_log.open("w") as f, capture_log.open("w") as cap:
        baker = ChartWorkers(stack, folder, job, src, env) if job.get("stream_charts") else None
        with subprocess.Popen([BINARY, json.dumps(payload)], stdin=subprocess.PIPE, stdout=f,
                              stderr=subprocess.STDOUT, env=env, text=True) as worker:
            try:
                with subprocess.Popen(blender(src, "capture", job), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      env=env, text=True) as proc:
                    for line in proc.stdout:
                        cap.write(line)
                        if baker and line.startswith("CHART "):
                            baker.submit(line[6:])
                        if baker and line.startswith("PREWARM "):
                            worker.stdin.write(line[8:])
                            worker.stdin.flush()
                        if line.strip() == "GEOMETRY_READY":
                            worker.stdin.write("geometry\n")
                            worker.stdin.flush()
                        if line.startswith("RESULT "):
                            result = json.loads(line[7:])
                            if baker:
                                charts = baker.finish(result["tiles"])
                                scene_file = folder / "scene.json"
                                scene = json.loads(scene_file.read_text())
                                scene["environment"].update(charts.pop("environment"))
                                scene_file.write_text(json.dumps(scene))
                            ready = (time.time_ns() - start) / 1e6
                            side = result["atlas_side"]
                            worker.stdin.write(f"{side}\n")
                            worker.stdin.flush()
            finally:
                worker.stdin.close()
    capture, _ = inspect_log(capture_log, proc.returncode)
    row, metrics = inspect_log(metal_log, worker.returncode)
    if charts is not None:
        capture["stages"]["tile_render_ms"] = charts.pop("tile_render_ms")
        capture["world_ms"] += charts["world_worker_ms"]
        capture.update(charts)
    capture.update(capture_ms=ready, split_ms=0.)
    row.update(stages=metrics, direct=True, file_to_png_ms=row["launch_to_png_ms"])
    return capture, row


def record(path, row, job):
    result = dict(job, **row)
    path.write_text(json.dumps(result, indent=2))
    print(path, {k: result[k] for k in ("file_to_png_ms", "capture_ms", "cached", "cache_hit", "stages")
                 if k in result}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=["classroom", "monster"])
    p.add_argument("mode", choices=["capture", "cycles", "neo", "cold", "direct", "live", "fast", "warm"])
    p.add_argument("folder", type=Path)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--spp", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag")
    p.add_argument("--through", type=int, choices=range(5), default=0)
    p.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    p.add_argument("--bake-threads", type=int, choices=range(1, 13), default=8)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--stream-charts", action="store_true")
    p.add_argument("--chart-workers", type=int, choices=(1, 2), default=1)
    p.add_argument("--uncached-shaders", action="store_true")
    a = p.parse_args()
    if not 1 <= a.spp <= 32 or not 8 <= a.height <= 1080 or a.seed < 0:
        p.error("expected 1–32 spp, 8–1080 high and a nonnegative seed")
    if a.tag and (not a.tag.replace("-", "").isalnum() or a.tag in ("capture", "inputs", "scene", "dependencies")):
        p.error("invalid output tag")
    if a.through and a.mode not in ("capture", "cold", "fast"):
        p.error("--through applies to a fresh export only")
    if a.stream_charts and (a.mode != "fast" or a.through):
        p.error("--stream-charts requires fast and the original scene")
    if a.chart_workers > 1 and (not a.stream_charts or a.chart_workers * a.bake_threads > 12):
        p.error("use --stream-charts with at most 12 total bake threads")
    if a.interactive and a.mode != "live":
        p.error("--interactive requires live")
    src = Path("target/scenes", SCENES[a.scene] + ".blend").resolve(strict=True)
    folder = a.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(RAYON_NUM_THREADS="5", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
                      NB_RENDER_CORE="1", NB_BENCH_STOP_ON_RESET="1", NB_ADAPTIVE="0",
                      NB_FIRST_FRAME_TIMING="1")
    edits = json.loads(Path(__file__).with_name("edits.json").read_text())[a.scene]
    tag = a.tag or ("neo" if a.mode == "cold" else a.mode)
    job = dict(out=str(folder), name=a.scene, height=a.height, spp=a.spp, seed=a.seed, first_frame=True,
               runs=1, ref=False, chunks=1, parts=1, part=0, tag=tag, edits=edits[:a.through])
    total = time.time_ns()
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
            job.update(live=True, interactive=a.interactive, sequence=edits, repeat=a.repeat)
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
