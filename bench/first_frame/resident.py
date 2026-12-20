"""Serve validated .blend requests over stdin. One local owner, no network.

The first open charges GPU setup to its request. Switching scenes keeps
the device and PSOs, never the previous scene. Only a matching generation
can reuse the last scene's geometry, acceleration structure and charts.
"""
import argparse
from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.first_frame import run as driver


# Keep the service allowlist separate from production's benchmark manifest.
# Resolve symlinks before opening so Blender keeps the original // asset root.
SCENE_FILES = ("classroom", "monster", "spring", "junk-shop", "bistro", "sponza")


def request(root, row, *, first_open=False):
    name = row["name"]
    if name not in (SCENE_FILES if first_open else ("classroom", "monster")):
        raise ValueError("unknown scene")
    height, spp, seed = (row.get(k, v) for k, v in (("height", 360), ("spp", 4), ("seed", 42)))
    if (any(type(x) is not int for x in (height, spp, seed))
            or not 8 <= height <= 1080 or not 1 <= spp <= 32 or not 0 <= seed < 2**64):
        raise ValueError("invalid film, sample count or seed")
    tag = row["tag"]
    if (not tag.isascii() or not tag.replace("-", "").isalnum() or len(tag) > 80
            or tag in ("audit", "blocks", "capture", "inputs", "dependencies", "scene")):
        raise ValueError("invalid tag")
    folder = (root / name).resolve()
    src = Path("target/scenes", driver.SCENES.get(name, name) + ".blend").resolve(strict=True)
    job = dict(out=str(folder), name=name, height=height, spp=spp, seed=seed, first_frame=True, smooth_falloff=True,
               runs=1, ref=False, chunks=1, parts=1, part=0, tag=tag, edits=[])
    if row.get("early_materials") is True:
        job["early_materials"] = True
    return src, folder, job


class Resident:
    def __init__(self, root, hosts=None):
        self.root = root
        self.hosts = hosts
        self.proc = None
        self.current = None
        self.opens = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.proc:
            if exc[0] and self.proc.poll() is None:
                self.proc.terminate()
            with suppress(BrokenPipeError):
                self.proc.stdin.close()
            with self.proc:
                # EOF ends the inner scene loop AND the outer service loop.
                tail = self.proc.stdout.read()
            if not exc[0] and self.proc.returncode:
                raise RuntimeError(tail[-2000:])

    def send(self, command):
        self.proc.stdin.write(json.dumps(command) + "\n")
        self.proc.stdin.flush()

    def wait(self, prefix, lines):
        for line in self.proc.stdout:
            lines.append(line)
            if any(s in line for s in ("ErrorHang", "ErrorTimeout", "Metal retry", "ImpactingInteractivity",
                                       "InnocentVictim")):
                break
            if line.startswith(prefix):
                return line[len(prefix):].strip()
        raise RuntimeError("renderer failed\n" + "".join(lines)[-2000:])

    def render(self, row):
        started = time.time_ns()
        src, folder, job = request(self.root, row)
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        fresh = self.proc is None
        if fresh:
            self.proc = subprocess.Popen([driver.BINARY, '{"resident":true}'], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        source = cache.inputs(src, driver.BLENDER)
        gen = cache.generation(folder, source, job["height"])
        reuse = gen is not None and gen == self.current
        job.update(cache_hit=gen is not None, scene_resident=reuse, service_start=fresh,
                   lookup_ms=(time.time_ns()-started)/1e6)
        result = None
        if not reuse:
            if not fresh:
                self.send(dict(op="close"))
            self.wait("READY", lines)
            self.current = None
            if not gen:
                # Populate an empty or invalid generation using Blender. Never
                # promote just-written files if a source changed during capture.
                if self.hosts:
                    exported, result = self.hosts.capture(src, folder, job, started, row.get("mip_size", 192), self.proc)
                    capture = job
                else:
                    capture = dict(job, parallel_geometry=True)
                    exported, _ = driver.launch(driver.blender(src, "capture", capture), folder / "capture.log", started)
                    exported["capture_ms"] = (time.time_ns()-started)/1e6
                if (source != cache.inputs(src, driver.BLENDER)
                        or not cache.publish(folder, source, started, dict(exported, height=job["height"]))):
                    raise RuntimeError("unstable inputs during capture")
                gen = cache.generation(folder, source, job["height"])
                if not gen:
                    raise RuntimeError("capture did not produce a complete generation")
                exported["cached"] = True
                driver.record(folder / "capture.json", exported, dict(capture, tag="capture"))
                driver.record(folder / (job["tag"] + "-capture.json"), exported, dict(capture, tag="capture"))
            self.opens += 1
            if result is None:
                self.send(dict(job, keep_open=True, direct=True, atlas=gen["side"]))
        else:
            self.send(dict(op="render", seed=job["seed"], spp=job["spp"], tag=job["tag"]))
        if result is None:
            result = json.loads(self.wait("RESULT ", lines))
            result["stages"] = driver.metric_totals("".join(lines))
            (folder / (job["tag"] + ".log")).write_text("".join(lines))
        if gen != cache.generation(folder, cache.inputs(src, driver.BLENDER), job["height"]):
            raise RuntimeError("inputs changed during rendering")
        self.current = gen
        elapsed = (time.time_ns()-started)/1e6
        result.setdefault("file_to_png_ms", elapsed)
        result.update(direct=True, resident=True, open_id=self.opens, request_complete_ms=elapsed)
        driver.record(folder / (job["tag"] + ".json"), result, job)
        return dict(job, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--stream-misses", action="store_true", help="stream fresh scenes from reusable Blender processes")
    driver.shader_options(p)
    args = p.parse_args()
    driver.setup(args)
    with ExitStack() as stack:
        from pool import Hosts
        hosts = stack.enter_context(Hosts()) if args.stream_misses else None
        renderer = stack.enter_context(Resident(args.root, hosts))
        for line in sys.stdin:
            result = renderer.render(json.loads(line))
            print("RESULT", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
