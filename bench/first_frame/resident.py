"""Serve validated .blend requests over stdin. One local owner, no network.

The first open charges GPU setup to its request. Switching scenes keeps
the device and PSOs, never the previous scene. Only a matching generation
can reuse the last scene's geometry, acceleration structure and charts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.first_frame import run as driver


def request(root, row):
    name = row["name"]
    if name not in ("classroom", "monster"):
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
    src = Path("target/scenes", driver.SCENES[name] + ".blend").resolve(strict=True)
    job = dict(out=str(folder), name=name, height=height, spp=spp, seed=seed, first_frame=True, smooth_falloff=True,
               runs=1, ref=False, chunks=1, parts=1, part=0, tag=tag, edits=[])
    return src, folder, job


class Resident:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.current = None
        self.opens = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.proc:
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
        if not reuse:
            if not fresh:
                self.send(dict(op="close"))
            self.wait("READY", lines)
            self.current = None
            if not gen:
                # Populate an empty or invalid generation using Blender. Never
                # promote just-written files if a source changed during capture.
                capture = dict(job, parallel_geometry=True)
                exported, _ = driver.launch(driver.blender(src, "capture", capture), folder / "capture.log", started)
                if (source != cache.inputs(src, driver.BLENDER)
                        or not cache.publish(folder, source, started, dict(exported, height=job["height"]))):
                    raise RuntimeError("unstable inputs during capture")
                gen = cache.generation(folder, source, job["height"])
                if not gen:
                    raise RuntimeError("capture did not produce a complete generation")
                exported.update(cached=True, capture_ms=(time.time_ns()-started)/1e6)
                driver.record(folder / "capture.json", exported, dict(capture, tag="capture"))
            self.opens += 1
            self.send(dict(job, keep_open=True, direct=True, atlas=gen["side"]))
        else:
            self.send(dict(op="render", seed=job["seed"], spp=job["spp"], tag=job["tag"]))
        result = json.loads(self.wait("RESULT ", lines))
        if gen != cache.generation(folder, cache.inputs(src, driver.BLENDER), job["height"]):
            raise RuntimeError("inputs changed during rendering")
        self.current = gen
        result.update(direct=True, resident=True, stages=driver.metric_totals("".join(lines)), open_id=self.opens,
                      file_to_png_ms=(time.time_ns()-started)/1e6)
        (folder / (job["tag"] + ".log")).write_text("".join(lines))
        driver.record(folder / (job["tag"] + ".json"), result, job)
        return dict(job, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    driver.shader_options(p)
    args = p.parse_args()
    driver.setup(args)
    with Resident(args.root) as renderer:
        for line in sys.stdin:
            result = renderer.render(json.loads(line))
            print("RESULT", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
