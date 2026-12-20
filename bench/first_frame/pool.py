"""Keep Blender hot across *uncached* .blend reads, no previous scene reuse."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import cache
from resident import driver, request

HOST = Path(__file__).resolve().with_name("blender_host.py")


def chart_threads(workers, world):
    if world:
        if workers < 2 or not 1 <= world <= 12-(workers-1):
            raise ValueError("need threads for both UV pages and the world")
        return (12-world)//(workers-1)
    return 3 if workers == 4 else 4 if workers == 3 else 5


class Job:
    """One framed exchange. Drain output and close input before reuse."""

    def __init__(self, proc, src, started, job, charts, collection_worker=False):
        self.start(proc, dict(job=job, charts=charts, src=str(src), started=started,
                              collection_worker=collection_worker), charts)

    def start(self, proc, payload, charts, metal=False):
        self.proc = proc
        self.metal = metal
        self.stdin = self if charts or metal else None
        self.stdout = self.output()
        self.returncode = None
        self.done = threading.Event()
        self.closed = False
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def output(self):
        try:
            for line in self.proc.stdout:
                if self.metal and line.startswith("RESULT "):
                    yield line
                    self.returncode = 0
                    return
                if not self.metal and line.strip() == "NB_HOST_DONE":
                    self.returncode = 0
                    return
                yield line
        finally:
            if self.returncode is None:
                self.returncode = self.proc.poll() or 1
            self.done.set()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.returncode != 0:
            self.terminate()

    def close(self):
        if not self.metal and not self.closed:
            self.closed = True
            self.write("END\n")
            self.flush()

    def wait(self, timeout=30):
        if not self.done.wait(timeout):
            raise subprocess.TimeoutExpired("Blender request", timeout)
        return self.returncode

    def write(self, line):
        return self.proc.stdin.write(line)

    def flush(self):
        self.proc.stdin.flush()

    def terminate(self):
        self.proc.terminate()

    def kill(self):
        self.proc.kill()


class MetalJob(Job):
    """End a capture at RESULT and leave the renderer inside redraw()."""

    def __init__(self, proc, payload, started):
        self.start(proc, dict(payload, keep_open=True, request_ns=started), False, metal=True)


class Hosts(ExitStack):
    def __init__(self):
        super().__init__()
        self.processes = {}

    @staticmethod
    def stop(proc):
        if proc.poll() is None:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def prepare(self, scene, threads, *, cycles=False, workers=2, world=0, split=False, subdivision=False):
        # Command-line thread budgets must match the one-shot captures:
        # serial subdivision for classroom, six graph threads for Monster.
        budget = [threads]*workers
        if world and workers >= 2:
            budget[-1] = world
        if workers not in (1, 2, 3, 4) or min(budget) < 1 or sum(budget) > 12 or (world and workers < 2):
            raise ValueError("invalid chart worker count or thread budget")
        keys = [("geometry", 1 if scene == "classroom" else 6)] + list(enumerate(budget))
        if subdivision:
            if split or cycles or scene != "classroom":
                raise ValueError("subdivision host requires a single classroom graph")
            keys[0] = ("geometry", 4)
            keys.extend((f"subdiv{i}", 1) for i in range(subdivision))
        if split:
            # A different scheduling order can perturb Skin + Subsurf by
            # one float. Keep those meshes together on the serial host.
            keys.append(("collection", 1))
        if cycles:
            keys = [("cycles", 5)]
        pending = []
        for key in keys:
            if key not in self.processes:
                cmd = [driver.BLENDER, "-b", "--factory-startup", "-Y", "--disable-depsgraph-on-file-load",
                       "-t", str(key[1]), "--python-exit-code", "2", "-P", HOST]
                proc = self.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                          stderr=subprocess.STDOUT, text=True))
                self.callback(self.stop, proc)
                self.processes[key] = proc
                pending.append(proc)
        for proc in pending:
            for line in proc.stdout:
                if line.strip() == "NB_HOST_READY":
                    break
            else:
                raise RuntimeError("Blender host failed during startup")
        return keys, bool(pending)

    def capture(self, src, folder, job, start, mip, renderer=None):
        """Capture into a new or already waiting Metal process."""
        if mip not in driver.MIP_SIZES:
            raise ValueError("unsupported chart size")
        workers = job.get("chart_workers", 2)
        world = job.get("world_worker", 0)
        threads = chart_threads(workers, world)
        split = bool(job.get("split_collection"))
        keys, startup = self.prepare(job["name"], threads, workers=workers, world=world, split=split,
                                     subdivision=job.get("subdivision_host", False))
        job.update(mip_size=mip, chart_workers=workers, bake_threads=threads, stream_charts=True,
                   eager_shaders=True, parallel_geometry=True, blender_pool=True,
                   host_start=startup, host_ready_ms=(time.time_ns()-start)/1e6, cache_hit=False)

        primary = None
        if job.get("parallel_open"):
            from shared_blend import expand_once
            if not split or job.get("barrier") or not job.get("stream_mesh") or startup:
                raise ValueError("need fresh, ready split hosts without a barrier")
            # Host lifetime belongs to this ExitStack even if inflate fails.
            # The original and the auxiliary reads must name the same file.
            def identity(path):
                st = path.stat()
                return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

            original = src
            signature = identity(original)
            # The primary starts before driver.pipeline sets its normal
            # streaming contract. Include that flag in the first packet.
            primary = self.enter_context(Job(self.processes[keys[0]], original, start,
                                             dict(job, pipeline=True), False))
            src = folder.parent / original.name
            job["shared_input"] = expand_once(original, src, start)

        def open_job(data):
            slot = data.get("chart_slot")
            if primary is not None and slot is None:
                return primary
            key = keys[0 if slot is None else slot+1]
            return Job(self.processes[key], src, start, data, slot is not None)

        def open_renderer(payload):
            if job.get("install_on_start"):
                renderer.stdin.write(json.dumps(dict(payload, request_ns=start)) + "\n")
                renderer.stdin.flush()
                return renderer
            return MetalJob(renderer, payload, start)

        if count := job.get("subdivision_host"):
            lanes = []
            with ExitStack() as stack:
                for i, key in enumerate(keys[-count:]):
                    aux = dict(job, subdivision_worker=True, lane=i, early_materials=False, pipeline=True)
                    log = folder / f"subdivision{i}.log"
                    host = stack.enter_context(Job(self.processes[key], src, start, aux, False))
                    events = driver.Events(host, stack.enter_context(log.open("w")))
                    stack.callback(events.finish, host)
                    lanes.append((log, host))
                capture, result = driver.pipeline(src, folder, job, start, open_job, open_renderer if renderer else None)
            stats = [driver.inspect_log(log, host.returncode)[0] for log, host in lanes]
            extra = {k: sum(s[k] for s in stats) for k in ("subdivision_meshes", "subdivision_bytes")}
            if not extra["subdivision_meshes"] or extra["subdivision_meshes"] != capture["stages"]["subdivision_meshes"]:
                raise ValueError("different subdivision draw sets")
            capture["subdivision"] = dict(extra, workers=stats, ready_ms=max(s["ready_ms"] for s in stats))
            return capture, result
        if not split:
            return driver.pipeline(src, folder, job, start, open_job, open_renderer if renderer else None)
        # One auxiliary host, one request. A successful render callback and
        # complete export are mandatory even if Metal already has the data.
        log = folder / "collection.log"
        with Job(self.processes[keys[-1]], src, start, job, False, collection_worker=True) as host, log.open("w") as f:
            events = driver.Events(host, f)
            try:
                capture, result = driver.pipeline(src, folder, job, start, open_job, open_renderer if renderer else None)
            finally:
                events.finish(host)
        if primary is not None and signature != identity(original):
            raise RuntimeError("source changed during parallel read")
        capture["collection"], _ = driver.inspect_log(log, host.returncode)
        return capture, result

    def render(self, root, row):
        start = time.time_ns()
        src, folder, job = request(root, row)
        folder.mkdir(parents=True, exist_ok=True)
        source = cache.inputs(src, driver.BLENDER)
        captured, result = self.capture(src, folder, job, start, row.get("mip_size", 192))
        if source != cache.inputs(src, driver.BLENDER):
            raise RuntimeError("source modified during capture")
        captured["cached"] = cache.publish(folder, source, start, dict(captured, height=job["height"]))
        for tag, record in (("capture", captured), (job["tag"] + "-capture", captured), (job["tag"], result)):
            driver.record(folder / (tag + ".json"), record, dict(job, tag=tag))
        print("RESULT", json.dumps(dict(job, **result), allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    driver.shader_options(p)
    args = p.parse_args()
    driver.setup(args)
    with Hosts() as hosts:
        for line in sys.stdin:
            hosts.render(args.root, json.loads(line))


if __name__ == "__main__":
    main()
