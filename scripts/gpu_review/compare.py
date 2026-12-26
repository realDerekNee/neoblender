"""Fresh, interleaved Metal stills. Default invocation only checks the fixtures."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/unified"))
from plan import HUGE, check, clean_env, data, digest, sequence, write
from engine import Frame, jsonlines
from equal_noise import passes, score
from paired_instance import read, warm
from scene_profile import require_effective
import reference_cache
import still_build
import volume_camera
from cycles_policy import DEFAULT_THRESHOLD
from release_policy import camera_parameters

SCENES = ("speaker_light", "phone_dark", "perfume_glass")
ENGINES = ("cycles", "main", "candidate")
MINIMUM = 25_000_000_000
PACED = dict(NB_CORE_PACED="1", NB_CORE_TRACE_PATHS="65536", NB_CORE_BANDS="bounded",
             NB_BENCH_STOP_ON_RESET="1", NB_GUIDE_BOUNDED="1")


def studio_fifo(context):
    # Use the installed client for turn-taking and the current 570 s lease watchdog.
    src = context / "instanced-throughput/.roots/HT2/bench/huge/studio_queue.py"
    check(digest(src) == digest(HUGE / "studio_queue.py"), "unexpected Studio FIFO client")
    # A single process may stage several captures. Reuse only the same
    # verified module object that leases.turn was originally bound to.
    client = sys.modules.get("studio_queue")
    if client is not None:
        check(Path(client.__file__).resolve() == src.resolve() and
              getattr(client, "_verified_hash", None) == digest(src), "changed Studio FIFO module")
    else:
        spec = importlib.util.spec_from_file_location("studio_queue", src)
        client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        client._verified_hash = digest(src)
        sys.modules["studio_queue"] = client
    import leases
    check(leases.turn is client.turn and leases.LIMIT == 570, "incompatible GPU lease")
    check((leases.LOCK.parent / ".gpu-queue").is_dir(), "missing shared GPU queue")
    return leases


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    check(not git("status", "--porcelain"), f"dirty source tree: {root}")
    src = root / "crates/neoblender-render/src"
    still, pt = ((src / path).read_text() for path in ("metal_still.rs", "metal_pt.rs"))
    check('"CORE_PACED"' in still and "TRACE_STOP_MS: f64 = 20.0" in still
          and '"CORE_TRACE_PATHS"' in pt and "elapsed > stop_ms" in pt,
          "review the serial trace guard before benchmarking this revision")
    return git("rev-parse", "HEAD")


def build(root, target, candidate):
    check(shutil.disk_usage(target.parent).free >= MINIMUM, "less than 25 GB before build")
    env = clean_env()
    features = "bench-linear"
    if candidate:
        env["NB_STILL_BUILD_KEY"] = still_build.host_key()
        features += ",still-metallib,bench-oidn-commands"
    subprocess.run(["cargo", "build", "--locked", "--release", "--target-dir", target,
                    "-p", "neoblender-render", "--features", features, "--example", "gpu_bench"],
                   check=True, cwd=root, env=env)
    binary = target / "release/examples/gpu_bench"
    if candidate:
        receipt = subprocess.check_output([binary, "still-build-info"], env=env, text=True)
        still_build.validate(receipt, env["NB_STILL_BUILD_KEY"])
    return binary


def inputs(job, context, output=None):
    with zipfile.ZipFile(context / "R22-inputs.zip") as archive:
        for field in ("source", "blend"):
            name = job[field]
            raw = archive.read("inputs/" + name)
            check(hashlib.sha256(raw).hexdigest() == job[field + "_sha256"], "input mismatch " + name)
            if output:
                (output / name).write_bytes(raw)


def reference(ctx, context, machine):
    cache = context / "cycles-references-v2"
    if machine is None:  # Offline input checks don't run Blender or identify the current host.
        manifest, = (cache / ctx.job["id"]).glob("5.3.0-*/000/*/manifest.json")
        machine = data(manifest)["keys"]["studio"]
    ref = reference_cache.Entry(cache, ctx, machine)
    ref.load(ctx)
    return ref


def serial_receipt(log):
    rows = re.findall(r"^nb: trace tiles=[1-9]\d* path_cap=(\d+) .* max_paths=(\d+) max_ms=([\d.]+) ", log, re.M)
    check(len(rows) == 3 and all(0 < int(n) <= int(cap) <= int(PACED["NB_CORE_TRACE_PATHS"])
                                 and 0 < float(ms) <= 20 for cap, n, ms in rows),
          "missing or exceeded serial trace limit")
    return max(float(row[2]) for row in rows)


def preflight(job):
    cap = job["cycles"]
    policy = dict(use_adaptive_sampling=True, adaptive_threshold=DEFAULT_THRESHOLD,
                  adaptive_min_samples=0, samples=cap)
    _, minimum, pilot, _ = camera_parameters(policy, cap)
    review = ["camera projection and pose", "compositing", "physical GPU identity"]
    if job.get("visual_review"):
        review.append(f"manual detail inspection at {100 * job['zoom']}%")
    entry = dict(rows=[], seeds=job["seeds"], cap=cap, threshold=DEFAULT_THRESHOLD,
                 minimum=minimum, pilot=pilot, review_required=review, status="incomplete")
    if pilot >= cap:
        entry.update(status="blocked", error="sample cap reached before adaptive stopping is possible")
    return entry


def main_checks(log, first):
    # Each trace summary closes exactly one frame. Counting matches across
    # the process would let a duplicate in one frame hide a missing check.
    frames = re.split(r"^nb: trace tiles=", log, flags=re.M)
    check(len(frames) == 4, "missing main trace frame")
    checks = []
    for frame in frames[:3]:
        steps = re.findall(r"^hb: adaptive after\s+(\d+) spp:\s+([\d.]+)% of pixels still active$", frame, re.M)
        check(steps and int(steps[0][0]) == first, "missing main first adaptive check")
        checks.append(dict(first_spp=first, active_pct=float(steps[0][1]), checks=len(steps)))
    return checks


def neo_receipt(result, hot, sampling, means, checks):
    def phases(key):
        first = result.get("first_" + key + "_ms")
        rest = hot.get(key)
        if first is None or rest is None:
            return None
        check(len(rest) == 2 and all(np.isfinite(x) and x >= 0 for x in [first, *rest]),
              "invalid Neo phase clocks")
        return [first, *rest]

    return dict(trace_ms=phases("trace"), denoise_ms=phases("denoise"),
                backend=result["device"], devices=None, denoiser=result["denoiser"],
                sampling=sampling, actual_mean_spp=means, adaptive_checks=checks)


def process_ms(*tickets):
    # One worker process covers all three frames. Keep display conversion
    # separate and exclude queue wait and the post-lease diagnostics.
    result = {}
    for ticket in tickets:
        for cmd in ticket.meta["commands"]:
            tag = Path(cmd["log"]).stem
            role = "candidate" if tag == "native" else tag
            elapsed = (cmd["end"] - cmd["start"]) * 1000
            check(role not in result and np.isfinite(elapsed) and elapsed > 0, "invalid worker clocks")
            result[role] = elapsed
    check(set(result) == {*ENGINES, "display"}, "missing worker clocks")
    return result


def main_film(ctx, ticket, binary, seed):
    cap, flags = volume_camera.request(ctx.w, ctx.h, ctx.cfg["saved"], sampling=ctx.sampling)
    # Main predates the unified camera. Use its own adaptive sampler at the same UI threshold.
    env = dict(ctx.env, **{k: str(v) for k, v in flags.items()}, SEED=str(seed))
    env.update(NB_ADAPTIVE=str(ctx.sampling["adaptive_threshold"]), NB_ADAPTIVE_MIN="0")
    del env["NB_UNIFORM_CAMERA"]
    dest = ctx.temp / "main"
    log = ticket.call("main", [binary, "still", ctx.source, ctx.w, ctx.h, cap, 3, dest], env)
    require_effective(log, ctx.cfg["saved"])
    hot, = jsonlines(log, "BENCH_HOT ")
    row, = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"first_ms"' in s]
    check(hot["seed"] == seed and hot["cap"] == cap and row["denoise"]
          and (row["w"], row["h"], row["spp"]) == (ctx.w, ctx.h, cap)
          and row["device"] == "metal" and row["denoiser"] == "oidn-quality-metal", "wrong main film")
    spans = re.findall(r"^nb: commands .* span=([\d.]+) ms$", log, re.M)
    check(len(spans) == 3, "missing main command spans")
    guides = re.findall(r"^nb: guide commands=.* max_ms=([\d.]+)$", log, re.M)
    builds = re.findall(r"^hb: gpu AS build +([\d.]+) ms$", log, re.M)
    peak = max(map(float, spans + guides + builds))
    check(0 < peak < 100, "main Metal command out of budget")
    path = dest / f"{ctx.source.stem}_{cap}spp.f32"
    _, _, first, _ = camera_parameters(ctx.sampling, cap)
    checks = main_checks(log, first)
    # Percentages are rounded. They are evidence of checks, not sample counts.
    receipt = neo_receipt(row, hot, ctx.sampling, None, checks)
    return path, digest(path), [row["first_ms"], *hot["ms"]], peak, receipt


class CandidateTicket:
    """Point Frame.native at this run's build while retaining its camera and Metal checks."""
    def __init__(self, ticket, binary):
        self.ticket, self.path, self.binary = ticket, ticket.path, binary

    def call(self, tag, args, env):
        check(tag == "native" and args[0].name == "gpu_bench", "unexpected command")
        return self.ticket.call(tag, [self.binary, *args[1:]], env)


def compare(ctx, images, metrics, left, right):
    from quality import crop_results
    rows = crop_results(ctx.boxes, images[left], images[right], images["ref"])
    bad = [r["box"][0] for r in rows if not r["passed"]]
    linear = passes(metrics[left], metrics[right]) and metrics[left]["nrmse_pct"] <= metrics[right]["nrmse_pct"]
    return dict(passed=linear and not bad, linear=linear, failed_crops=bad)


@contextmanager
def worker_home(ctx, home):
    """Keep each Neo cache out of subsequent Cycles and display workers."""
    original = ctx.env
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
        ctx.env = dict(original, HOME=str(home), NB_CACHE_DIR=str(home))
    try:
        yield
    finally:
        ctx.env = original


def measure(ctx, ref, binaries, folder, index, seed, *, process_guard=None):
    import oidn_commands
    ctx.temp = ctx.out = folder / str(seed)
    ctx.temp.mkdir()
    ctx.env.update(PACED, TMPDIR=str(ctx.temp))
    ctx.cfg["scratch"] = str(ctx.temp)
    cap = ctx.job["cycles"]
    order = ("main", "candidate") if index % 2 == 0 else ("candidate", "main")
    label = f"{ctx.label}-{seed}"
    clocks, films, hashes, peaks, receipts = {}, {}, {}, {}, {}
    with ctx.queue.take(label) as t:
        _, cy, films["cycles"] = ctx.cycles(t, (seed, cap, 0, cap), False)
        clocks["cycles"], hashes["cycles"] = cy["ms"], cy["rgb_sha256"]
        receipts["cycles"] = dict(trace_ms=None, denoise_ms=None, actual_mean_spp=None,
                                  backend=cy["transport"]["backend"], devices=cy["transport"]["devices"],
                                  rt=cy["transport"]["rt"], denoiser=cy["sampling"]["denoiser"],
                                  sampling=cy["sampling"], adaptive_checks=None)
        for role in order:
            home = folder / "cache" / role if process_guard is not None else None
            with worker_home(ctx, home):
                if role == "main":
                    films[role], hashes[role], clocks[role], peaks[role], receipts[role] = main_film(
                        ctx, t, binaries[role], seed)
                    tag = "main"
                else:
                    dest = CandidateTicket(t, binaries[role])
                    films[role], hashes[role], clocks[role], means, info = ctx.native(dest, seed)
                    receipts[role] = neo_receipt(info["result"], info["hot"], info["sampling"],
                                                 means["Combined"], None)
                    receipts[role]["camera_log"] = f"tickets/{label}/native.json"
                    peaks[role] = info["max_command_ms"]
                    check(peaks[role] < 100 and "NB_OIDN_LIMIT " not in (t.path / "native.log").read_text(),
                          "candidate Metal command out of budget")
                    tag = "native"
                log = (t.path / (tag + ".log")).read_text()
                if process_guard is not None:
                    evidence = process_guard(log, cy["transport"]["devices"])
                    receipts[role].update(process_guard=evidence, devices=[evidence["device"]])
                    peaks[role + "_process"] = evidence["peak_ms"]
                peaks[role + "_trace"] = serial_receipt(log)
    oidn = oidn_commands.collect(t.path, t.meta)
    # Matched CI builds can carry a whole-process guard instead of the
    # optional OIDN probe. Its peak cannot stand in for a filter-only peak.
    if process_guard is not None and "NB_OIDN_COMMANDS" not in (t.path / "native.log").read_text():
        peaks["candidate_oidn"] = None
    else:
        check(oidn and not oidn["issues"] and not oidn["over"], "invalid OIDN receipt")
        peaks["candidate_oidn"] = oidn["peak"]["ms"]
    with ctx.queue.take(label + "-display") as display:
        ctx.display(display, "display", list(films.items()))
    metrics = {k: score(read(path, ctx.shape, hashes[k]), ctx.ref) for k, path in films.items()}
    pngs = {k: ctx.out / (k + ".png") for k in films}
    pngs["ref"] = ref.folder / "reference.png"
    images = {k: np.array(Image.open(p)) for k, p in pngs.items()}
    gates = {a + "_vs_" + b: compare(ctx, images, metrics, a, b) for a, b in
             (("candidate", "main"), ("candidate", "cycles"), ("main", "cycles"))}
    return dict(seed=seed, order=("cycles", *order), raw_ms=clocks, warm_ms={k: warm(v) for k, v in clocks.items()},
                process_ms=process_ms(t, display), receipts=receipts,
                peak_ms=peaks, images=hashes, linear=metrics, gates=gates)


def summary(rows, seeds):
    if not rows or [r["seed"] for r in rows] != seeds:
        return {"status": "incomplete"}
    # Even a complete set of numerical gates cannot certify camera, compositor
    # or physical device parity. Report clocks only, never a speed claim.
    passed = all(item["passed"] for r in rows for item in r["gates"].values())
    return dict(status="pending_review" if passed else "quality_failed",
                first_frame_median_ms={k: median(r["raw_ms"][k][0] for r in rows) for k in ENGINES},
                warm_median_ms={k: median(r["warm_ms"][k] for r in rows) for k in ENGINES},
                process_median_ms={k: median(r["process_ms"][k] for r in rows) for k in (*ENGINES, "display")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    p.add_argument("--main-tree", type=Path)
    p.add_argument("--measure", type=Path, metavar="NEW_OUTPUT_DIR")
    opt = p.parse_args()
    leases = studio_fifo(opt.context)
    import run
    jobs = {job["id"]: job for job in sequence()["development"]}
    if not opt.measure:
        for name in SCENES:
            inputs(jobs[name], opt.context)
            ctx = Frame(jobs[name], 0, ROOT, ROOT, None, run.EXE, ROOT)
            ref = reference(ctx, opt.context, None)
            print(name, ref.key, len(ctx.boxes), "crops verified", preflight(jobs[name]).get("error", ""))
        return
    if not opt.main_tree:
        p.error("--measure needs --main-tree")
    out = opt.measure.resolve()
    trees = {"main": opt.main_tree.resolve(), "candidate": ROOT}
    refs = {k: revision(v) for k, v in trees.items()}
    check(refs["main"] != refs["candidate"], "identical revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", refs["main"], refs["candidate"]],
                   cwd=ROOT, check=True)
    out.mkdir(parents=True)
    scenes = {name: preflight(jobs[name]) for name in SCENES}
    results = dict(revisions=refs, scenes=scenes)
    write(out / "summary.json", results)
    if all(entry["status"] == "blocked" for entry in scenes.values()):
        return 1
    machine = run.machine_info(run.EXE)
    binaries = {k: build(v, out / k, k == "candidate") for k, v in trees.items()}
    hashes = {k: digest(v) for k, v in binaries.items()}
    check(refs == {k: revision(v) for k, v in trees.items()}, "source changed during build")
    assets = out / "inputs"
    (assets / "native").mkdir(parents=True)
    queue = leases.Queue(out, minimum=MINIMUM)
    results.update(host=machine, binaries=hashes)
    for name, entry in scenes.items():
        job, folder = jobs[name], out / name
        if entry["status"] == "blocked":
            print(name, "blocked", entry["error"], flush=True)
            continue
        folder.mkdir()
        try:
            inputs(job, opt.context, assets)
            ctx = Frame(job, 0, folder, folder, queue, run.EXE, assets)
            ref = reference(ctx, opt.context, machine)
            entry.update(reference=ref.key, reference_sha256=ctx.refhash, cap=job["cycles"])
            for index, seed in enumerate(job["seeds"]):
                check(hashes == {k: digest(v) for k, v in binaries.items()}, "binary changed")
                entry["rows"].append(measure(ctx, ref, binaries, folder, index, seed))
                write(out / "summary.json", results)
            entry.update(summary(entry["rows"], entry["seeds"]))
        except Exception as e:
            entry.update(status="incomplete", error=f"{type(e).__name__}: {e}")
        write(out / "summary.json", results)
        print(name, entry["status"], entry.get("error", ""), flush=True)
    return int(any(v["status"] != "pending_review" for v in results["scenes"].values()))


if __name__ == "__main__":
    sys.exit(main())
