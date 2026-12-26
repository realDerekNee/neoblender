"""Fresh 1080p project images, then independent opposite-order timing pairs on the same build."""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import time
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from studio.clients import Monitor
from studio.occupancy import check_timing

import projects as p
from engine import still_parity
from paired_instance import check_trace, check_pair
from plan import check, data, digest, regions, write
from release_policy import camera_plan, layer_samples
import raw_pair
import volume_camera

ROLES = ("cycles", "candidate")
OIDN = p.BLENDER.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
CONTEST = "external render, encode or compilation in lease"
FLAGS = dict(p.PACED, NB_REVIEW_GUARD_MS="100", NB_OIDN_LIB=str(OIDN))
FAULT = re.compile(r"NB_(?:REVIEW|OIDN)_LIMIT|out of budget|GPU (?:failed|hang|error|benchmark failed)|"
                   r"kIOGPU|InnocentVictim|ImpactingInteractivity|MTLCommandBufferError|device lost|"
                   r"hardware exception|out of GPU memory|Metal (?:command buffer error|retry)|"
                   r"retrying|CPU fallback|falling back|using CPU", re.I)


def product_flags(scene):
    # Preserve Phone's actual first-attempt settings. Remaining products
    # use smaller physical bands, without changing coverage or sampling.
    flags = FLAGS.copy()
    if scene in ("perfume_glass", "speaker_light"):
        flags["NB_CORE_TRACE_PATHS"] = "32768"
    return flags


def completed(meta, contested, *, audit_log=None):
    if audit_log is not None:
        check(meta["ticket"].endswith("-candidate") and not FAULT.search(audit_log),
              "invalid visual candidate receipt")
        audit = p.visual_receipt(audit_log)
    else:
        audit = {}
    if meta.get("observed_command_ms") is not None:
        p.check_peak(meta["observed_command_ms"], audit)
    check(meta["limit_s"] == 570 and 0 < meta["held"] < 570 and meta["device"] is False
          and not meta["events"] and meta["device_streak"] == 0 and not meta.get("watchdog")
          and "diagnostic_error" not in meta and not meta.get("interrupted"),
          "device failure, timeout or incomplete audit")
    cmd, = meta["commands"]
    check(cmd["rc"] == 0 and meta["take"] <= cmd["start"] < cmd["end"] <= meta["end"],
          "incomplete worker")
    expected = product_flags(meta["ticket"].split("-000-", 1)[0])
    check(all(cmd["flags"].get(k) == v for k, v in expected.items()), "changed worker safety policy")
    if contested:
        check(meta["valid"] is False and meta["error"] == "empty or contested ticket"
              and {name.lower() for _, name in meta["competitors"]} == {"ffmpeg"},
              "not isolated encoder contention")
    else:
        check(meta["valid"] is True and not meta["competitors"], "invalid ticket")


class SingleWorker:
    """Allow an otherwise successful still to finish evidence checks after ffmpeg contention."""
    def __init__(self, ticket, visual, *, visual_audit=False):
        check(not visual_audit or visual, "visual command policy cannot be timed")
        self.visual_audit = visual_audit
        self.ticket, self.visual = ticket, visual
        self.path, self.meta = ticket.path, ticket.meta

    def call(self, tag, args, env):
        check(not self.meta["commands"], "one worker per ticket")
        try:
            log = self.ticket.call(tag, args, env)
        except ValueError as exc:
            if not self.visual or str(exc) != CONTEST:
                raise
            cmd, = self.meta["commands"]
            check(cmd["rc"] == 0 and cmd["log"] == tag + ".log"
                  and {name.lower() for _, name in self.meta["competitors"]} == {"ffmpeg"},
                  "failed worker or non-encoder contention")
            log = (self.path / cmd["log"]).read_text()
        check(not FAULT.search(log), "GPU failure, limit or retry")
        if self.visual_audit:
            check(tag in ("post", "native"), "visual audit only for a candidate")
            p.visual_receipt(log)
        return log


def before_native(out, sample, seconds=570, *, interval=1.0, maximum=35):
    """Look for a low-load opening outside the lease. Never hold a place while waiting."""
    start = time.monotonic()
    samples = []
    while time.monotonic() - start < seconds:
        p.check_space(out)
        value = sample()
        check(0 <= value <= 100, "invalid GPU load")
        samples.append(value)
        if len(samples) >= 6 and max(samples[-6:]) <= maximum:
            return samples
        time.sleep(interval)
    receipt = out / ("busy.json" if not (out / "busy.json").exists() else "busy-unissued.json")
    write(receipt, dict(load_pct=samples, ticket_requested=False))
    raise TimeoutError("no quiet GPU window before candidate, no ticket requested")


def load_percent():
    detail = subprocess.check_output(['/usr/sbin/ioreg', '-r', '-c', 'AGXAccelerator', '-d', '1'], text=True)
    return int(re.search(r'"Device Utilization %"=(\d+)', detail)[1])


class SceneQueue(p.CheckedQueue):
    # An unissued arm already has its own capture record. One passive
    # admission check is enough, followed by the same in-lease check.
    def opening(self):
        return before_native(self.out, load_percent)

    @contextmanager
    def take(self, label):
        visual = self.report["phase"] == "capture"
        timed = self.report["phase"] == "timing" and label.endswith(("-cycles", "-candidate"))
        observe = visual and label.endswith("-candidate")
        if observe:
            # Cycles and scene export may have taken minutes. Recheck the
            # desktop now, before requesting a new place in the FIFO.
            self.report["pre_candidate_load_pct"] = self.opening()
        done = False
        try:
            with super().take(label) as t:
                with Monitor(self.out / (label+".jsonl")) if observe or timed else nullcontext():
                    if timed:
                        check(load_percent() <= 25, "timing cancelled before worker: GPU busy")
                    if observe:
                        check(load_percent() <= 35, "GPU busy again after FIFO, no worker started")
                    yield SingleWorker(t, visual)
                    done = True
        except ValueError as exc:
            if not done or not visual or str(exc) != "empty or contested ticket":
                raise
            contested = True
        else:
            contested = False
        path = t.path / "lease.json"
        meta = data(path)
        completed(meta, contested)
        cmd, = meta["commands"]
        check(meta["ticket"] == label and meta["files"][cmd["log"]] == digest(t.path / cmd["log"]),
              "inconsistent ticket log")
        entry = dict(sha256=digest(path), contested=contested)
        if timed:
            monitor = self.out / (label+".jsonl")
            entry.update(quiet_window=check_timing(monitor, meta), observations_sha256=digest(monitor))
        self.report["tickets"][label] = entry


def quiet_pair(a, b, elapsed):
    """Reject busy readings, new/departed clients and resets. Not a GPU clock adjustment."""
    u, first = a
    v, second = b
    if min(u, v) < 0 or max(u, v) > 25 or first.keys() != second.keys() or not first or elapsed <= 0:
        return False
    increments = [second[k] - first[k] for k in first]
    return min(increments) >= 0 and sum(increments) <= elapsed / 4


class UnissuedQueue(SceneQueue):
    """Ask for the first ticket only during a measured gap, then recheck on acquisition."""
    def opening(self):
        from studio.load import sample
        check(not list((self.out / "tickets").glob("*-candidate*")), "candidate already claimed")
        first_wait = self.out / "busy.json"
        evidence = data(first_wait) if first_wait.exists() else data(self.out / "summary.json").get("stop", {})
        if evidence.get("ticket_requested") is not False:
            previous = self.out / "preflight-monitor" / "lease.json"
            check(previous.is_file() and digest(previous) == evidence.get("sha256"), "missing preflight record")
            failed = data(previous)
            check(failed["error"] == "expected a 100 to 200 ms polling interval" and failed["commands"] == []
                  and failed["device"] is False and not failed["events"] and not failed["competitors"]
                  and failed["ticket"] == evidence["ticket"], "previous worker or GPU event")
        check(not (self.out / "first-opening.json").exists(), "already evaluated this admission")
        lease = p.studio_fifo(self.context)
        since = time.monotonic()
        record = []
        while time.monotonic() - since < 720:
            p.check_space(self.out)
            if lease.competitors():
                time.sleep(.4)
                continue
            a = sample()
            mark = time.monotonic_ns()
            record.append(a[0])
            time.sleep(.2)
            if a[0] > 25:
                continue
            b = sample()
            elapsed = time.monotonic_ns() - mark
            record.append(b[0])
            if quiet_pair(a, b, elapsed) and not lease.competitors():
                evidence = dict(load_pct=record, elapsed_ns=elapsed, client_delta=sum(b[1].values())-sum(a[1].values()),
                                wait_s=time.monotonic()-since, requested=True)
                write(self.out / "first-opening.json", evidence)
                return record
        write(self.out / "first-opening.json", dict(load_pct=record, wait_s=time.monotonic()-since, requested=False))
        raise TimeoutError("no quiet GPU window before candidate, no ticket requested")

    def __init__(self, context, out):
        super().__init__(context, out)
        self.context = context


def stopped(out, exc):
    """Device and command limits take priority over an external encoder."""
    if (out / "busy.json").exists() and not list((out / "tickets").glob("*-candidate")):
        return dict(kind="busy_before_launch", ticket_requested=False, replay=False, sha256=digest(out / "busy.json"))
    path = max((out / "tickets").glob("*/lease.json"), key=lambda x: x.stat().st_mtime_ns, default=None)
    if path is None:
        return dict(kind="preflight", replay=False)
    meta = data(path)
    commands = meta.get("commands", [])
    evidence = dict(ticket=meta["ticket"], sha256=digest(path), replay=False,
                    rc=[c.get("rc") for c in commands], competitors=meta.get("competitors", []))
    if not commands and str(exc) == "GPU busy again after FIFO, no worker started":
        return dict(evidence, kind="busy_before_launch")
    if meta.get("watchdog"):
        return dict(evidence, kind="watchdog")
    for cmd in commands:
        log = path.parent / cmd["log"]
        if log.is_file() and (hit := FAULT.search(log.read_text(errors="replace"))):
            return dict(evidence, kind="gpu_failure", marker=hit[0])
    if meta.get("device") or meta.get("events") or "diagnostic_error" in meta:
        kind = "device_or_audit_failure"
    elif "GB" in str(exc) or "disk" in str(exc) or "scratch space" in str(exc):
        kind = "disk_floor"
    elif not commands and meta.get("error") == "busy before first command":
        kind = "busy_before_launch"
    elif (meta.get("error") in (CONTEST, "empty or contested ticket")
          and {k.lower() for _, k in evidence["competitors"]} == {"ffmpeg"} and evidence["rc"] == [0]):
        kind = "ffmpeg_contention"
    else:
        kind = "worker_or_evidence_failure"
    return dict(evidence, kind=kind)


def prepare_worker(root, scratch, report):
    # Present only the selected candidate to the shared worker layout.
    side = root / "candidate" if (root / "candidate/instanced").is_file() else root
    check(side.name != "main", "expected the candidate artifact")
    staging = scratch / "artifacts"
    staging.mkdir()
    (staging / "candidate").symlink_to(side, target_is_directory=True)
    huge = p.worker(staging, scratch, report)
    report["binary"]["path"] = str(side / "instanced")
    if report.get("scene") in ("spring", "junk-shop", "racing-car", "lone-monk"):
        check(report["binary"]["sha256"] != "95d6044cc6cb6c86c73a42015e1e0d4e2588b320e22a2f9237a83f78e905cb2f",
              "do not replay the previous instanced command-limit failure")
    if report["phase"] == "capture":
        # The R26 paired worker hard-codes a three-frame sweep. Limit only
        # the disposable copy's expected repetition count. All sampling,
        # denoising, transport and frame checks remain in the worker.
        path = huge / "project.py"
        src = path.read_text()
        guard = 'else (job.get("timing_samples", 32), 3))'
        check(src.count(guard) == 1, "unexpected Cycles worker protocol")
        path.write_text(src.replace(guard, 'else (job.get("timing_samples", 32), 1))'))
    report["cycles_worker_sha256"] = digest(huge / "project.py")
    return huge


def sampling(trace, t, cap, seed, count):
    check_trace(trace, t, cap, seed)
    check(trace["denoiser"] == "metal_oidn" and trace["denoise_guides"]
          and trace["noisy_guides"] is False and trace["guide_prefilter"] == "accurate"
          and trace["guide_normal"] == "camera_forward_z" and trace["reconstructed_guides"]
          and trace["shared_filter"] is False and trace["shared_film"]
          and not any(trace.get(k) for k in ("optical_tree", "optical_reconstruction", "filter_isolated",
                                            "variance_filter", "primary_match", "guide_contrast")),
          "changed instanced guide or filtering policy")
    a = trace["adaptive"]
    check(a["estimator"] == "cycles_half" and a["filter"] == "inverse_cdf" and a["detail"] == "oidn"
          and a["tile"] == 1 and len(a["frames"]) == count and trace["sample_group"] in (1, 2, 4)
          and np.float32(a["target"]) == np.float32(t["adaptive_threshold"]), "wrong adaptive camera")
    means = []
    for frame in a["frames"]:
        mean = volume_camera.verify(dict(frame, estimator=a["estimator"]), *t["res"], cap,
                                    sampling=dict(t, samples=cap))
        used = [i for i, n in enumerate(frame["histogram"]) if n]
        check(frame["pilot"] == a["pilot"] and abs(mean - frame["mean"]) < 1e-9
              and (min(used), max(used)) == (frame["min"], frame["max"])
              and all(i % trace["sample_group"] == 0 for i in used), "inconsistent adaptive statistics")
        means.append(mean)
    return dict(cap=cap, pilot=a["pilot"], can_stop_early=a["pilot"] < cap, means=means,
                denoiser=trace["denoiser"], guide_prefilter=trace["guide_prefilter"])


def check_post(control, post, seed, count, *, audit=None):
    t = dict(control["transport"], samples=p.CAP)
    check(all(post[k] == control[k] for k in ("configured", "project_device", "version"))
          and all(post[k] == t[k] for k in ("view", "look", "exposure", "gamma", "camera", "frame"))
          and len(post["rows"]) == count, "different camera, view, compositor or frame count")
    layers = {name: n for name, active, n in t["layers"] if active}
    if t["compositor"]:
        check(all(post[k].keys() == layers.keys() for k in ("layer_traces", "layer_samples", "layer_passes")),
              "missing compositor layer")
        traces = post["layer_traces"]
    else:
        name, = layers
        traces = {name: post["trace"]}
    details = {}
    for name, trace in traces.items():
        cap = layer_samples(post.get("layer_mode", "USE"), p.CAP, layers[name])
        check(not t["compositor"] or cap == post["layer_samples"][name], "layer override mismatch")
        details[name] = sampling(trace, t, cap, seed, count)
        if count == 3:
            details[name].update(denoise_ms=trace["denoise_ms"], trace_ms=trace["trace_ms"])
    peak = still_parity.metal_max([tr["metal_commands"] for tr in traces.values()])
    p.check_peak(peak, (audit or {}) if count == 1 else {})
    if count == 3:
        check_pair(control, post, p.CAP, seed, True, True, True)
    return dict(layers=details, actual_mean_spp={k: v["means"] for k, v in details.items()},
                trace_peak_ms=peak)


class Still(p.Project):
    def cycles_film(self, ticket, seed, count):
        row = self.bg(ticket, "cycles", self.huge / "project.py",
                      dict(src=str(self.source), backend="cycles", rigs=False, debug=False,
                           dest=str(self.temp), compositor="project", sweep=f"{p.CAP}:{seed}:{count}",
                           cycles_control=True, unified=True, cycles_protocol=p.cycles_policy.POLICY,
                           timing_samples=p.CAP, reference=False))
        result = self.accept_cycles(row, seed)
        self.summary["transport"] = row["transport"]
        return result

    def neo_film(self, ticket, seed, count, dest):
        t = dict(self.control["transport"], samples=p.CAP)
        cap, guides = camera_plan(t)
        check(cap == p.CAP and guides and t["use_denoising"], "wrong sample or OIDN plan")
        script = self.huge / ("composite.py" if t["compositor"] else "plain_output.py")
        post = self.bg(ticket, "post", script, dict(
            live=True, live_shared=True, denoise=True, guides=True, uniform=True, sampling_profile=t,
            use_denoising=True, seed=seed, width=self.w, spp=cap, count=count, layer_sources=self.layers,
            source=next(iter(self.layers.values())), out=str(dest), compositor="project"))
        receipt = check_post(self.control, post, seed, count, audit=self.command_guard)
        receipt["command_guard"] = self.command_guard
        if count == 3:
            receipt["phases"] = [r["phases_ms"] for r in post["rows"]]
        return [r["ms"] for r in post["rows"]], post["rows"][-1]["sha"], receipt

    def collect(self, folder, role, seed, index, arm):
        count = 1 if self.summary["phase"] == "capture" else 3
        label = f"{self.label}-{index}-{role}"
        arm.update(ticket=label, status="incomplete", timing_valid=False)
        out = folder / role
        out.mkdir()
        self.temp = self.scratch / f"{index}-{role}"
        self.temp.mkdir()
        self.cfg["scratch"] = self.env["TMPDIR"] = str(self.temp)
        stem = self.temp / (f"{p.CAP}-{seed}" if role == "cycles" else str(count-1))
        try:
            with self.queue.take(label) as ticket:
                if role == "cycles":
                    times, sha, info = self.cycles_film(ticket, seed, count)
                else:
                    check_build(self.summary)
                    times, sha, info = self.neo_film(ticket, seed, count, self.temp)
        finally:
            for ext in (".png", ".rgb"):
                src = stem.with_suffix(ext)
                if src.is_file():
                    src.replace(out / ("frame" + ext))
        check(len(times) == count and all(np.isfinite(x) and x > 0 for x in times), "missing frames")
        pixels = p.read(out / "frame.rgb", self.shape, sha)
        with Image.open(out / "frame.png") as im:
            check(im.format == "PNG" and im.mode == "RGB" and im.size == (self.w, self.h), "invalid displayed film")
            im.load()
        arm.update(rgb_sha256=sha, png_sha256=digest(out / "frame.png"), controls=info)
        if hasattr(self, "ref"):
            arm["linear"] = p.score(pixels, self.ref)
        if count == 3:
            cmd, = ticket.meta["commands"]
            arm.update(status="measured", raw_ms=times, first_ms=times[0], warm_ms=p.warm(times),
                       process_ms=1000 * (cmd["end"] - cmd["start"]), timing_valid=True)
        else:
            arm.update(status="captured", contested=self.summary["tickets"][label]["contested"])
        shutil.rmtree(self.temp)


def inspect_images(ctx, folder, row):
    pictures = {}
    for role in ROLES:
        with Image.open(folder / role / "frame.png") as im:
            pictures[role] = np.asarray(im.convert("RGB"))
    neo, cy = pictures["candidate"], pictures["cycles"]
    row["candidate_vs_cycles"] = dict(display_psnr_db=raw_pair.display_psnr(neo, cy)["db"],
                                      display_mae=float(np.abs(neo.astype(float) - cy).mean()))
    if hasattr(ctx, "ref"):
        from quality import crop_results
        ref = ctx.summary["reference"]
        check(digest(Path(ref["png"])) == ref["display_sha256"], "changed independent reference")
        with Image.open(ref["png"]) as im:
            pictures["reference"] = np.asarray(im.convert("RGB"))
        crops = row["crops"] = crop_results(ctx.boxes, neo, cy, pictures["reference"])
        a, b = (row["arms"][role]["linear"] for role in ("candidate", "cycles"))
        row["linear_pass"] = p.passes(a, b) and a["nrmse_pct"] <= b["nrmse_pct"]
        row["quality"] = row["linear_pass"] and all(c["passed"] for c in crops)
    else:
        ctx.boxes = regions(ctx.job, cy)
        row["quality"] = None
    # No resampling. Each crop uses the same rectangle in every column.
    col = max(box[3] for box in ctx.boxes) + 8
    sheet = Image.new("RGB", (col * len(pictures), sum(b[4]+26 for b in ctx.boxes)), "#161a21")
    draw = ImageDraw.Draw(sheet)
    y0 = 0
    for i, (_, x, y, w, h) in enumerate(ctx.boxes, 1):
        for j, (name, pixels) in enumerate(pictures.items()):
            draw.text((col*j+2, y0+2), f"{i} {name} 100%", fill="white")
            sheet.paste(Image.fromarray(pixels[y:y+h, x:x+w]), (col*j, y0+20))
        y0 += h+26
    sheet.save(folder / "detail-100.png")
    row.update(boxes=ctx.boxes, detail_sha256=digest(folder / "detail-100.png"))


def check_build(report):
    binary = Path(report["binary"]["path"])
    check(digest(binary) == report["binary"]["sha256"] and digest(p.BLENDER) == report["blender_sha256"]
          and digest(OIDN) == report["oidn_sha256"], "worker changed")
    if report["bulk_mesh"]:
        check(digest(binary.parent / "libnbmesh.dylib") == report["mesh_sha256"], "mesh helper changed")


def registration(opt, ctx):
    job = ctx.job
    root = opt.context / "cycles-references-v2" / job["id"]
    if not list(root.glob("5.3.0-02f0899d78e3/000/*/manifest.json")):
        return dict(status="missing", reason="no converged independent pair")
    ref = p.setup_reference(ctx, opt.context)
    path = Path(ref["png"])
    parts = data(path.with_name("reference.json"))["samples"]
    check(sum(part[3] for part in parts) >= p.CAP*4 and not set(ctx.target["seeds"]) & {x[0] for x in parts},
          "short or overlapping reference")
    return dict(ref, samples=parts, display_sha256=digest(path))


def eligible(capture, report):
    doc = data(capture / "summary.json")
    check(doc["phase"] == "capture" and doc["status"] == "captured" and len(doc["rounds"]) == 1
          and doc["reference"].get("convergence", {}).get("above_floor") is True, "no verified capture and reference")
    for k in ("scene", "target", "cap", "inputs", "binary", "bulk_mesh", "mesh_sha256", "revisions",
              "reference", "flags", "blender_sha256", "oidn_sha256", "workers"):
        check(report.get(k) == doc.get(k), "different capture and timing setting: " + k)
    for label, proof in doc["tickets"].items():
        folder = capture / "tickets" / label
        check(re.fullmatch(re.escape(doc["scene"]) + r"-000-(?:export\d+|1-(?:cycles|candidate))", label)
              and folder.parent == capture / "tickets" and folder.resolve() == folder
              and digest(folder / "lease.json") == proof["sha256"], "changed capture ticket")
        meta = data(folder / "lease.json")
        completed(meta, proof["contested"])
        cmd, = meta["commands"]
        check(meta["ticket"] == label and digest(folder / cmd["log"]) == meta["files"][cmd["log"]],
              "changed capture log")
    row, = doc["rounds"]
    check(row["seed"] == doc["target"]["seeds"][0] and row["order"] == list(ROLES)
          and set(doc["tickets"]) == {f"{doc['scene']}-000-1-{r}" for r in ROLES} |
          {f"{doc['scene']}-000-export{i}" for i, (_, active, _) in enumerate(doc["transport"]["layers"]) if active},
          "incomplete capture tickets")
    for role in ROLES:
        arm = row["arms"][role]
        check(arm["ticket"] in doc["tickets"] and arm["status"] == "captured", "incomplete capture")
        for ext in ("png", "rgb"):
            check(digest(capture / f"round-1/{role}/frame.{ext}") == arm[ext+"_sha256"], "changed capture film")
    report["capture_sha256"] = digest(capture / "summary.json")
    # Anchor controls only. Timing workers must create fresh films and clocks.
    report["saved_camera"], report["registry"] = doc["saved_camera"], doc["registry"]
    return doc["transport"]


def run(opt, out, scratch, report):
    for _ in capture_stages(opt, out, scratch, report):
        pass


def capture_stages(opt, out, scratch, report):
    """Yield once outside any lease, only between capture arms. Never reuse timing data."""
    job = p.SCENES[opt.scene]
    ctx = Still(job, 0, out, scratch, None, p.BLENDER, scratch)
    ctx.summary, ctx.scratch = report, scratch
    ctx.target = report["target"] = p.TARGETS[opt.scene]
    src, report["inputs"] = p.project(opt.context, job, scratch)
    ctx.source, ctx.cfg["blend"] = src, str(src)
    ctx.env.update(FLAGS, NB_INSTANCED_ARCHIVES=str(scratch / "archives"), NB_CACHE_DIR=str(scratch / "cache"))
    ctx.huge = prepare_worker(opt.artifacts, scratch, report)
    report.update(source=job["source"], blender_sha256=digest(p.BLENDER), oidn_sha256=digest(OIDN),
                  flags=FLAGS, workers={s.name: digest(s) for s in
                  (p.HUGE / "project.py", p.HUGE / "instanced.py", p.HUGE / "composite.py",
                   p.HUGE / "plain_output.py", p.HUGE / "live_film.py", p.HERE / "projects_camera.py")})
    report["reference"] = registration(opt, ctx)
    timing = opt.phase == "timing"
    expected = eligible(out.parent / "capture", report) if timing else None
    check_build(report)
    ctx.queue = SceneQueue(opt.context, out)
    ctx.queue.report = report
    seed, = ctx.target["seeds"]
    orders = [ROLES, ROLES[::-1]] if timing else [ROLES]
    for index, order in enumerate(orders, 1):
        folder = out / f"round-{index}"
        folder.mkdir()
        row = dict(seed=seed, order=order, arms={}, quality=None)
        report["rounds"].append(row)
        for role in order:
            p.check_space(out)
            check_build(report)
            write(out / "summary.json", report)
            if role == "candidate" and not hasattr(ctx, "layers"):
                ctx.temp = scratch
                ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(scratch)
                ctx.capture()
                for i, path in enumerate(ctx.layers.values()):
                    for name in ("native.json", "controls.json"):
                        shutil.copyfile(Path(path) / name, out / f"layer-{i}-{name}")
            if not timing and role == "candidate":
                write(out / "summary.json", report)
                yield ctx
            arm = row["arms"][role] = {}
            ctx.collect(folder, role, seed, index, arm)
            if role == "cycles":
                if expected is not None:
                    check(ctx.control["transport"] == expected, "different Cycles project controls")
                else:
                    expected = ctx.control["transport"]
            write(out / "summary.json", report)
        p.check_space(out)
        inspect_images(ctx, folder, row)
        write(out / "summary.json", report)
    if timing:
        report["median_ms"] = {role: {k: statistics.median(r["arms"][role][k] for r in report["rounds"])
                                      for k in ("first_ms", "warm_ms", "process_ms")} for role in ROLES}
    report["status"] = "measured" if timing else "captured"
    report["quality"] = all(r["quality"] for r in report["rounds"]) if hasattr(ctx, "ref") else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=sorted(p.SCENES), required=True)
    parser.add_argument("--phase", choices=("capture", "timing"), default="capture")
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--offline", action="store_true", help="read only the input and reference registration")
    opt = parser.parse_args()
    opt.context = opt.context.resolve()
    if opt.offline:
        job = p.SCENES[opt.scene]
        _, files = p.project(opt.context, job, None)
        ctx = Still(job, 0, p.ROOT, p.ROOT, None, p.BLENDER, p.ROOT)
        ctx.target = p.TARGETS[opt.scene]
        ref = registration(opt, ctx)
        print(opt.scene, len(files), "inputs", ctx.target["res"], ref["status"], ref.get("convergence"))
        return
    if not opt.batch or not opt.artifacts or not opt.artifacts.is_absolute():
        parser.error("expected --artifacts ABS --batch ABS")
    opt.artifacts, opt.batch = opt.artifacts.resolve(), opt.batch.resolve()
    out = opt.batch / opt.scene / opt.phase
    check(not out.is_relative_to(opt.context) and not out.parent.is_symlink(), "unexpected output location")
    if opt.phase == "timing":
        capture = data(out.parent / "capture/summary.json")
        check(capture.get("status") == "captured" and
              capture["reference"].get("convergence", {}).get("above_floor") is True,
              "no captured pair or independent reference above 40 dB")
    p.check_space(opt.batch if opt.batch.exists() else opt.batch.parent)
    out.mkdir(parents=True)  # Exclusive reservation survives interruption. No resume or replay.
    report = dict(scene=opt.scene, phase=opt.phase, status="incomplete", cap=p.CAP, rounds=[], tickets={},
                  scope="Independent visual and timing passes. No automatic speed or parity verdict.")
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix=".scratch-") as scratch:
            run(opt, out, Path(scratch), report)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}", stop=stopped(out, exc))
        print(opt.scene, "stopped", report["stop"], flush=True)
        raise
    finally:
        write(out / "summary.json", report)
    print(opt.scene, report["status"], report["quality"], out, flush=True)


if __name__ == "__main__":
    main()
