"""Run one archived project on the Studio, with fresh, guarded Blender and Neo workers."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image

from compare import (Frame, HUGE, PACED, ROOT, check, data, digest, jsonlines, passes,
                     read, reference, score, sequence, studio_fifo, warm, write)
from engine import cycles_policy
from inventory import controls, expected_inputs

HERE = Path(__file__).resolve().parent
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
FLOOR = 4_000_000_000
CAP = 96  # At Blender 5.3's 0.01, a cap of 32 cannot exercise adaptive stopping.
SCENES = {j["id"]: j for j in sequence()["development"] if j["backend"] == "instance"}
TARGETS = data(HERE / "scenes.json")
VISUAL_SCENES = set(SCENES) - {"classroom", "monster"}


def check_space(folder):
    check(shutil.disk_usage(folder).free >= FLOOR, "less than 4 GB free, stop this scene")


class DiskGuard:
    """Use Ticket.call's worker monitor hook, including its process-group cleanup."""
    def __init__(self, folder):
        self.folder = folder
        self.active = None

    def attach(self, tag, pid):
        check_space(self.folder)
        self.active = pid

    def wait(self, proc, timeout):
        check_space(self.folder)
        proc.wait(timeout=min(timeout, .25))


class CheckedQueue:
    def __init__(self, context, out):
        self.queue = studio_fifo(context).Queue(out, minimum=FLOOR)
        self.out = out

    @contextmanager
    def take(self, label):
        with self.queue.take(label) as ticket:
            check(ticket.memory is None, "unexpected registered monitor")
            ticket.memory = DiskGuard(self.out)
            try:
                yield ticket
                check_space(self.out)
            finally:
                ticket.memory = None


def expanded(context, job):
    wt = context.parent / ".worktrees"
    prod = wt / "neoblender-production/target/scenes"
    name = job["id"]
    # R3's junk.blend is the splash screen, not the registered benchmark.
    return {
        "spring": wt / "neoblender-huge-scenes/target/huge/r3/assets/spring.blend",
        "classroom": prod / "classroom/classroom.blend",
        "monster": prod / Path(job["source"]).name,
        "barcelona-pavilion": prod / "3d/pavillon_barcelone_v1.2.blend",
        "racing-car": context / "scene-racing-car/x/splash-pokedstudio.blend",
        "scanlands": context / "scene-scanlands/blender-3.3-splash.blend",
    }.get(name)


def project(context, job, scratch):
    """Read a sealed source in place or extract only this project's registered files."""
    files = expected_inputs(job, data(ROOT / "bench/unified/assets.json"))
    source = expanded(context, job)
    if source and source.is_file():
        for name, sha in files.items():
            other = Path(name).relative_to(Path(job["source"]).parent)
            path = source if name == job["source"] else source.parent / other
            check(digest(path) == sha, "changed project member " + name)
        return source, files
    with zipfile.ZipFile(context / "R22-inputs.zip") as archive:
        for name, sha in files.items():
            check(".." not in Path(name).parts and name.startswith("projects/" + job["id"] + "/"),
                  "invalid project member")
            with archive.open("inputs/" + name) as src:
                if scratch is None:
                    actual = hashlib.file_digest(src, "sha256").hexdigest()
                else:
                    path = scratch / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    check(shutil.disk_usage(scratch).free >= FLOOR + archive.getinfo("inputs/" + name).file_size,
                          "insufficient disk for input")
                    with path.open("xb") as dest:
                        while block := src.read(2 ** 20):
                            check_space(scratch)
                            dest.write(block)
                    actual = digest(path)
                check(actual == sha, "archive mismatch " + name)
    return (scratch / job["source"] if scratch else None), files


def worker(artifacts, scratch, summary):
    """Resolve LiveFilm's fixed relative paths in an isolated worker directory."""
    root = scratch / "worker"
    huge = root / "bench/huge"
    first = root / "bench/first_frame"
    release = root / "target/release"
    for folder in (huge, first, release / "examples"):
        folder.mkdir(parents=True)
    for path in HUGE.glob("*.py"):
        shutil.copyfile(path, huge / path.name)
    (huge / "bridge").symlink_to(HUGE / "bridge", target_is_directory=True)
    (root / "bench/integrated").symlink_to(ROOT / "bench/integrated", target_is_directory=True)
    # mesh_displacement imports surface_maps relative to its worker copy.
    (root / "bench/production").symlink_to(ROOT / "bench/production", target_is_directory=True)
    shutil.copyfile(ROOT / "bench/first_frame/bulk_mesh.py", first / "bulk_mesh.py")
    binary = artifacts / "candidate/instanced"
    check(os.access(binary, os.X_OK), "candidate/instanced is absent or not executable")
    raw = binary.read_bytes()
    check(all(s in raw for s in (b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT")),
          "requires a CI instanced binary with the command limit linked in")
    (release / "examples/instanced").symlink_to(binary)
    summary["binary"] = dict(path=str(binary), sha256=digest(binary))
    summary["revisions"] = {role: (artifacts / role / "revision").read_text().strip()
                            for role in ("main", "candidate") if (artifacts / role / "revision").is_file()}
    # Main's libnbplanes exports nb_unpack_film, not nb_unpack_planes. Use the
    # standard NumPy unpacker until the CI artifact has the matching ABI.
    mesh = artifacts / "candidate/libnbmesh.dylib"
    summary["bulk_mesh"] = mesh.is_file()
    if mesh.is_file():
        (release / mesh.name).symlink_to(mesh)
        summary["mesh_sha256"] = digest(mesh)
    summary["unpack"] = "numpy"
    return huge


def camera_control(row, target):
    observed = controls(row)
    changed = [k for k, v in observed.items() if target[k] != v]
    check(not changed, "project controls differ: " + ", ".join(changed))


def visual_receipt(log):
    """One guarded process for one diagnostic film. Never authorize a timing run."""
    check(not re.search(r"NB_(?:REVIEW_(?:LIMIT|BUSY)|OIDN_LIMIT)", log), "Metal command stop")
    # Validate both the process-level summary and every individual slow command.
    def records(key, pattern):
        token = "NB_REVIEW_" + key
        matches = re.findall(r"^" + token + " " + pattern + "$", log, re.M)
        check(len(matches) == log.count(token), "invalid " + token)
        return matches

    devices = records("DEVICE", r"rt=1 limit_ms=100 name=(.+) registry=([1-9]\d*)")
    policy = records("POLICY", r"audit_ms=100 hard_ms=250")
    commands = records("COMMANDS", r"count=([1-9]\d*) peak_ms=(\d+\.\d+) submitted=([1-9]\d*)")
    audit = records("AUDIT", r"slow=(\d+)")
    check(len(devices) == len(policy) == len(commands) == len(audit) == 1, "missing visual audit guard")
    count, peak, submitted = commands[0]
    slow = records("SLOW", r"i=([1-9]\d*) ms=(\d+\.\d+)")
    stages = records("STAGE", r"i=([1-9]\d*) label=.* ms=(\d+\.\d+)")
    clocks = records("CLOCK", r"pid=[1-9]\d* i=([1-9]\d*) start=([\d.]+) end=([\d.]+) completed_ns=(\d+)")
    check(count == submitted and 0 < float(peak) < 250
          and len(slow) == len(dict(slow)) == int(audit[0])
          and len(stages) == len(dict(stages)) == len(clocks)
          and {i for i, *_ in clocks} == set(dict(stages))
          and all(int(i) <= int(count) and 0 < float(ms) <= float(peak) for i, ms in stages)
          and dict(slow) == {i: ms for i, ms in stages if float(ms) >= 100}
          and ((not slow and float(peak) < 100) or (slow and max(float(ms) for _, ms in slow) == float(peak))),
          "incomplete visual command audit")
    marked = dict(slow)
    for i, start, end, completed in clocks:
        if i in marked:
            check(0 < float(start) < float(end) and round(float(end) * 1e9) <= int(completed)
                  and abs(1000 * (float(end) - float(start)) - float(marked[i])) < .001,
                  "inconsistent slow command clock")
    return dict(hard_ms=250, slow=len(slow), peak_ms=float(peak))


def check_peak(ms, receipt):
    """A visual exception must also be covered by the process-level peak."""
    check(0 < ms < 100 or (receipt.get("slow") and receipt.get("hard_ms") == 250
          and 100 <= ms < 250 and ms <= receipt["peak_ms"] + .001), "Metal command over budget")


def guard(log, layers, devices, *, visual_audit=False):
    check("NB_REVIEW_LIMIT" not in log and "NB_OIDN_LIMIT" not in log, "Metal command guard tripped")
    gpu = re.findall(r"NB_REVIEW_DEVICE rt=1 limit_ms=100(?:\.0+)? name=([^\n]+?) registry=([1-9]\d*)", log)
    commands = re.findall(r"NB_REVIEW_COMMANDS count=(\d+) peak_ms=([\d.]+) submitted=(\d+)", log)
    check(log.count("NB_REVIEW_DEVICE") == log.count("NB_REVIEW_COMMANDS") == layers
          and len(gpu) == len(commands) == layers and len(devices) == 1
          and len({registry for _, registry in gpu}) == 1
          and all(devices[0].split(" (GPU", 1)[0] == dev.strip() for dev, _ in gpu),
          "missing guard or GPU model mismatch")
    audit = visual_receipt(log) if visual_audit else {}
    check(all(int(n) > 0 and int(n) == int(submitted) and 0 < float(ms) < audit.get("hard_ms", 100)
              for n, ms, submitted in commands), "invalid command guard receipt")
    return dict(device=gpu[0][0], registry=gpu[0][1], rt=True, count=sum(int(n) for n, _, _ in commands),
                submitted=sum(int(n) for _, _, n in commands),
                peak_ms=max(float(ms) for _, ms, _ in commands), limit_ms=100) | audit


class Project(Frame):
    def bg(self, ticket, tag, script, opts, hook=None):
        if tag in ("capture", "post"):
            script = self.huge / script.name
        if tag == "capture":
            opts = dict(opts, bulk_mesh=self.summary["bulk_mesh"])
        row = super().bg(ticket, tag, script, opts, HERE / "projects_camera.py")
        log = (ticket.path / (tag + ".log")).read_text(errors="replace")
        camera, = jsonlines(log, "REVIEW_CAMERA ")
        check(camera == self.summary.setdefault("saved_camera", camera), "saved camera changed")
        check(camera["camera"] == self.target["camera"] and camera["frame"] == self.target["frame"],
              "wrong project camera or frame")
        if tag == "post":
            self.command_guard = guard(log, len(self.layers), self.transport["devices"],
                                       visual_audit=self.summary.get("visual_audit") is True
                                       and self.summary["phase"] == "capture" and opts["count"] == 1)
            registry = self.command_guard["registry"]
            check(registry == self.summary.setdefault("registry", registry), "changed Neo GPU registry")
        return row

    def timed_cycles(self, ticket, seed):
        row = self.bg(ticket, "cycles", HUGE / "project.py",
                      dict(src=str(self.source), backend="cycles", rigs=False, debug=False,
                           dest=str(self.temp), compositor="project", sweep=f"{CAP}:{seed}:3",
                           cycles_control=True, unified=True, cycles_protocol=cycles_policy.POLICY,
                           timing_samples=CAP, reference=False))
        return self.accept_cycles(row, seed)

    def accept_cycles(self, row, seed):
        t = row["transport"]
        check(row["blender"] == "5.3.0" and row["version"] == "02f0899d78e3" and row["persistent"]
              and t["backend"] == "GPU" and t["rt"] == "ON" and len(t["devices"]) == 1,
              "wrong Cycles mode")
        cycles_policy.check_project(t, row["sampling"], False)
        camera_control(t, self.target)
        self.bind_transport({k: row[k] for k in ("version", "configured", "project_device", "transport")})
        film, = row["rows"]
        check((film["seed"], film["spp"]) == (seed, CAP), "wrong Cycles seed or cap")
        self.control = row
        return film["ms"], film["rgb_sha256"], dict(
            devices=t["devices"], sampling=row["sampling"], actual_mean_spp=None,
            project_device=row["project_device"], missing_inputs=row["project"]["missing"])

    def timed_neo(self, ticket, seed):
        _, sha, times, means, peak = self.instanced(ticket, seed, self.control)
        check(peak < 100, "Metal command over 100 ms")
        post = data(ticket.path / "post.json")
        traces = post.get("layer_traces") or {"Combined": post["trace"]}
        return times, sha, dict(
            actual_mean_spp=means, command_guard=self.command_guard, trace_peak_ms=peak,
            layers={k: dict(denoise_ms=tr["denoise_ms"], trace_ms=tr["trace_ms"],
                            denoiser=tr["denoiser"], pilot=tr["adaptive"]["pilot"],
                            cap=tr["spp"], can_stop_early=tr["adaptive"]["pilot"] < tr["spp"]) for k, tr in traces.items()},
            phases=[r["phases_ms"] for r in post["rows"]])

    def arm(self, folder, role, seed, index, receipt):
        label = f"{self.label}-{index}-{role}"
        receipt.update(ticket=label, role=role, status="incomplete")
        dest = folder / role
        self.temp = self.scratch / f"{index}-{role}"
        dest.mkdir()
        self.temp.mkdir()
        self.cfg["scratch"] = self.env["TMPDIR"] = str(self.temp)
        if role == "cycles":
            stem = self.temp / f"{CAP}-{seed}"
            fn = self.timed_cycles
        else:
            parent = self.temp / f"post-{seed}" if self.transport["compositor"] else self.temp
            stem = parent / "2"
            fn = self.timed_neo
        try:
            with self.queue.take(label) as t:
                times, sha, info = fn(t, seed)
        finally:
            # Preserve even unverified films if an audit fails after rendering.
            for ext in (".png", ".rgb"):
                src = stem.with_suffix(ext)
                if src.is_file():
                    src.replace(dest / ("frame" + ext))
            if role == "candidate" and not (dest / "frame.png").exists():
                for i in (1, 0):
                    partial = stem.parent / f"{i}.png"
                    if partial.is_file():
                        partial.replace(dest / f"partial-{i}.png")
                        break
        cmd, = t.meta["commands"]
        png, rgb = dest / "frame.png", dest / "frame.rgb"
        receipt.update(raw_ms=times, first_ms=times[0], warm_ms=warm(times),
                       process_ms=1000 * (cmd["end"] - cmd["start"]), controls=info,
                       png_sha256=digest(png), rgb_sha256=sha)
        pixels = read(rgb, self.shape, sha)
        if hasattr(self, "ref"):
            receipt["linear"] = score(pixels, self.ref)
        receipt["status"] = "measured"
        print(role, "first/warm ms", times[0], receipt["warm_ms"], flush=True)
        shutil.rmtree(self.temp)  # Only this arm's newly created staging directory.


def setup_reference(ctx, context):
    name = ctx.job["id"]
    root = context / "cycles-references-v2" / name
    if name == "lone-monk" and not list(root.glob("5.3.0-02f0899d78e3/000/*/manifest.json")):
        return dict(status="missing", reason="no complete independent v2 pair")
    ref = reference(ctx, context, None)
    camera_control(ctx.transport, TARGETS[name])
    return dict(status="verified", key=ref.key, sha256=ctx.refhash,
                png=str(ref.folder / "reference.png"), convergence=ctx.psnr["full"])


def details(ctx, folder, ref, panel=None):
    from quality import crop_results
    triple = []
    for path in (folder / "candidate/frame.png", folder / "cycles/frame.png", Path(ref["png"])):
        with Image.open(path) as image:
            check(image.mode == "RGB" and image.size == (ctx.w, ctx.h) and image.format == "PNG",
                  "bad display film")
            triple.append(np.array(image))
    return crop_results(ctx.boxes, *triple, panel=panel or folder / "detail.png")


def contested_cycles(source, scene):
    """Read the failed ticket without taking a lease or changing any original files."""
    name = f"{scene}-000-1-cycles"
    ticket = source / "tickets" / name
    film = source / "round-1/cycles"
    check(scene in VISUAL_SCENES and source.name == scene and source.resolve() == source,
          "expected the original instanced project directory")
    check(list(source.parent.glob(f"*/tickets/{scene}-000-*")) == [ticket]
          and {p.name for p in source.iterdir()} == {"round-1", "summary.json", "tickets"}
          and list((source / "round-1").iterdir()) == [film]
          and list((source / "tickets").iterdir()) == [ticket]
          and {p.name for p in ticket.iterdir()} == {"cycles.log", "lease.json"}
          and {p.name for p in film.iterdir()} == {"frame.png", "frame.rgb"}, "another attempt or output exists")
    paths = [source / "summary.json", ticket / "lease.json", ticket / "cycles.log",
             film / "frame.png", film / "frame.rgb"]
    check(all(p.is_file() and p.resolve() == p for p in paths), "unexpected evidence link")
    hashes = {str(p.relative_to(source)): digest(p) for p in paths}
    old = data(source / "summary.json")
    lease = data(ticket / "lease.json")
    seed, = TARGETS[scene]["seeds"]
    error = "external render, encode or compilation in lease"
    check(old["scene"] == scene and old["cap"] == CAP and old["target"] == TARGETS[scene]
          and old["main"]["status"] == "blocked" and "capture_bytes" not in old and "registry" not in old
          and old["status"] == "stopped" and old["error"] == "ValueError: " + error
          and old["rounds"] == [dict(order=["cycles", "candidate"], seed=seed, quality=None,
                                     arms={"cycles": dict(ticket=name, role="cycles", status="incomplete")})],
          "not the stopped first Cycles arm")
    check(lease["ticket"] == name and lease["valid"] is False and lease["device"] is False
          and lease["events"] == [] and lease["device_streak"] == 0 and lease["error"] == error
          and lease["limit_s"] == 570 and 0 < lease["held"] < 570 and "watchdog" not in lease
          and not lease.get("interrupted") and lease["competitors"]
          and all(proc == "ffmpeg" for _, proc in lease["competitors"]), "not isolated ffmpeg contention")
    command, = lease["commands"]
    args = json.loads(command["argv"][-1])
    check(command["rc"] == 0 and command["log"] == "cycles.log" and command["argv"][0] == str(BLENDER)
          and old["start"] <= lease["take"] <= command["start"] < command["end"] <= lease["end"] <= old["end"]
          and all(command["flags"].get(k) == v for k, v in dict(PACED, NB_REVIEW_GUARD_MS="100").items())
          and command["argv"][-3] == str(HUGE / "project.py") and args["src"] == args["blend"] == old["source"]
          and Path(args["dest"]).parents[1] == source and args["backend"] == "cycles"
          and args["reference"] is False and args["sweep"] == f"{CAP}:{seed}:3" and args["timing_samples"] == CAP
          and args["cycles_protocol"] == cycles_policy.POLICY, "different Cycles command or batch")
    path = ticket / "cycles.log"
    check(path.resolve() == path and lease["files"] == {"cycles.log": digest(path)}, "changed Cycles log")
    log = path.read_text()
    check("UNIFIED_BLENDER_02f0899d78e3" in log.splitlines()
          and not re.search(r"NB_REVIEW_LIMIT|NB_OIDN_LIMIT|kIOGPU|GPU (error|hang|failed|benchmark failed)|"
                            r"MTLCommandBufferError|InnocentVictim|ImpactingInteractivity|hardware exception|"
                            r"Metal (command buffer error|retry)|device lost|CPU fallback|falling back|retrying|"
                            r"out of GPU memory", log, re.I),
          "wrong Blender build or GPU failure in Cycles log")
    camera, = jsonlines(log, "REVIEW_CAMERA ")
    result, = jsonlines(log, "RESULT ")
    frame, = result["rows"]
    warm(frame["ms"])  # Validate completeness only. Never export an elapsed time for this arm.
    check(frame["seed"] == seed and frame["spp"] == CAP
          and camera["camera"] == old["target"]["camera"] and camera["frame"] == old["target"]["frame"]
          and jsonlines(log, "TRANSPORT ") == [result["transport"]]
          and re.findall(r"^FRAME .*$", log, re.M) == [f"FRAME {CAP} {seed} {ms}" for ms in frame["ms"]],
          "wrong frame, camera or controls")
    w, h = old["target"]["res"]
    read(film / "frame.rgb", (h, w, 3), frame["rgb_sha256"])
    with Image.open(film / "frame.png") as img:
        check(img.format == "PNG" and img.size == (w, h) and img.mode == "RGB", "invalid Cycles PNG")
        img.verify()
    return old, result, camera, hashes


def visual_control(ctx, original, incident, dest):
    old, result, camera, hashes = incident
    # Archive-backed projects are re-extracted under a new private directory.
    # The registered member digests identify the source across those paths.
    for key in ("inputs", "reference", "revisions", "binary", "blender_sha256",
                "oidn_sha256", "mesh_sha256", "bulk_mesh", "unpack"):
        check(ctx.summary.get(key) == old.get(key), "changed project input or build " + key)
    check(all(digest(original / key) == sha for key, sha in hashes.items()), "original evidence changed")
    seed, = ctx.target["seeds"]
    _, sha, controls = ctx.accept_cycles(result, seed)
    # Only the image and sampling settings survive. Leave the contested ticket
    # and all of its clocks in place, outside the new ticket directory.
    dest.mkdir()
    png = dest / "frame.png"
    shutil.copyfile(original / "round-1/cycles/frame.png", png)
    check(digest(png) == hashes["round-1/cycles/frame.png"], "Cycles PNG changed during copy")
    ctx.summary.update(saved_camera=camera, contested_sha256=hashes, visual_only=True,
                       scope="Visual diagnostic only. Original Cycles lease contested by ffmpeg. "
                             "No Cycles clocks, paired quality verdict or speed comparison.")
    return dict(old["rounds"][0]["arms"]["cycles"], timing_valid=False, reason="ffmpeg contention",
                controls=controls, png_sha256=digest(png), rgb_sha256=sha)


def measure(opt, out, scratch, report, incident=None):
    name = opt.scene
    check(incident is None or (name in VISUAL_SCENES and opt.rounds == 1), "invalid candidate-only request")
    job = SCENES[name]
    exe = BLENDER
    oidn = exe.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
    report.update(blender_sha256=digest(exe), oidn_sha256=digest(oidn))
    queue = CheckedQueue(opt.context, out)
    src, report["inputs"] = project(opt.context, job, scratch)
    ctx = Project(job, 0, out, scratch, queue, exe, scratch)
    ctx.target = report["target"] = TARGETS[name]
    ctx.summary, ctx.scratch = report, scratch
    ctx.source, ctx.cfg["blend"] = src, str(src)
    ctx.huge = worker(opt.artifacts, scratch, report)
    ctx.env.update(PACED, NB_REVIEW_GUARD_MS="100", NB_OIDN_LIB=str(oidn),
                   NB_INSTANCED_ARCHIVES=str(scratch / "archives"))
    report["reference"] = setup_reference(ctx, opt.context)
    report["source"] = str(src)
    seed, = ctx.target["seeds"]
    for index in range(1, opt.rounds + 1):
        folder = out / f"round-{index}"
        folder.mkdir()
        order = ("cycles", "candidate") if index == 1 else ("candidate", "cycles")
        row = dict(order=order, seed=seed, arms={}, quality=None)
        report["rounds"].append(row)
        for role in order:
            if incident is not None and role == "cycles":
                row["arms"][role] = visual_control(ctx, opt.diagnostic_after_contested_cycles,
                                                   incident, folder / role)
                write(out / "summary.json", report)
                continue
            if role == "candidate" and not hasattr(ctx, "layers"):
                ctx.temp = scratch
                ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(scratch)
                ctx.capture()
                report["capture_bytes"] = sum(p.stat().st_size for path in ctx.layers.values()
                                              for p in Path(path).rglob("*") if p.is_file())
                for i, path in enumerate(ctx.layers.values()):
                    for fn in ("native.json", "controls.json"):
                        shutil.copyfile(Path(path) / fn, out / f"layer-{i}-{fn}")
            receipt = row["arms"][role] = {}
            ctx.arm(folder, role, seed, index, receipt)
            write(out / "summary.json", report)
        arms = row["arms"]
        if incident is None and hasattr(ctx, "ref"):
            row["linear_pass"] = passes(arms["candidate"]["linear"], arms["cycles"]["linear"])
            row["crops"] = details(ctx, folder, report["reference"])
            row["quality"] = row["linear_pass"] and all(crop["passed"] for crop in row["crops"])
        write(out / "summary.json", report)
    report["status"] = "diagnostic"
    if incident is not None:
        return
    report["median_ms"] = {
        role: {key: statistics.median(r["arms"][role][key] for r in report["rounds"])
               for key in ("first_ms", "warm_ms", "process_ms")} for role in ("candidate", "cycles")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, choices=(1, 2))
    parser.add_argument("--diagnostic-after-contested-cycles", type=Path, metavar="ORIGINAL_PROJECT_DIR",
                        help="only the unattempted instanced candidate after first-arm ffmpeg contention")
    parser.add_argument("--offline", action="store_true", help="verify input and v2 data without a ticket")
    opt = parser.parse_args()
    opt.context = opt.context.resolve()
    incident = None
    if source := opt.diagnostic_after_contested_cycles:
        if opt.scene not in VISUAL_SCENES or opt.rounds == 2:
            parser.error("contested diagnostic requires round one of an instanced project")
        source = opt.diagnostic_after_contested_cycles = source.resolve()
        expected = source.with_name(opt.scene + "-diagnostic")
        if opt.out and opt.out.resolve() != expected:
            parser.error("use the sibling SCENE-diagnostic directory for the one permitted attempt")
        # The exclusive out.mkdir() below reserves this one destination even
        # on interruption or GPU failure. Never replay an existing attempt.
        check(not expected.exists() and not expected.is_symlink(), "diagnostic already attempted")
        opt.out, opt.rounds = expected, 1
        incident = contested_cycles(source, opt.scene)
    opt.rounds = opt.rounds or 2
    if opt.offline:
        job = SCENES[opt.scene]
        source, files = project(opt.context, job, None)
        frame = Project(job, 0, ROOT, ROOT, None, None, ROOT)
        reference_info = setup_reference(frame, opt.context)
        print(opt.scene, source or "archive", len(files), reference_info)
        if incident:
            check(incident[0]["reference"] == reference_info and incident[0]["inputs"] == files,
                  "different project or reference")
            frame.target = TARGETS[opt.scene]
            frame.accept_cycles(incident[1], frame.target["seeds"][0])
            print("Verified the contested visual control. No ticket taken.")
        return
    if not opt.artifacts or not opt.artifacts.is_absolute() or not opt.out:
        parser.error("--artifacts ABS --out NEW_DIR required")
    out = opt.out.resolve()
    check_space(out.parent)
    out.mkdir()
    report = dict(scene=opt.scene, status="incomplete", cap=CAP, rounds=[], start=time.time(),
                  main=dict(status="blocked", reason="no live adaptive instanced film or guided OIDN"),
                  scope="diagnostic, no ratio. Cycles has no per-command telemetry")
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix=".scratch-") as scratch:
            measure(opt, out, Path(scratch), report, incident)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["end"] = time.time()
        write(out / "summary.json", report)


if __name__ == "__main__":
    main()
