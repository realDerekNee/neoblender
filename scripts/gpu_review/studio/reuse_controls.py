"""One diagnostic frame from a changed candidate against a sealed Studio-2 Cycles control.

Use --offline first. With no --artifacts it validates only the previous inputs;
with a package it also checks the new worker. No launch, FIFO or desktop reads
in either preflight. A live run reserves batch/scene/capture exactly once.
"""
import argparse
from contextlib import contextmanager, nullcontext
import ctypes
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import product_stills as prod
import project_stills as s
import projects as p
from plan import check, data, digest, write
from verify_ci import CONTEXT, verify_package

PHONE = "phone_dark"
SCENES = ("spring", "junk-shop", "classroom", "monster", PHONE)
REVISION = "cbc69aa5f42baf4c7f320fc04a5f502c4f1a36a0"
EVIDENCE = "56df4b57868e87a1a790df6b16e32018d3e15ca1d49de2aff0fffb765ab24e95"


def member(root, name):
    file = root / name
    check(not Path(name).is_absolute() and ".." not in Path(name).parts
          and file.resolve() == file and file.is_file(), "missing or aliased member: " + name)
    return file


def copy_checked(src, dest, sha, *, geometry=False):
    """Separate inodes. APFS clonefile fails closed instead of copying GB on unsupported volumes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    p.check_space(dest.parent)
    if geometry:
        clone = ctypes.CDLL(None, use_errno=True).clonefile
        clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        clone.restype = ctypes.c_int
        if clone(os.fsencode(src), os.fsencode(dest), 1):  # CLONE_NOFOLLOW
            raise OSError(ctypes.get_errno(), "geometry needs an APFS clone on the same volume")
    else:
        check(shutil.disk_usage(dest.parent).free >= p.FLOOR + src.stat().st_size, "disk floor")
        with src.open("rb") as reader, dest.open("xb") as writer:
            while block := reader.read(1024 * 1024):
                p.check_space(dest.parent)
                writer.write(block)
    check(not dest.is_symlink() and digest(dest) == sha, "changed copy: " + dest.name)
    p.check_space(dest.parent)


def prior_stop(meta, log, expected):
    cmd, = meta["commands"]
    check(meta["limit_s"] == 570 and 0 < meta["held"] < 570 and meta["valid"] is False
          and meta["device"] is False and not meta["events"] and meta["device_streak"] == 0
          and not meta["competitors"] and not meta.get("interrupted") and not meta.get("watchdog")
          and "diagnostic_error" not in meta and cmd["rc"] in (1, 91)
          and meta["take"] <= cmd["start"] < cmd["end"] <= meta["end"]
          and 100 <= expected < 250 and s.FAULT.findall(log) == ["NB_REVIEW_LIMIT"]
          and re.findall(r"^NB_REVIEW_LIMIT ms=([\d.]+) status=4$", log, re.M) == [f"{expected:.6f}"],
          "not a completed command at the old audit threshold")


def fresh(report, previous):
    sha = report.get("revision") or report["revisions"]["candidate"]
    check(re.fullmatch("[a-f0-9]{40}", sha) and sha != REVISION and report["binary"]["sha256"] != previous,
          "do not replay the previous revision or worker")


def control(opt):
    """Anchor the original capture, its stopped worker, and every reusable file."""
    scene = opt.scene
    folder = opt.source / scene / "capture"
    base = scene + "-000-"
    label = base + "1-cycles"
    failed = base + "1-candidate"
    evidence = member(opt.source, "evidence/verified.json")
    check(digest(evidence) == EVIDENCE, "unrecognized control batch")
    pin, = [r for r in data(evidence) if r["scene"] == scene]
    raw = member(folder, "summary.json")
    check(digest(raw) == pin["meta"], "changed source record")
    old = data(raw)
    stop = old["stop"]
    check(old["scene"] == scene and old["phase"] == "capture" and old["status"] == "stopped"
          and (old.get("revision") or old["revisions"]["candidate"]) == pin["revision"] == REVISION
          and old["target"] == pin["target"] and old["binary"]["sha256"] == pin["binary"]
          and old["flags"] == s.product_flags(scene) and stop["ticket"] == failed
          and stop["kind"] == "gpu_failure" and stop["marker"] == "NB_REVIEW_LIMIT"
          and stop["sha256"] == pin["lease"] and stop["replay"] is False
          and not any((folder / "round-1/candidate").glob("frame.*")), "not the sealed stopped worker")
    s.check_build(old)
    row, = old["rounds"]
    cy = row["arms"]["cycles"]
    check(row["seed"] == old["target"]["seeds"][0] and cy["status"] == "captured"
          and cy["ticket"] == label and not cy["timing_valid"] and not cy["contested"]
          and all(cy[k] == v for k, v in pin["cycles"].items()), "wrong Cycles control")
    check(set(old["tickets"]) == {label, label + "-display" if scene == PHONE else base + "export0"},
          "unexpected source tickets")
    files = {}
    for tag, proof in {**old["tickets"], failed: stop}.items():
        name = "tickets/" + tag + "/"
        path = member(folder, name + "lease.json")
        check(digest(path) == proof["sha256"], "changed ticket")
        meta = data(path)
        cmd, = meta["commands"]
        check(meta["ticket"] == tag and cmd["log"] in meta["files"], "wrong ticket")
        for file, sha in meta["files"].items():
            check(Path(file).name == file and digest(member(folder, name + file)) == sha, "changed ticket file")
        log = (path.parent / cmd["log"]).read_text()
        if tag == failed:
            prior_stop(meta, log, pin["command"]["ms"])
            continue
        check(not proof["contested"] and not s.FAULT.search(log), "invalid prior control")
        s.completed(meta, False)
        files[name + "lease.json"] = proof["sha256"]
        files.update({name + k: v for k, v in meta["files"].items()})
    for ext in ("rgb", "png"):
        name = "round-1/cycles/frame." + ext
        check(digest(member(folder, name)) == cy[ext + "_sha256"], "changed control film")
        files[name] = cy[ext + "_sha256"]
    home = opt.inputs / ("unstarted-" + scene.removesuffix("_dark"))
    script = "spring-admission.py" if scene == "spring" else "start.py"
    check(digest(member(home, script)) == old["admission"]["script"], "changed input registration")
    geometry = {}
    if scene != PHONE:
        index = member(home, "inputs.json")
        check(digest(index) == old["admission"]["data"], "changed geometry manifest")
        manifest = data(index)
        check(manifest["receipts"] == {k: v for k, v in files.items() if k.startswith("tickets/")},
              "different export receipts")
        geometry = manifest["geometry"]
        check(geometry["layer0/corners.bin"] == pin["corner_sha256"], "unregistered vertices")
        for name, sha in geometry.items():
            check(name.startswith("layer0/") and digest(member(home, name)) == sha, "changed geometry " + name)
        for part in ("controls.json", "native.json"):
            name = "layer-0-" + part
            check(digest(member(folder, name)) == geometry["layer0/" + part], "different geometry metadata")
            files[name] = geometry["layer0/" + part]
    return old, folder, files, home, geometry


class VisualQueue(p.CheckedQueue):
    """Keep FIFO ownership and watchdog. No separate utilization gate for an untimed image."""
    @contextmanager
    def take(self, label):
        report = self.report
        native = report["scene"] + "-000-1-candidate"
        observe = label == native
        check(report["phase"] == "capture" and report["visual_audit"] is True
              and label not in report["tickets"] and (observe or (
                  report["scene"] == PHONE and label == native + "-display" and native in report["tickets"])),
              "only the new candidate and its display may be requested once")
        done = False
        try:
            with super().take(label) as t:
                with s.Monitor(self.out / (label + ".jsonl"), interval=.15) if observe else nullcontext():
                    yield s.SingleWorker(t, True, visual_audit=observe)
                    done = True
        except ValueError as exc:
            if not done or str(exc) != "empty or contested ticket":
                raise
            contested = True
        else:
            contested = False
        lease = t.path / "lease.json"
        meta = data(lease)
        cmd, = meta["commands"]
        log = member(t.path, cmd["log"])
        check(meta["ticket"] == label and meta["files"][cmd["log"]] == digest(log), "changed worker log")
        s.completed(meta, contested, audit_log=log.read_text() if observe else None)
        proof = report["tickets"][label] = dict(sha256=digest(lease), contested=contested)
        if observe:
            proof.update(observations_sha256=digest(self.out / (label + ".jsonl")))


def package(root, report, old):
    revision = member(root, "candidate/revision").read_text().strip()
    run = member(root, "toolchain.txt").read_text().split()[0]
    manifest = verify_package(SimpleNamespace(artifacts=root, candidate=revision, run=run), candidate_only=True)
    binary = Path(report["binary"]["path"])
    fresh(report, old["binary"]["sha256"])
    check((report.get("revision") or report["revisions"]["candidate"]) == revision and
          manifest["files"]["candidate/" + binary.name] == report["binary"]["sha256"], "changed build")
    raw = binary.read_bytes()
    check(all(token in raw for token in (b"NB_REVIEW_POLICY", b"NB_REVIEW_SLOW", b"NB_REVIEW_AUDIT",
                                         b"NB_REVIEW_STAGE", b"NB_REVIEW_CLOCK")), "missing diagnostic audit")
    report.update(package_sha256=digest(root / "SHA256SUMS"), run=run)
    s.check_build(report)


def prepare(opt, out, scratch, ctl, report):
    old, src, files, home, geometry = ctl
    original, = old["rounds"]
    seed = original["seed"]
    cycles = dict(original["arms"]["cycles"], reused=True)
    row = dict(seed=seed, order=["candidate"], arms=dict(cycles=cycles), quality=None)
    report.update(scene=opt.scene, phase="capture", visual_audit=True, status="incomplete",
                  scope="One new diagnostic candidate. Prior Cycles control. No timing or speed claims.",
                  flags=s.product_flags(opt.scene), blender_sha256=digest(p.BLENDER), oidn_sha256=digest(s.OIDN),
                  saved_camera=old["saved_camera"], transport=old["transport"], tickets=dict(old["tickets"]),
                  rounds=[row], timing_valid=False, replay=False,
                  control_origin=dict(revision=REVISION, summary_sha256=digest(src / "summary.json"),
                                      verified_sha256=EVIDENCE, prior_stop_lease_sha256=old["stop"]["sha256"],
                                      geometry_manifest=old["admission"].get("data"), tickets=sorted(old["tickets"])))
    cy = data(src / "tickets" / cycles["ticket"] / "cycles.json")
    if opt.scene == PHONE:
        ctx = prod.setup(PHONE, CONTEXT, scratch, report, offline=opt.offline)
        ctx.pose = report["saved_camera"]
        workers = [prod.HERE / "blender_job.py", p.HERE / "products_pose.py", p.HERE / "product_visual.py",
                   p.HERE / "product_stills.py"]
        report["cycles_worker_sha256"] = digest(prod.cycles_script(scratch, 1))
        sha, info = cy["rgb_sha256"], prod.visual.bind_control(ctx, cy, seed)
        if opt.artifacts:
            binary = prod.binary_at(opt.artifacts)
            report.update(binary=dict(path=str(binary), sha256=digest(binary)), bulk_mesh=False,
                          revision=(binary.parent / "revision").read_text().strip())
    else:
        job = p.SCENES[opt.scene]
        ctx = s.Still(job, 0, out, scratch, None, p.BLENDER, scratch)
        ctx.summary, ctx.scratch = report, scratch
        ctx.target = report["target"] = p.TARGETS[opt.scene]
        ctx.source, report["inputs"] = p.project(CONTEXT, job, None if opt.offline else scratch)
        ctx.cfg["blend"] = str(ctx.source)
        ctx.env.update(s.FLAGS, NB_INSTANCED_ARCHIVES=str(scratch / "archives"), NB_CACHE_DIR=str(scratch / "cache"))
        workers = [p.HUGE / f for f in ("project.py", "instanced.py", "composite.py",
                                         "plain_output.py", "live_film.py")] + [p.HERE / "projects_camera.py"]
        report.update(source=job["source"], cap=p.CAP,
                      reference=s.registration(SimpleNamespace(context=CONTEXT, scene=opt.scene), ctx))
        _, sha, info = ctx.accept_cycles(cy, seed)
        layer, = [name for name, active, _ in ctx.transport["layers"] if active]
        ctx.layers = {layer: str(scratch / "layer0")}
        if opt.artifacts:
            ctx.huge = s.prepare_worker(opt.artifacts, scratch, report)
            check(report["bulk_mesh"] == old["bulk_mesh"], "changed mesh import policy")
    report["workers"] = {file.name: digest(file) for file in workers}
    # product_visual.py also checks the new audit receipts. The embedded Cycles worker,
    # pose hook and product configuration must still be byte-identical.
    check(all(sha256 == old["workers"][k] for k, sha256 in report["workers"].items()
              if k != "product_visual.py"), "changed source workers")
    for k in ("target", "inputs", "reference", "cap", "flags", "blender_sha256", "oidn_sha256"):
        check(old[k] == report[k], "changed control: " + k)
    check(cy["transport"] == old["transport"] and sha == cycles["rgb_sha256"] and info == cycles["controls"]
          and cy["transport"]["devices"] == ["Apple M5 Max (GPU - 40 cores)"]
          and cy["transport"]["rt"] == "ON" and cy["transport"]["backend"] == "GPU", "changed Cycles camera")
    if "cycles_worker_sha256" in report:
        check(report["cycles_worker_sha256"] == old["cycles_worker_sha256"], "different Cycles worker")
    if hasattr(ctx, "ref"):
        pixels = p.read(src / "round-1/cycles/frame.rgb", ctx.shape, sha)
        cycles["linear"] = p.score(pixels, ctx.ref)
    if opt.artifacts:
        package(opt.artifacts, report, old)
        for name, sha256 in geometry.items():
            copy_checked(member(home, name), scratch / name, sha256, geometry=True)
    if not opt.offline:
        for name, sha256 in files.items():
            copy_checked(member(src, name), out / name, sha256)
    return ctx


def capture(ctx, out, report):
    ctx.queue = VisualQueue(CONTEXT, out)
    ctx.queue.report = report
    row, = report["rounds"]
    folder = out / "round-1"
    arm = row["arms"]["candidate"] = dict(status="incomplete", timing_valid=False)
    p.check_space(out)
    write(out / "summary.json", report)
    if report["scene"] == PHONE:
        prod.collect(ctx, folder, row["seed"], "candidate", 1, 1, None, arm)
        prod.compare_images(ctx, folder, row)
    else:
        ctx.collect(folder, "candidate", row["seed"], 1, arm)
        s.inspect_images(ctx, folder, row)
    p.check_space(out)
    report.update(status="captured", quality=row["quality"])


def stopped(out, exc):
    # Copied controls never own a new failure. Preserve higher-priority hardware,
    # watchdog and audit errors even if the operator also received a busy notice.
    if not list((out / "tickets").glob("*-candidate*/lease.json")):
        return dict(kind="preflight", ticket_requested=False, replay=False)
    result = s.stopped(out, exc)
    if result["kind"] == "worker_or_evidence_failure":
        ticket = out / "tickets" / result["ticket"]
        meta = data(ticket / "lease.json")
        for cmd in meta["commands"]:
            log = ticket / cmd["log"]
            if (log.is_file() and digest(log) == meta["files"].get(cmd["log"])
                    and re.search(r"^NB_REVIEW_BUSY ", log.read_text(errors="replace"), re.M)):
                result.update(kind="pressure_stop", marker="NB_REVIEW_BUSY")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "batch", "inputs", "artifacts"):
        parser.add_argument("--" + field, type=Path, required=field != "artifacts")
    parser.add_argument("--scene", choices=SCENES + ("phone",), required=True)
    parser.add_argument("--offline", action="store_true")
    opt = parser.parse_args()
    if opt.scene == "phone":
        opt.scene = PHONE
    check(opt.artifacts or opt.offline, "a new verified candidate package is required")
    roots = [opt.source, opt.inputs, CONTEXT] + ([opt.artifacts] if opt.artifacts else [])
    check(all(d.is_absolute() and d.resolve() == d and d.is_dir() for d in roots), "absolute source roots required")
    out = opt.batch / opt.scene / "capture"
    check(out.is_absolute() and out.resolve() == out and not out.exists()
          and all(not opt.batch.is_relative_to(d) and not d.is_relative_to(opt.batch) for d in roots),
          "use a new, independent batch directory; never replay a ticket")
    parent = next(d for d in out.parents if d.is_dir())
    p.check_space(parent)
    report = {}
    ctl = control(opt)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".prepared-") as tmp:
        if opt.offline:
            prepare(opt, Path(tmp), Path(tmp), ctl, report)
            print(opt.scene, "verified control", report["rounds"][0]["arms"]["cycles"]["rgb_sha256"],
                  "package", report.get("package_sha256", "not supplied"), flush=True)
            return
        out.mkdir(parents=True, exist_ok=False)
        try:
            ctx = prepare(opt, out, Path(tmp), ctl, report)
            capture(ctx, out, report)
        except BaseException as exc:
            report.update(status="stopped", error=str(exc), stop=stopped(out, exc))
            raise
        finally:
            write(out / "summary.json", report)
    print(opt.scene, report["status"], "untimed", out, flush=True)


if __name__ == "__main__":
    main()
