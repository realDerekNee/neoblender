"""Fresh 720p product pairs. Acquisition and timing use different tickets and output folders."""
import argparse
import os
from pathlib import Path
import statistics
import tempfile

from PIL import Image, ImageDraw
import numpy as np

import compare
import products
import product_visual as visual
import project_stills as stills
from engine import cycles_policy
from plan import HERE, check, data, digest, regions, write
from projects import BLENDER, check_space
import raw_pair
import reference_cache

ROLES = stills.ROLES
OLD_BENCH = "23497e1bf4f42d5509457b7671266982b3bf9421281f22b094d03e0b9d5d4307"


def product_flags(scene):
    # Preserve Phone's actual first-attempt settings. Remaining products
    # use smaller physical bands, without changing coverage or sampling.
    flags = stills.FLAGS.copy()
    if scene in ("perfume_glass", "speaker_light"):
        flags["NB_CORE_TRACE_PATHS"] = "32768"
    return flags


def binary_at(root):
    side = root / "candidate" if (root / "candidate/gpu_bench").is_file() else root
    binary = side / "gpu_bench"
    check(side.name != "main" and binary.resolve() == binary and binary.is_file() and os.access(binary, os.X_OK),
          "expected candidate/gpu_bench")
    raw = binary.read_bytes()
    check(all(token in raw for token in (b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT",
                                         b"BENCH_HOT", b"CAMERA_RECEIPT")), "missing guarded linear camera build")
    check(digest(binary) != OLD_BENCH, "do not replay the previous failed GPU build")
    return binary


def reference(ctx, original, job, context):
    """A UI sample cap may change. FOV, pixel grid and color settings must still match exactly."""
    root = context / "cycles-references-v2"
    matches = []
    for path in (root / job["id"]).glob("5.3.0-02f0899d78e3/000/*/manifest.json"):
        keys = data(path)["keys"]
        if keys["settings"]["size"] == job["size"]:
            matches.append((path, keys["studio"]))
    if not matches:
        return dict(status="missing", reason="no same-resolution independent v2 pair")
    (path, machine), = matches
    entry = reference_cache.Entry(root, ctx, machine)
    check(entry.manifest == path, "different v2 registration")
    boxes = products.perfume_boxes(original, job) if job["id"] == "perfume_glass" else None
    entry.load(ctx, registered=boxes)
    doc = data(entry.folder / "reference.json")
    parts = doc["samples"]
    check(ctx.transport["res"] == job["size"] and ctx.transport["saved"] == ctx.cfg["saved"]
          and sum(part[3] for part in parts) >= 4*job["cycles"]
          and not set(job["seeds"]) & {part[0] for part in parts}, "short, different or overlapping reference")
    return dict(status="verified", key=entry.key, sha256=ctx.refhash, samples=parts, convergence=ctx.psnr["full"],
                png=str(entry.folder / "reference.png"), display_sha256=doc["display"], manifest_sha256=digest(path))


def setup(scene, context, scratch, report, offline=False):
    original, job = products.jobs(scene)
    registration = original if original["size"] == job["size"] else job
    assets = scratch / "inputs"
    if not offline:
        (assets / "native").mkdir(parents=True)
    compare.inputs(job, context, None if offline else assets)
    ctx = products.ProductFrame(registration, 0, scratch, scratch, None, BLENDER, assets)
    ctx.summary = report
    ctx.cache_root = scratch / "cache"
    report.update(cap=job["cycles"], target=dict(res=job["size"], frame=0, view="AgX", seeds=job["seeds"]),
                  inputs={job[k]: job[k+"_sha256"] for k in ("source", "blend")})
    report["reference"] = reference(ctx, original, job, context)
    ctx.job, ctx.cfg["cycles"] = job, job["cycles"]
    check(compare.preflight(job)["status"] != "blocked", "cap cannot exercise adaptive stopping")
    ctx.env.update(product_flags(job["id"]))
    return ctx


def cycles_script(scratch, count):
    original = HERE / "blender_job.py"
    if count == 3:
        return original
    # Allow one frame in the private worker only. Keep the entire Cycles
    # settings, Metal selection, sample-range and transport checks intact.
    text = original.read_text()
    guard = 'if is_ref else (job["cycles"],3))'
    check(count == 1 and text.count(guard) == 1, "unexpected product worker protocol")
    (scratch / "integrated").symlink_to(HERE.parent / "integrated", target_is_directory=True)
    script = scratch / "unified/blender_job.py"
    script.parent.mkdir()
    script.write_text(text.replace(guard, 'if is_ref else (job["cycles"],1))'))
    return script


def cycles(ctx, ticket, dest, seed, count, script):
    cap = ctx.job["cycles"]
    row = ctx.bg(ticket, "cycles", script, dict(task="cycles", dest=str(dest), reference=False,
                 range=[seed, cap, 0, cap], runs=count, cycles_protocol=cycles_policy.POLICY))
    t = row["transport"]
    check(t["backend"] == "GPU" and t["rt"] == "ON" and len(t["devices"]) == 1 and t["persistent"]
          and t["res"] == ctx.job["size"] and t["saved"] == ctx.cfg["saved"] and t["view"]["view"] == "AgX"
          and t["view"]["frame"] == 0 and not ctx.pose["transparent"] and not ctx.pose["compositor"],
          "unexpected Cycles transport, view or layers")
    info = visual.bind_control(ctx, row, seed)
    check(len(row["ms"]) == count and all(np.isfinite(x) and x > 0 for x in row["ms"]), "incomplete Cycles worker")
    ctx.summary.update(transport=t, saved_camera=ctx.pose)
    return row["rgb_sha256"], info, row["ms"]


def candidate(ctx, ticket, dest, seed, count, binary):
    if count == 1:
        args, env = visual.neo_command(ctx, "candidate", binary, seed, count)
        log = ticket.call("native", args, env)
        path, guard = visual.check_neo(ctx, "candidate", log, seed, count, args[-1])
        info = dict(command_guard=guard, actual_mean_spp=guard["actual_mean_spp"], sampling=ctx.sampling,
                    denoiser="oidn-quality-metal")
        sha, times = digest(path), None
    else:
        path, sha, times, means, receipt = ctx.native(compare.CandidateTicket(ticket, binary), seed)
        log = (ticket.path / "native.log").read_text()
        guard = ctx.guard(log, ctx.transport["devices"])
        check(receipt["max_command_ms"] < 100 and compare.serial_receipt(log) <= 20, "Metal budget exceeded")
        info = compare.neo_receipt(receipt["result"], receipt["hot"], ctx.sampling, means["Combined"], None)
        info.update(command_guard=guard)
    ctx.summary["registry"] = guard["registry"]
    path.replace(dest)
    return sha, info, times


def collect(ctx, folder, seed, role, index, count, script, arm):
    report = ctx.summary
    label = f"{ctx.label}-{index}-{role}"
    arm.update(ticket=label, status="incomplete", timing_valid=False)
    ctx.temp = ctx.out = folder / role
    ctx.temp.mkdir()
    ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(ctx.temp)
    rgb, png = ctx.temp / "frame.rgb", ctx.temp / "frame.png"
    with ctx.queue.take(label) as ticket:
        stills.check_build(report)
        for name, expected in report["inputs"].items():
            check(digest(ctx.source.parents[1] / name) == expected, "changed product input")
        if role == "cycles":
            sha, info, times = cycles(ctx, ticket, rgb, seed, count, script)
        else:
            with compare.worker_home(ctx, ctx.cache_root / str(index)):
                sha, info, times = candidate(ctx, ticket, rgb, seed, count, Path(report["binary"]["path"]))
    pixels = compare.read(rgb, ctx.shape, sha)
    arm.update(rgb_sha256=sha, controls=info)
    if hasattr(ctx, "ref"):
        arm["linear"] = compare.score(pixels, ctx.ref)
    # Save each film before launching the next renderer. A subsequent
    # failure must never require another GPU command to rescue this image.
    display = label + "-display"
    with ctx.queue.take(display) as t:
        check(digest(rgb) == sha, "changed film before display")
        ctx.display(t, "display", [("frame", rgb)])
    with Image.open(png) as image:
        check(image.format == "PNG" and image.mode == "RGB" and image.size == (ctx.w, ctx.h), "wrong display")
        image.load()
    check(digest(rgb) == sha, "changed linear film")
    arm.update(display_ticket=display, png_sha256=digest(png))
    if count == 3:
        cmd, = ticket.meta["commands"]
        arm.update(status="measured", timing_valid=True, raw_ms=times, first_ms=times[0], warm_ms=compare.warm(times),
                   process_ms=1000 * (cmd["end"] - cmd["start"]))
    else:
        arm.update(status="captured", contested=any(report["tickets"][k]["contested"] for k in (label, display)))


def compare_images(ctx, folder, row):
    if hasattr(ctx, "ref"):
        stills.inspect_images(ctx, folder, row)
        return
    # The 1080p Perfume reference is not a 720p quality target. Scale the
    # registered crop coordinates only, never the images or noise floor.
    original, job = products.jobs(ctx.job["id"])
    with Image.open(folder / "cycles/frame.png") as cy, Image.open(folder / "candidate/frame.png") as neo:
        boxes = (products.perfume_boxes(original, job) if job["id"] == "perfume_glass"
                 else regions(job, np.asarray(cy)))
        width = max(b[3] for b in boxes) + 8
        panel = Image.new("RGB", (2*width, sum(b[4]+24 for b in boxes)), "#161a21")
        top = 0
        for i, (_, x, y, w, h) in enumerate(boxes, 1):
            for j, image in enumerate((cy, neo)):
                ImageDraw.Draw(panel).text((j*width+2, top+2), f"{i} {ROLES[j]} 100%", fill="white")
                panel.paste(image.crop((x, y, x+w, y+h)), (j*width, top+20))
            top += h+24
        panel.save(folder / "detail-100.png")
        row.update(boxes=boxes, quality=None, detail_sha256=digest(folder / "detail-100.png"),
                   candidate_vs_cycles=dict(display_psnr_db=raw_pair.display_psnr(np.asarray(neo), np.asarray(cy))["db"]))


def timing_gate(capture, report):
    old = data(capture / "summary.json")
    check(old["phase"] == "capture" and old["status"] == "captured"
          and old["reference"].get("convergence", {}).get("above_floor") is True,
          "need a complete capture and a same-size independent v2 reference above 40 dB")
    for key in ("scene", "target", "cap", "inputs", "binary", "revision", "flags", "workers",
                "reference", "blender_sha256", "oidn_sha256"):
        check(old[key] == report[key], "changed timing configuration: " + key)
    row, = old["rounds"]
    check(row["order"] == list(ROLES) and row["seed"] == report["target"]["seeds"][0]
          and len(old["tickets"]) == 4, "wrong capture registration")
    for role in ROLES:
        arm = row["arms"][role]
        label = f"{report['scene']}-000-1-{role}"
        check(arm["status"] == "captured" and arm["ticket"] == label and arm["display_ticket"] == label+"-display",
              "incomplete capture")
        for tag in (label, label+"-display"):
            path = capture / "tickets" / tag
            proof = old["tickets"][tag]
            check(path.resolve() == path and digest(path / "lease.json") == proof["sha256"], "changed ticket")
            meta = data(path / "lease.json")
            stills.completed(meta, proof["contested"])
            cmd, = meta["commands"]
            check(meta["ticket"] == tag and digest(path / cmd["log"]) == meta["files"][cmd["log"]], "changed log")
        for ext in ("png", "rgb"):
            check(digest(capture / f"round-1/{role}/frame.{ext}") == arm[ext+"_sha256"], "changed film")
    report["capture_sha256"] = digest(capture / "summary.json")
    return old


def run(opt, out, scratch, report):
    ctx = setup(opt.scene, opt.context, scratch, report)
    binary = binary_at(opt.artifacts)
    revision = binary.parent / "revision"
    report.update(binary=dict(path=str(binary), sha256=digest(binary)), bulk_mesh=False,
                  revision=revision.read_text().strip() if revision.is_file() else None,
                  flags=product_flags(ctx.job["id"]), blender_sha256=digest(BLENDER), oidn_sha256=digest(stills.OIDN),
                  workers={f.name: digest(f) for f in (HERE / "blender_job.py", products.HERE / "products_pose.py",
                                                      products.HERE / "product_visual.py", Path(__file__))})
    timing = opt.phase == "timing"
    count = 3 if timing else 1
    script = cycles_script(scratch, count)
    report["cycles_worker_sha256"] = digest(script)
    if timing:
        previous = timing_gate(out.parent / "capture", report)
        check(previous["transport"] == ctx.transport, "different transport from visual pair")
        ctx.pose, ctx.registry = previous["saved_camera"], previous["registry"]
    ctx.queue = stills.SceneQueue(opt.context, out)
    ctx.queue.report = report
    seed = ctx.job["seeds"][0]
    for index, order in enumerate([ROLES, ROLES[::-1]] if timing else [ROLES], 1):
        folder = out / f"round-{index}"
        folder.mkdir()
        row = dict(seed=seed, order=order, arms={}, quality=None)
        report["rounds"].append(row)
        for role in order:
            check_space(out)
            arm = row["arms"][role] = {}
            write(out / "summary.json", report)
            collect(ctx, folder, seed, role, index, count, script, arm)
            write(out / "summary.json", report)
        check_space(out)
        compare_images(ctx, folder, row)
        write(out / "summary.json", report)
    if timing:
        report["median_ms"] = {role: {k: statistics.median(r["arms"][role][k] for r in report["rounds"])
                                      for k in ("first_ms", "warm_ms", "process_ms")} for role in ROLES}
    report["status"] = "measured" if timing else "captured"
    report["quality"] = all(r["quality"] for r in report["rounds"]) if hasattr(ctx, "ref") else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=lambda s: products.ALIASES.get(s, s), choices=compare.SCENES, required=True)
    parser.add_argument("--phase", choices=("capture", "timing"), default="capture")
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--offline", action="store_true")
    opt = parser.parse_args()
    opt.context = opt.context.resolve()
    report = dict(scene=opt.scene, phase=opt.phase, rounds=[], tickets={}, status="incomplete",
                  scope="One new product pair per capture. Timing uses fresh workers. No automatic speed claims.")
    if opt.offline:
        setup(opt.scene, opt.context, compare.ROOT, report, offline=True)
        if opt.artifacts:
            print("candidate", digest(binary_at(opt.artifacts.resolve())))
        ref = report["reference"]
        print(opt.scene, report["target"]["res"], report["cap"], ref["status"], ref.get("convergence"))
        return
    if not opt.batch or not opt.artifacts or not opt.artifacts.is_absolute():
        parser.error("expected --artifacts ABS --batch ABS")
    opt.batch, opt.artifacts = opt.batch.resolve(), opt.artifacts.resolve()
    out = opt.batch / opt.scene / opt.phase
    check(not out.is_relative_to(opt.context) and not out.parent.is_symlink(), "unexpected output location")
    if opt.phase == "timing":
        old = data(out.parent / "capture/summary.json")
        check(old["status"] == "captured" and old["reference"].get("convergence", {}).get("above_floor") is True,
              "no captured pair with a same-size v2 reference above 40 dB")
    check_space(opt.batch if opt.batch.exists() else opt.batch.parent)
    out.mkdir(parents=True)
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix=".scratch-") as scratch:
            run(opt, out, Path(scratch), report)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}", stop=stills.stopped(out, exc))
        print(opt.scene, "stopped", report["stop"], flush=True)
        raise
    finally:
        write(out / "summary.json", report)
    print(opt.scene, report["status"], report["quality"], out, flush=True)


if __name__ == "__main__":
    main()
