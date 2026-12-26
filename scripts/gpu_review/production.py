"""Three-way diagnostic on a single fresh, shared production snapshot. No build or retry."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np
from PIL import Image

import projects
from compare import (ENGINES, PACED, ROOT, check, data, digest, jsonlines, passes, read,
                     score, warm, write)
from inventory import DEPTH, CLAMP
from projects import (BLENDER, CAP, HERE, CheckedQueue, Project, check_space, guard,
                      project, setup_reference)
from quality import crop_results
from scene_profile import require_saved
import still_parity

sys.path.append(str(ROOT / "bench/production"))
import height_fields
from snapshot import assets

NEO = ("main", "candidate")
SCENES = ("classroom", "monster")


def process_ms(ticket):
    cmd, = ticket.meta["commands"]
    return 1000 * (cmd["end"] - cmd["start"])


def validate_scene(spec, transport):
    check([spec["width"], spec["height"]] == transport["res"] and spec["frame"] == transport["frame"]
          and spec["camera"]["id"] == transport["camera"] and spec["exposure"] == transport["exposure"],
          "production camera registration differs")
    for key in (*DEPTH, *CLAMP, "caustics_reflective", "caustics_refractive", "use_light_tree"):
        check(spec["cycles"][key] == transport[key], "unexpected Cycles control " + key)
    limits = spec["limits"]
    check(limits["source_filter"] == transport["pixel_filter_type"]
          and limits["width"] == transport["filter_width"], "pixel reconstruction mismatch")
    check(not transport["compositor"] and transport["scene_film_exposure"] == 1
          and [n for _, enabled, n in transport["layers"] if enabled] == [0],
          "production requires a single uncomposited film without layer overrides")


def split_atlas(folder, capture, materials):
    # Same unlit material chart layout as bench/production/run.py. No cache writes.
    side, count = capture["atlas_side"], capture["tiles"]
    for first in range(0, count, side * side):
        check_space(folder)
        path = folder / f"tiles{first // (side * side)}.tga"
        with Image.open(path) as atlas:
            check(atlas.size == (384*side, 384*side), "wrong atlas size")
            for i in range(min(side*side, count-first)):
                x, y = i % side * 384, (side-1-i//side) * 384
                atlas.crop((x, y, x+384, y+384)).save(folder / f"map{first+i}.png", compress_level=1)
        path.unlink()
    check_space(folder)
    height_fields.finish(folder, materials)
    check_space(folder)


def capture(ctx, out):
    base = ctx.scratch / "input"
    base.mkdir()
    with ctx.queue.take(ctx.label + "-export") as ticket:
        ctx.env["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        record = ctx.bg(ticket, "export", HERE / "production_capture.py", dict(out=str(base)))
        del ctx.env["NB_BENCH_LAUNCH_NS"]
        view, = jsonlines((ticket.path / "export.log").read_text(errors="replace"), "PRODUCTION_VIEW ")
        check(all(v == ctx.transport[k] for k, v in view.items() if k != "film_transparent"),
              "project changed during production export")
    spec = data(base / "scene.json")
    validate_scene(spec, ctx.transport)
    start = time.monotonic()
    split_atlas(base, record, spec["materials"])
    record.update(process_ms=process_ms(ticket), split_ms=1000*(time.monotonic()-start),
                  saved_view=view, camera=spec["camera"], shift=spec["shift"], clips_near=spec["near"],
                  notes=spec["notes"], cycles=spec["cycles"], limits=spec["limits"])
    record["sha256"] = {name: digest(base / name) for name in assets(base)}
    record["bytes"] = sum((base / k).stat().st_size for k in record["sha256"])
    for name in ("scene.json", "audit.json"):
        shutil.copyfile(base / name, out / name)
    ctx.summary["capture"] = record
    write(out / "summary.json", ctx.summary)
    return base


def adaptive_receipt(log, pixels):
    # At cap 96 the only check is at 80. Exact active counts determine
    # average SPP. Percentages in the secondary debug log are rounded.
    frames = re.split(r"^nb: commands ", log, flags=re.M)
    check(len(frames) == 4, "missing Metal frame timings")
    means = []
    for part in frames[:3]:
        rows = re.findall(r"^nb: active (\d+)/(\d+) after (\d+)$", part, re.M)
        check(len(rows) == 1, "missing or multiple adaptive checks")
        active, total, first = map(int, rows[0])
        check(total == pixels and 0 <= active <= total and first == 80 < CAP == 96,
              "unexpected adaptive sample counts")
        means.append(first + (CAP-first) * active / total)
    spans = [float(ms) for ms in re.findall(r"^nb: commands .* span=([\d.]+) ms$", log, re.M)]
    check(len(spans) == 3 and all(0 < ms < 100 for ms in spans), "invalid command durations")
    bands = [float(ms) for ms in re.findall(r"^nb: texture bands=.* max_ms=([\d.]+) ", log, re.M)]
    check(all(0 < ms <= 12 for ms in bands), "texture command over budget")
    return dict(actual_mean_spp=means, cap=CAP, pilot=80, threshold=.01,
                trace_peak_ms=spans, texture_band_peak_ms=bands or None)


def render_neo(ctx, folder, binary, role, seed, index, receipt):
    base = ctx.scratch / "input"
    tag = f"{role}-{index}"
    label = f"{ctx.label}-{index}-{role}"
    dest = folder / role
    dest.mkdir()
    check(digest(binary) == ctx.summary["binaries"][role], "binary changed")
    check(all(digest(base / k) == v for k, v in ctx.summary["capture"]["sha256"].items()),
          "evaluated scene changed")
    job = dict(name=ctx.job["id"], out=str(base), tag=tag, height=ctx.h, profile="scene",
               capture_linear=True, spp=CAP, seed=seed, ref=False, runs=3, chunks=1)
    # The standard high-resolution launcher disables adaptation. Request the
    # default Cycles threshold and automatic minimum explicitly on both arms.
    env = dict(ctx.env, NB_RENDER_CORE="1", NB_DEBUG="1", NB_DENOISER="quality",
               NB_OIDN_DEVICE="metal", NB_ADAPTIVE="0.01", NB_ADAPTIVE_MIN="0",
               NB_FILTER_GLOSSY="1", NB_CACHE_DIR=str(ctx.scratch / ("cache-" + role)),
               HOME=str(dest), TMPDIR=str(ctx.scratch))
    receipt.update(ticket=label, role=role, status="incomplete", request=job)
    try:
        with ctx.queue.take(label) as ticket:
            log = ticket.call(role, [binary, json.dumps(job)], env)
            device = guard(log, 1, ctx.transport["devices"])
            check(device["registry"] == ctx.summary.setdefault("registry", device["registry"]),
                  "physical Neo GPU changed")
            result, = jsonlines(log, "RESULT ")
            write(ticket.path / (role + ".json"), result)
    finally:
        for ext, name in (("png", "first-AgX.png"), ("f32", "frame.rgb")):
            path = base / f"{tag}.{ext}"
            if path.is_file():
                path.replace(dest / name)
    require_saved(ctx.transport, dict(result, profile="scene"))
    check([result["width"], result["height"]] == [result["film_width"], result["film_height"]]
          == [ctx.w, ctx.h] and result["seeds"] == [seed]*3 and result["device"] == "metal"
          and result["denoiser"] == "oidn-quality-metal", "wrong production film")
    if role == "candidate":
        still_parity.oidn(log)
        check(still_parity.native_max(log) < 100, "candidate command over budget")
    evidence = adaptive_receipt(log, ctx.w * ctx.h)
    for key in ("trace_ms", "denoise_ms"):
        warm(result[key])
        evidence[key] = result[key]
    evidence.update(command_guard=device, denoiser=result["denoiser"], controls=result["controls"],
                    path_limits=result["path_limits"], load_ms=result["load_ms"])
    rgb = dest / "frame.rgb"
    sha = digest(rgb)
    receipt.update(first_ms=result["ms"][0], warm_ms=warm(result["ms"]), raw_ms=result["ms"],
                   process_ms=process_ms(ticket), controls=evidence, rgb_sha256=sha,
                   linear=score(read(rgb, ctx.shape, sha), ctx.ref), status="measured")
    print(role, "first/warm ms", receipt["first_ms"], receipt["warm_ms"], flush=True)


def display(ctx, folder, index, row):
    ctx.out = folder
    ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(ctx.scratch)
    # Do not compare the production tool's first-frame AgX PNG with the
    # original Blender view. Convert all three last linear frames together.
    films = [(role + "/frame", folder / role / "frame.rgb") for role in ENGINES]
    for role in ENGINES:
        check(digest(folder / role / "frame.rgb") == row["arms"][role]["rgb_sha256"], "film changed")
    (folder / "cycles/frame.png").rename(folder / "cycles/worker.png")
    with ctx.queue.take(f"{ctx.label}-{index}-display") as ticket:
        ctx.display(ticket, "display", films)
    row["display_ms"] = process_ms(ticket)
    pixels = {}
    for role in ENGINES:
        path = folder / role / "frame.png"
        row["arms"][role]["png_sha256"] = digest(path)
        with Image.open(path) as image:
            pixels[role] = np.array(image)
    with Image.open(ctx.summary["reference"]["png"]) as image:
        ref = np.array(image)
    row["gates"] = {}
    for role in NEO:
        crops = crop_results(ctx.boxes, pixels[role], pixels["cycles"], ref)
        linear = passes(row["arms"][role]["linear"], row["arms"]["cycles"]["linear"])
        row["gates"][role] = dict(linear=linear, crops=crops,
                                  passed=linear and all(c["passed"] for c in crops))


def measure(opt, out, scratch, report):
    binaries = {name: opt.artifacts / name / "production" for name in NEO}
    for path in binaries.values():
        check(path.is_file() and os.access(path, os.X_OK), f"missing executable {path}")
        raw = path.read_bytes()
        check(all(x in raw for x in (b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT",
                                     b"capture_linear")), "missing guarded production build")
    report["binaries"] = {k: digest(v) for k, v in binaries.items()}
    check(len(set(report["binaries"].values())) == 2, "duplicate production binaries")
    job = projects.SCENES[opt.scene]
    src, report["inputs"] = project(opt.context, job, scratch)
    queue = CheckedQueue(opt.context, out)
    ctx = Project(job, 0, out, scratch, queue, BLENDER, scratch)
    ctx.source, ctx.cfg["blend"] = src, str(src)
    ctx.target = report["target"] = projects.TARGETS[opt.scene]
    ctx.summary, ctx.scratch = report, scratch
    oidn = BLENDER.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
    ctx.env.update(PACED, NB_REVIEW_GUARD_MS="100", NB_OIDN_LIB=str(oidn))
    report.update(source=str(src), blender_sha256=digest(BLENDER), oidn_sha256=digest(oidn))
    report["reference"] = setup_reference(ctx, opt.context)
    seed, = ctx.target["seeds"]
    reference = data(Path(report["reference"]["png"]).with_name("reference.json"))
    parts = report["reference"]["samples"] = reference["samples"]
    check(sum(p[3] for p in parts) >= 4*CAP and seed not in {p[0] for p in parts}, "reference overlap or shortfall")
    capture(ctx, out)
    for index in range(1, opt.rounds+1):
        folder = out / f"round-{index}"
        folder.mkdir()
        order = ENGINES if index == 1 else tuple(reversed(ENGINES))
        row = dict(seed=seed, order=order, arms={})
        report["rounds"].append(row)
        for role in order:
            check_space(out)
            receipt = row["arms"][role] = {}
            if role == "cycles":
                ctx.arm(folder, role, seed, index, receipt)
            else:
                render_neo(ctx, folder, binaries[role], role, seed, index, receipt)
            write(out / "summary.json", report)
        display(ctx, folder, index, row)
        write(out / "summary.json", report)
        if index > 1:
            for role in ENGINES:
                path = folder / role / "frame.rgb"
                check(path.resolve() == path and digest(path) == row["arms"][role]["rgb_sha256"],
                      "unexpected temporary film")
                path.unlink()
    report["median_ms"] = {
        role: {key: statistics.median(r["arms"][role][key] for r in report["rounds"])
               for key in ("first_ms", "warm_ms", "process_ms")} for role in ENGINES}
    report["status"] = "diagnostic"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    parser.add_argument("--offline", action="store_true")
    opt = parser.parse_args()
    opt.context = opt.context.resolve()
    if opt.offline:
        job = projects.SCENES[opt.scene]
        source, files = project(opt.context, job, None)
        ctx = Project(job, 0, ROOT, ROOT, None, None, ROOT)
        print(opt.scene, source or "archive", len(files), setup_reference(ctx, opt.context))
        return
    if not opt.artifacts or not opt.artifacts.is_absolute() or not opt.out:
        parser.error("--artifacts ABS --out NEW_DIR required")
    out = opt.out.resolve()
    check(not out.is_relative_to(opt.context / "cycles-references-v2"), "read-only reference cache")
    check_space(out.parent)
    out.mkdir()
    report = dict(scene=opt.scene, status="incomplete", cap=CAP, rounds=[], start=time.time(),
                  scope="Prepared production diagnostic only. No speed claims. Unlit atlas and camera "
                        "export are shared. Per-process times include production's inter-frame pauses. "
                        "Cycles does not expose Metal command durations.")
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix=".production-") as scratch:
            measure(opt, out, Path(scratch), report)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["end"] = time.time()
        write(out / "summary.json", report)


if __name__ == "__main__":
    main()
