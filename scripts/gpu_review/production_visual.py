"""Complete the two unstarted Classroom production films. Visual inspection only.

The original Cycles ticket was contaminated by ffmpeg. Read its pixels but
never rerun its worker, transfer clocks, or issue a paired quality verdict.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image

import production
import projects
from compare import HUGE, PACED, check, data, digest, jsonlines, read, warm, write
from plan import checksum
from production import BLENDER, CAP, NEO, CheckedQueue, Project, check_space, guard, still_parity
from quality import crop_results
from scene_profile import require_saved
from verify_ci import verify_device

# SHA-256 over the map of relative paths to SHA-256s for the entire incident.
INCIDENT = "1986ce7853409853a2f62c53f8b94a4fe4b616aa497e5265969265da5a45a39d"
PACKAGE = "ad0b976109a1b6d58cdd0ccf7b02b1c9cefa131d22f3e48fe488f68f64b48c38"
FAIL = re.compile(r"NB_REVIEW_LIMIT|NB_OIDN_LIMIT|kIOGPU|GPU (error|hang|failed|benchmark failed)|"
                  r"MTLCommandBufferError|InnocentVictim|ImpactingInteractivity|hardware exception|"
                  r"Metal (command buffer error|retry)|device lost|CPU fallback|falling back|retrying|"
                  r"out of GPU memory", re.I)
OIDN = BLENDER.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"


def sealed(source):
    paths = list(source.rglob("*"))
    check(source.name == "classroom-full" and source == source.resolve()
          and all(p.resolve() == p and (p.is_dir() or p.is_file()) for p in paths), "unexpected evidence link")
    hashes = {str(p.relative_to(source)): digest(p) for p in paths if p.is_file()}
    check(checksum(hashes) == INCIDENT, "changed or incomplete Classroom evidence")
    return hashes


def package(source, pair, old):
    path = source.parent / "package-fea703ff/checks.json"
    check(path.resolve() == path and digest(path) == PACKAGE, "expected the verified original package receipt")
    verified = data(path)
    sums = (pair / "SHA256SUMS").read_text().splitlines()
    files = {name: sha for sha, name in (line.split("  ", 1) for line in sums)}
    check(verified["status"] == "package_verified" and len(sums) == len(files)
          and files == verified["files"] and (pair / "toolchain.txt").read_text() == verified["toolchain"],
          "different CI package")
    for name, sha in files.items():
        file = pair / name
        check(file.resolve() == file and file.is_file() and digest(file) == sha, "package changed " + name)
    for role in NEO:
        binary = pair / role / "production"
        check((pair / role / "revision").read_text().strip() == verified["revisions"][role]
              and digest(binary) == old["binaries"][role] and os.access(binary, os.X_OK), "wrong production build")
        raw = binary.read_bytes()
        check(all(token in raw for token in (b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT", b"NB_REVIEW_COMMANDS",
                                             b"capture_linear")), "missing production guard")
    return verified["revisions"]


def prior_ticket(source, old, name, tag, script, contested):
    ticket = source / "tickets" / name
    lease = data(ticket / "lease.json")
    error = "external render, encode or compilation in lease"
    check(lease["ticket"] == name and lease["valid"] is (not contested) and lease["device"] is False
          and lease["events"] == [] and lease["device_streak"] == 0 and lease["limit_s"] == 570
          and 0 < lease["held"] < 570 and "watchdog" not in lease and not lease.get("interrupted")
          and bool(lease["competitors"]) == contested and lease.get("error") == (error if contested else None)
          and all(proc == "ffmpeg" for _, proc in lease["competitors"]), "unexpected production incident")
    cmd, = lease["commands"]
    args = json.loads(cmd["argv"][-1])
    check(cmd["rc"] == 0 and cmd["log"] == tag + ".log" and cmd["argv"][0] == str(BLENDER)
          and cmd["argv"][-3] == str(script) and args["blend"] == old["source"]
          and old["start"] <= lease["take"] <= cmd["start"] < cmd["end"] <= lease["end"] <= old["end"]
          and all(cmd["flags"].get(k) == v for k, v in dict(PACED, NB_REVIEW_GUARD_MS="100",
                                                            NB_OIDN_LIB=str(OIDN)).items())
          and lease["files"] == {p.name: digest(p) for p in ticket.iterdir() if p.name != "lease.json"},
          "different worker or lease")
    log = (ticket / cmd["log"]).read_text()
    check("UNIFIED_BLENDER_02f0899d78e3" in log.splitlines() and not FAIL.search(log)
          and jsonlines(log, "REVIEW_CAMERA ") == [old["saved_camera"]], "wrong camera, build or GPU error")
    return args, log


def inspect(opt, report):
    source, pair = opt.diagnostic_after_contested_cycles, opt.artifacts
    report["contested_sha256"] = sealed(source)
    check(not any(source.parent.glob("*/tickets/classroom-000-*-main"))
          and not any(source.parent.glob("*/tickets/classroom-000-*-candidate"))
          and not (source / "round-1/main").exists() and not (source / "round-1/candidate").exists(),
          "Classroom Neo already attempted")
    old = data(source / "summary.json")
    report["revisions"] = package(source, pair, old)
    target = projects.TARGETS["classroom"]
    seed, = target["seeds"]
    name = "classroom-000-1-cycles"
    check(old["scene"] == "classroom" and old["target"] == target and old["cap"] == CAP == 96
          and old["status"] == "stopped" and old["error"] == "ValueError: external render, encode or compilation in lease"
          and "registry" not in old and old["rounds"] == [dict(seed=seed, order=["cycles", *NEO],
              arms={"cycles": dict(ticket=name, role="cycles", status="incomplete")})], "not a stopped first Cycles arm")
    export, _ = prior_ticket(source, old, "classroom-000-export", "export",
                             projects.HERE / "production_capture.py", False)
    args, log = prior_ticket(source, old, name, "cycles", HUGE / "project.py", True)
    base = Path(export["out"])
    check(base.parent.parent == source and base.name == "input" and args["dest"] == str(base.parent / "1-cycles")
          and args["src"] == old["source"] and args["backend"] == "cycles" and args["reference"] is False
          and args["sweep"] == f"{CAP}:{seed}:3" and args["timing_samples"] == CAP
          and args["cycles_protocol"] == projects.cycles_policy.POLICY, "unexpected original command")
    result, = jsonlines(log, "RESULT ")
    frame, = result["rows"]
    warm(frame["ms"])  # Verify three completed passes. Discard every elapsed time.
    check(jsonlines(log, "TRANSPORT ") == [result["transport"]]
          and re.findall(r"^FRAME .*$", log, re.M) == [f"FRAME {CAP} {seed} {ms}" for ms in frame["ms"]],
          "incomplete Cycles film")
    job = projects.SCENES["classroom"]
    src, inputs = projects.project(opt.context, job, None)
    ctx = Project(job, 0, opt.out, opt.out, None, BLENDER, opt.out)
    ctx.source, ctx.cfg["blend"], ctx.target = src, str(src), target
    ref = projects.setup_reference(ctx, opt.context)
    ref["samples"] = data(Path(ref["png"]).with_name("reference.json"))["samples"]
    check(sum(p[3] for p in ref["samples"]) >= 4 * CAP and seed not in {p[0] for p in ref["samples"]},
          "short or overlapping reference")
    report.update(source=str(src), inputs=inputs, target=target, reference=ref, saved_camera=old["saved_camera"],
                  binaries=old["binaries"], blender_sha256=digest(BLENDER), oidn_sha256=digest(OIDN))
    for key in ("source", "inputs", "target", "reference", "blender_sha256", "oidn_sha256"):
        check(report[key] == old[key], "changed input " + key)
    _, sha, controls = ctx.accept_cycles(result, seed)
    film = source / "round-1/cycles"
    read(film / "frame.rgb", ctx.shape, sha)
    with Image.open(film / "frame.png") as image:
        check(image.mode == "RGB" and image.format == "PNG" and image.size == (ctx.w, ctx.h), "bad Cycles PNG")
        image.verify()
    report["arms"]["cycles"] = dict(status="visual_only", timing_valid=False, controls=controls,
                                    rgb_sha256=sha, png_sha256=digest(film / "frame.png"))
    ctx.summary = report
    return ctx, old["capture"], base


def verify_capture(base, original, record, expected):
    # Only the location of the exported HDR may vary. Compare the exact JSON
    # bytes after rebasing that one string, and all other assets byte for byte.
    sha = record["sha256"]
    check(set(sha) == set(expected["sha256"]) == set(production.assets(base)), "capture inventory changed")
    different = [key for key in sha if key != "scene.json" and sha[key] != expected["sha256"][key]]
    check(not different, "changed exported assets " + ", ".join(different))
    scene = base / "scene.json"
    src, dst = (json.dumps(str(p / "world.hdr")).encode() for p in (base, original))
    raw = scene.read_bytes()
    check(data(scene)["environment"]["hdri_path"] == str(base / "world.hdr") and raw.count(src) == 1
          and raw.replace(src, dst) == (original.parent.parent / "scene.json").read_bytes()
          and record["saved_view"] == expected["saved_view"], "changed scene or saved view")
    return {k: record[k] for k in ("sha256", "saved_view", "camera", "cycles", "limits", "tiles", "triangles")}


def evidence(log, role, ctx):
    check(not FAIL.search(log), "GPU error or retry")
    verify_device(log)
    device = guard(log, 1, ctx.transport["devices"])
    check(device["registry"] == ctx.summary.setdefault("registry", device["registry"]), "changed GPU")
    row, = jsonlines(log, "RESULT ")
    require_saved(ctx.transport, dict(row, profile="scene"))
    check([row["width"], row["height"]] == [row["film_width"], row["film_height"]] == [ctx.w, ctx.h]
          and row["seeds"] == ctx.target["seeds"] and row["device"] == "metal"
          and row["denoiser"] == "oidn-quality-metal"
          and all(len(row[k]) == 1 and math.isfinite(row[k][0]) and row[k][0] > 0
                  for k in ("ms", "trace_ms", "denoise_ms")), "wrong or incomplete production film")
    if role == "candidate":
        still_parity.oidn(log, count=1)
        native, = jsonlines(log, "NB_METAL_COMMANDS ")
        check(still_parity.metal_max([native]) < 100, "candidate command over budget")
    # Both adaptive.rs revisions use threshold = ui * 5.0.
    check(re.findall(r"^hb: metal .* adapt ([\d.]+),", log, re.M) == ["0.050"], "wrong adaptive threshold")
    active, total, first = map(int, one(re.findall(r"^nb: active (\d+)/(\d+) after (\d+)$", log, re.M)))
    span = float(one(re.findall(r"^nb: commands .* span=([\d.]+) ms$", log, re.M)))
    bands = re.findall(r"^nb: texture bands=.* max_ms=([\d.]+) ", log, re.M)
    check(0 < span < 100 and all(0 < float(ms) <= 12 for ms in bands), "command budget exceeded")
    check(total == ctx.w * ctx.h and 0 <= active <= total and first == 80 < CAP == 96, "bad adaptive counts")
    return dict(command_guard=device, denoiser=row["denoiser"], controls=row["controls"], path_limits=row["path_limits"],
                threshold=.01, shader_threshold=.05, pilot=first, active=active, pixels=total,
                actual_mean_spp=first + (CAP-first) * active / total)


def one(items):
    item, = items
    return item


def render(ctx, folder, role, binary):
    base = ctx.scratch / "input"
    tag = role + "-1"
    dest = folder / role
    dest.mkdir()
    check(digest(binary) == ctx.summary["binaries"][role] and digest(OIDN) == ctx.summary["oidn_sha256"],
          "changed production build or OIDN")
    check(all((base / k).resolve() == base / k and digest(base / k) == v
              for k, v in ctx.summary["capture"]["sha256"].items()), "snapshot changed")
    job = dict(name="classroom", out=str(base), tag=tag, height=ctx.h, profile="scene", capture_linear=True,
               spp=CAP, seed=ctx.target["seeds"][0], ref=False, runs=1, chunks=1)
    env = dict(ctx.env, NB_RENDER_CORE="1", NB_DEBUG="1", NB_DENOISER="quality",
               NB_OIDN_DEVICE="metal", NB_ADAPTIVE="0.01", NB_ADAPTIVE_MIN="0",
               NB_FILTER_GLOSSY="1", NB_CACHE_DIR=str(ctx.scratch / ("cache-" + role)),
               HOME=str(dest), TMPDIR=str(ctx.scratch))
    label = f"{ctx.label}-1-{role}"
    receipt = ctx.summary["arms"][role] = dict(status="incomplete", ticket=label, request=job, timing_valid=False)
    try:
        with ctx.queue.take(label) as ticket:
            log = ticket.call(role, [binary, json.dumps(job)], env)
            receipt["controls"] = evidence(log, role, ctx)
    finally:
        for ext, name in (("png", "first-AgX.png"), ("f32", "frame.rgb")):
            src = base / f"{tag}.{ext}"
            if src.is_file():
                src.replace(dest / name)
    rgb = dest / "frame.rgb"
    sha = digest(rgb)
    read(rgb, ctx.shape, sha)
    receipt.update(status="visual_only", rgb_sha256=sha, preview_sha256=digest(dest / "first-AgX.png"))


def display(ctx, folder):
    ctx.out = folder
    films = [(role + "/frame", folder / role / "frame.rgb") for role in NEO]
    for role in NEO:
        check(digest(folder / role / "frame.rgb") == ctx.summary["arms"][role]["rgb_sha256"], "film changed")
    with ctx.queue.take(ctx.label + "-1-display") as ticket:
        ctx.display(ticket, "display", films)  # Image.save_render only. No Cycles launch.
    def pixels(path):
        with Image.open(path) as img:
            check(img.format == "PNG" and img.mode == "RGB" and img.size == (ctx.w, ctx.h), "invalid display")
            return np.array(img)
    ref = pixels(Path(ctx.summary["reference"]["png"]))
    cy = pixels(folder / "cycles/frame.png")
    for role in NEO:
        path = folder / role / "frame.png"
        rows = crop_results(ctx.boxes, pixels(path), cy, ref, panel=folder / role / "detail.png")
        ctx.summary["arms"][role].update(png_sha256=digest(path),
            crops=[{k: row[k] for k in ("box", "neo_rmse", "cycles_rmse", "neo_mae", "cycles_mae")} for row in rows])


def run(opt, ctx, expected, original, scratch):
    source, out = opt.diagnostic_after_contested_cycles, opt.out
    report = ctx.summary
    ctx.scratch = scratch
    ctx.cfg["scratch"] = ctx.env["TMPDIR"] = str(scratch)
    ctx.env.update(PACED, NB_REVIEW_GUARD_MS="100", NB_OIDN_LIB=str(OIDN))
    ctx.queue = CheckedQueue(opt.context, out)
    folder = out / "round-1"
    (folder / "cycles").mkdir(parents=True)
    png = folder / "cycles/frame.png"
    shutil.copyfile(source / "round-1/cycles/frame.png", png)
    check(digest(png) == report["arms"]["cycles"]["png_sha256"], "changed Cycles image")
    base = production.capture(ctx, out)
    report["capture"] = verify_capture(base, original, report["capture"], expected)
    report["rebased_scene_sha256"] = expected["sha256"]["scene.json"]
    sealed(source)
    for role in NEO:
        check_space(out)
        render(ctx, folder, role, opt.artifacts / role / "production")
        write(out / "summary.json", report)
    check_space(out)
    display(ctx, folder)
    report["status"] = "visual_only"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("classroom",), required=True)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--diagnostic-after-contested-cycles", required=True, type=Path)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="read-only evidence and input checks without a lease")
    opt = parser.parse_args()
    source = opt.diagnostic_after_contested_cycles
    opt.context = opt.context.resolve()
    check(opt.artifacts == opt.artifacts.resolve() and opt.out == source.parent / "classroom-visual"
          and not opt.out.exists() and not opt.out.is_symlink(), "use the fresh sibling classroom-visual and absolute paths")
    report = dict(scene=opt.scene, status="incomplete", cap=CAP, arms={}, visual_only=True, timing_valid=False,
                  scope="Visual inspection only. Original Cycles ticket contested by ffmpeg. No Cycles rerun, "
                        "reused clocks, speed comparison or paired verdict. One fresh frame per Neo revision.")
    ctx, expected, original = inspect(opt, report)
    if opt.offline:
        print("Verified Classroom incident, package, saved controls, source and reference. No workers launched.")
        return
    check_space(source.parent)
    opt.out.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=opt.out, prefix=".production-") as scratch:
            run(opt, ctx, expected, original, Path(scratch))
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write(opt.out / "summary.json", report)


if __name__ == "__main__":
    main()
