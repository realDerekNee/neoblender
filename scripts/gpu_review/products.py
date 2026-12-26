"""Measure one native R22 product with matched, guarded CI binaries. Never builds."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

import compare
from plan import check, data, digest, progression, regions, sequence, write
import raw_pair

HERE = Path(__file__).resolve().parent
FLOOR = 4_000_000_000
ALIASES = {"phone": "phone_dark", "perfume": "perfume_glass", "speaker": "speaker_light"}


def jobs(scene):
    original = next(job for job in sequence()["development"] if job["id"] == scene)
    timed = dict(original)
    if scene == "speaker_light":
        timed.update(cycles=128)
    if scene == "perfume_glass":
        target = data(HERE / "scenes.json")[scene]
        timed.update(size=target["res"], seeds=target["seeds"], cycles=128, ref=512)
    check(timed["size"] == [1280, 720] and timed["ref"] >= timed["cycles"] * 4, "invalid product plan")
    return original, timed


def perfume_boxes(original, timed):
    # Only read the registered rectangles. No resampling of reference pixels.
    sw, sh = original["size"]
    w, h = timed["size"]
    check(sw * h == sh * w and original["windows"], "missing perfume crop registration")
    boxes = regions(original, np.empty((sh, sw, 3), dtype=np.uint8))
    scaled = []
    for name, x, y, dx, dy in boxes:
        left, top = x*w//sw, y*h//sh
        scaled.append([name, left, top, ((x+dx)*w+sw-1)//sw-left, ((y+dy)*h+sh-1)//sh-top])
    return scaled


def command_receipt(log, devices, *, visual_audit=False):
    from projects import visual_receipt
    audit = visual_receipt(log) if visual_audit else {}
    check("NB_REVIEW_LIMIT" not in log and "NB_OIDN_LIMIT" not in log, "Metal command limit")
    check(not re.search(r"retrying|falling back|using CPU|GPU failed", log, re.I), "retry or CPU fallback")
    names = re.findall(r"^NB_REVIEW_DEVICE rt=1 limit_ms=100(?:\.0+)? name=(.+) registry=([1-9]\d*)$", log, re.M)
    samples = re.findall(r"^NB_REVIEW_COMMANDS count=([1-9]\d*) peak_ms=([\d.]+) submitted=(\d+)$", log, re.M)
    check(len(names) == len(samples) == 1 and log.count("NB_REVIEW_DEVICE") == 1
          and log.count("NB_REVIEW_COMMANDS") == 1, "missing Metal RT or command guard")
    name, registry = names[0]
    check(len(devices) == 1 and name == re.sub(r" \(GPU - \d+ cores\)$", "", devices[0]),
          "Neo and Cycles GPU names differ")
    count, peak, submitted = samples[0]
    check(count == submitted and 0 < float(peak) < audit.get("hard_ms", 100),
          "incomplete or invalid process Metal timing")
    frame, = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"first_ms"' in s]
    check(frame["frame"] == 0 and frame["glass_samples"] == 0, "changed frame or glass override")
    return dict(device=name, registry=registry, rt=True, count=int(count), submitted=int(submitted),
                peak_ms=float(peak), limit_ms=100,
                runtime_library_ms=[float(x) for x in re.findall(r"^hb: metal library ([\d.]+) ms$", log, re.M)],
                embedded=[s for s in log.splitlines() if s.startswith("nb: embedded still ")],
                effective=[s.split("NB_SCENE_EFFECTIVE ", 1)[1] for s in log.splitlines()
                           if "NB_SCENE_EFFECTIVE " in s]) | audit


def space(path):
    check(shutil.disk_usage(path).free >= FLOOR, "below 4 GB scratch floor")


class DiskWatch:
    """Use the existing lease's polling hook. Ticket.call terminates the process group on error."""
    def __init__(self, path):
        self.path = path

    def attach(self, tag, pid):
        space(self.path)

    def wait(self, proc, timeout):
        space(self.path)
        proc.wait(timeout=min(timeout, .25))


class ProductQueue:
    def __init__(self, base):
        self.base = base

    @contextmanager
    def take(self, name):
        with self.base.take(name) as ticket:
            check(ticket.memory is None, "unexpected memory monitor")
            ticket.memory = DiskWatch(ticket.path)
            try:
                yield ticket
                space(ticket.path)
            finally:
                ticket.memory = None


class ProductFrame(compare.Frame):
    pose = None
    registry = None

    def guard(self, log, devices, *, visual_audit=False):
        receipt = command_receipt(log, devices, visual_audit=visual_audit)
        check(self.registry is None or self.registry == receipt["registry"], "Neo Metal device changed")
        self.registry = receipt["registry"]
        return receipt

    def bg(self, ticket, tag, script, opts, hook=None):
        check(hook is None, "unexpected product prelude")
        result = super().bg(ticket, tag, script, opts, HERE / "products_pose.py")
        pose, = compare.jsonlines((ticket.path / (tag + ".log")).read_text(), "PRODUCT_VIEW ")
        check(self.pose is None or self.pose == pose, "camera, layers or compositor changed")
        self.pose = pose
        return result


def prepare_reference(ctx, original, job, context, host):
    folder = ctx.out
    preview = job["id"] == "perfume_glass"
    if preview:
        boxes = perfume_boxes(original, job)
        try:
            raw_pair.acquire(ctx, registered=boxes, studio=None, max_rounds=2)
        except raw_pair.ReferencePending:
            # Keep the independent mean and its uncertainty as diagnostic evidence.
            check(not ctx.psnr["full"]["above_floor"], "unexpected raw reference status")
        tags = [t for t in ctx.reference_tickets if "-ref" in t]
        parts = [tuple(data(folder.parent / "tickets" / t / "cycles.json")["sample_range"]) for t in tags]
        check(parts == progression(job, len(tags)//2), "incomplete reference blocks")
        record = dict(origin="new-720p-preview", samples=parts, cap=job["cycles"])
    else:
        # Verify the original v2 key *before* changing the timed speaker cap.
        ref = compare.reference(ctx, context, host)
        doc = data(ref.folder / "reference.json")
        parts = doc["samples"]
        record = dict(origin="v2", key=ref.key, cap=original["cycles"], samples=parts,
                      pair_sha256=digest(ref.path / "pair.npz"), manifest_sha256=digest(ref.manifest))
        shutil.copyfile(ref.folder / "reference.png", folder / "reference.png")
        ctx.job = job
        ctx.cfg["cycles"] = job["cycles"]
    check(not set(job["seeds"]).intersection(p[0] for p in parts), "reference seed overlap")
    check(sum(p[3] for p in parts) >= 4*job["cycles"], "short reference")
    check(ctx.transport["res"] == job["size"] and ctx.view["frame"] == 0
          and ctx.view["view"] == "AgX", "changed film registration")
    space(folder)
    ctx.ref.astype("<f4").tofile(folder / "reference.rgb")
    check(digest(folder / "reference.rgb") == ctx.refhash, "changed linear reference")
    record.update(linear_sha256=ctx.refhash, display_sha256=digest(folder / "reference.png"),
                  transport=ctx.transport, psnr=ctx.psnr, boxes=ctx.boxes)
    write(folder / "evidence.json", record)
    return record


def detail_panel(folder, reference, boxes, roles=("reference", "cycles", "main", "candidate")):
    focus = [b for b in boxes if b[0] in ("Bottle interior", "Right rim", "Reflection")]
    check(len(focus) == 3, "missing manual inspection crops")
    col = max(2*b[3] for b in focus) + 8
    panel = Image.new("RGB", (col * len(roles), sum(2*b[4]+28 for b in focus)), "#141821")
    draw = ImageDraw.Draw(panel)
    for i, name in enumerate(roles):
        with Image.open(reference if i == 0 else folder / (name + ".png")) as im:
            top = 0
            for title, x, y, w, h in focus:
                draw.text((i*col+4, top+4), f"{name}  {title}  200%", fill="white")
                crop = im.crop((x, y, x+w, y+h)).resize((w*2, h*2), Image.Resampling.NEAREST)
                panel.paste(crop, (i*col+4, top+21))
                top += 2*h + 28
    panel.save(folder / "manual-200.png")


def retain_films(out, result, job, row, keep_linear):
    """Persist all clocks, hashes and measurements before releasing later raw films."""
    seed = row["seed"]
    folder = out / str(seed)
    name = f"{Path(job['source']).stem}_{job['cycles']}spp.f32"
    paths = {"cycles": folder / "cycles.rgb", "main": folder / "main" / name,
             "candidate": folder / f"embedded-{seed}" / name}
    row["png_sha256"] = {role: digest(folder / (role + ".png")) for role in paths}
    row["linear_files"] = {k: str(v.relative_to(out)) for k, v in paths.items()}
    write(out / "summary.json", result)
    if keep_linear:
        return
    for role, path in paths.items():
        check(path.is_file() and path.resolve() == path and digest(path) == row["images"][role],
              "refusing to remove an unrecognized temporary film")
    for path in paths.values():
        path.unlink()
    row["linear_files"] = None
    write(out / "summary.json", result)


def run_scene(args, result):
    import run
    out = args.out
    original, job = jobs(args.scene)
    result.update(compare.preflight(job))
    check(result["status"] != "blocked", "adaptive sampling blocked")
    preview = args.scene == "perfume_glass"
    binaries = {name: args.artifacts / name / "gpu_bench" for name in ("main", "candidate")}
    for path in binaries.values():
        check(path.is_file() and os.access(path, os.X_OK), f"missing executable {path}")
        raw = path.read_bytes()
        check(all(s in raw for s in (b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT")),
              f"missing CI command guard in {path}")
    hashes = {k: digest(v) for k, v in binaries.items()}
    check(hashes["main"] != hashes["candidate"], "identical binaries")
    result.update(scene=args.scene, preview=preview, binaries=hashes, size=job["size"],
                  inputs={job[k]: job[k+"_sha256"] for k in ("source", "blend")},
                  diagnostic_only=True, limitations=[
                      "No separate OIDN command telemetry in the matched CI build.",
                      "Neo camera and effective per-event clamping need cross-engine verification.",
                      "Cycles reports a GPU name and RT mode without a Metal registry ID."])
    assets, folder = out / "inputs", out / "reference"
    (assets / "native").mkdir(parents=True)
    folder.mkdir()
    compare.inputs(job, args.context, assets)
    host = run.machine_info(run.EXE)
    result["host"] = host
    queue = ProductQueue(run.Queue(out, minimum=FLOOR))
    ctx = ProductFrame(job if preview else original, 0, folder, folder, queue, run.EXE, assets)
    ctx.env.update(NB_REVIEW_GUARD_MS="100")
    write(out / "summary.json", result)
    reference = prepare_reference(ctx, original, job, args.context, host)
    result["reference"] = reference
    if not reference["psnr"]["full"]["above_floor"]:
        result["limitations"].append("Independent reference has not exceeded 40 dB. No quality verdict.")
    write(out / "summary.json", result)
    for i, seed in enumerate(job["seeds"]):
        space(out)
        check(hashes == {k: digest(v) for k, v in binaries.items()}, "binary changed")
        row = compare.measure(ctx, SimpleNamespace(folder=folder), binaries, out, i, seed,
                              process_guard=ctx.guard)
        result["rows"].append(row)
        result["cycles_project"] = ctx.pose
        retain_films(out, result, job, row, keep_linear=i == 0)
        if preview:
            space(out)
            detail_panel(out / str(seed), folder / "reference.png", ctx.boxes)
    stats = compare.summary(result["rows"], job["seeds"])
    verdict = stats.pop("status")
    result["numerical_gates"] = verdict if reference["psnr"]["full"]["above_floor"] else "reference_pending"
    result.update(stats, status="diagnostic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=lambda s: ALIASES.get(s.lower(), s.lower()),
                        choices=compare.SCENES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    args = parser.parse_args()
    if not args.artifacts.is_absolute():
        parser.error("--artifacts must be absolute")
    args.out, args.context = args.out.resolve(), args.context.resolve()
    check(not args.out.is_relative_to(args.context / "cycles-references-v2"), "read-only reference cache")
    compare.studio_fifo(args.context)
    args.out.mkdir(parents=True)
    result = dict(scene=args.scene, status="incomplete", rows=[])
    try:
        space(args.out)
        run_scene(args, result)
    except Exception as exc:
        result.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
    write(args.out / "summary.json", result)
    print(args.scene, result["status"], result.get("error", ""), flush=True)
    return int(result["status"] == "incomplete")


if __name__ == "__main__":
    sys.exit(main())
