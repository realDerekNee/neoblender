"""Complete missing product images only. One frame per unstarted role, no timing comparison."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

import compare
import products
from engine import STAMP, camera_input, cycles_policy, still_parity
from plan import HERE, check, data, digest, progression, write
import raw_pair

BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
OIDN = BLENDER.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
CONTEST = "external render, encode or compilation in lease"
PACKAGE = "ad0b976109a1b6d58cdd0ccf7b02b1c9cefa131d22f3e48fe488f68f64b48c38"
# Captured before this diagnostic, not during the unscored original ticket.
# In particular, Ticket.call stopped before main's .f32 could be hashed.
OBSERVED = {
    "phone_dark": dict(
        summary="b630d6d591ef0aedda346a5d1a411ef0d58e7b44e316d15250b729e917f97573",
        leases={"365": "5309153c89c85b282b384ac37cc1aac1ef21177dc7d27474f578a1558ea1f835"},
        main="437b917394e6e9e93558039f6d4199fa570fe9470cc7d11c7b49a6424163110d"),
    "perfume-live": dict(
        summary="f6498d6c49187ebb3fcbf01f2a5ccf9c0cfd1887f3af1b9ef09142eb7deb3944",
        leases={"ref00": "a0648b23695d0fbc171f833584d0523e351e4997f4ff054e1d4aa23df698956a",
                "ref01": "47ecd945b0f5d95a02087c77a61ff9c3dc6256fe17190d2d2b952f5e872f106b",
                "view": "bea5017571c5b39176a9c4d91210eaec28b21b1b5abb1613f0ba1bd5d8477bcb",
                "ref02": "d74e224f4e267c7d38da168258dd9511b1461a30c33b17a50f3709032050f685"},
        displays=["17bfd6fa0b7d83721cb15521b945473a9a46559f281fd08a25f338214f12f957",
                  "30d1b5dd3d2585743c1b0e9e17846d00ea40a6351892eeb6b53798e5975b09cb"],
        mean="25939a0829fc259b82446714f7827469c19a992758eb14dfe69bc947c6fc9113"),
}


def pinned(path, expected):
    check(path.resolve() == path and path.is_file() and digest(path) == expected, f"changed input: {path}")


def healthy(meta, contested):
    check(meta["limit_s"] == 570 and 0 < meta["held"] < 570 and meta["device"] is False
          and meta["events"] == [] and meta["device_streak"] == 0
          and not any(k in meta for k in ("interrupted", "watchdog", "diagnostic_error"))
          and (meta.get("observed_command_ms") is None or 0 < meta["observed_command_ms"] < 100),
          "device fault, interruption or limit")
    if contested:
        check(meta["valid"] is False and meta["error"] in (CONTEST, "empty or contested ticket")
              and {name for _, name in meta["competitors"]} == {"ffmpeg"}, "not an ffmpeg-only collision")
    else:
        check(meta["valid"] is True and not meta["competitors"] and "error" not in meta, "invalid ticket")
    check(meta["commands"] and all(c["rc"] == 0 and meta["take"] <= c["start"] < c["end"] <= meta["end"]
                                   for c in meta["commands"]), "failed or unfinished worker")


def receipt(ticket, contested):
    meta = data(ticket / "lease.json")
    healthy(meta, contested)
    check(meta["ticket"] == ticket.name and set(meta["files"]) | {"lease.json"} ==
          {f.name for f in ticket.iterdir()}, "unregistered ticket evidence")
    for file, expected in meta["files"].items():
        pinned(ticket / file, expected)
    for cmd in meta["commands"]:
        check(cmd["log"] in meta["files"], "missing worker log")
        text = (ticket / cmd["log"]).read_text()
        check(not re.search(r"NB_(?:REVIEW|OIDN)_LIMIT|retrying|falling back|using CPU|GPU failed|GPU Hang|"
                            r"device lost|MTLCommandBufferError|kIOGPU|out of budget|hardware exception", text, re.I),
              "GPU error, fallback or limit")
    return meta["commands"]


def flags(env):
    return {k: v for k, v in env.items() if k.startswith(("NB_", "HB_")) or k == "SEED"}


def previous_cycles(ctx, ticket, cmd, entry, reference):
    dest = ctx.temp / "cycles.rgb"
    opts = dict(ctx.cfg, task="cycles", dest=str(dest), reference=reference, range=list(entry),
                runs=1 if reference else 3, cycles_protocol=cycles_policy.POLICY)
    args = [BLENDER, "-b", "--factory-startup", "-Y", "-t", 6, "--python-exit-code", 1, "--python-expr",
            STAMP, "-P", HERE / "still_output.py", "-P", products.HERE / "products_pose.py",
            "-P", HERE / "blender_job.py", "--"]
    check(cmd["argv"][:-1] == list(map(str, args)) and json.loads(cmd["argv"][-1]) == opts
          and cmd["flags"] == flags(ctx.env) and cmd["log"] == "cycles.log", "changed Cycles arguments")
    log = (ticket / "cycles.log").read_text()
    row, = compare.jsonlines(log, "RESULT ")
    pose, = compare.jsonlines(log, "PRODUCT_VIEW ")
    check(ctx.pose in (None, pose) and "UNIFIED_BLENDER_02f0899d78e3" in log.splitlines()
          and row["sample_range"] == list(entry) and len(row["ms"]) == opts["runs"]
          and all(x > 0 and np.isfinite(x) for x in row["ms"]), "invalid Cycles receipt")
    if (ticket / "cycles.json").exists():
        check(data(ticket / "cycles.json") == row, "changed Cycles record")
    ctx.pose = pose
    cycles_policy.validate(row["sampling"], reference)
    ctx.bind_transport(row["transport"])
    return row


def neo_command(ctx, role, binary, seed, count):
    cap, opts = compare.volume_camera.request(ctx.w, ctx.h, ctx.cfg["saved"], sampling=ctx.sampling)
    env = dict(ctx.env, **{k: str(v) for k, v in opts.items()}, SEED=str(seed))
    if role == "main":
        env.update(NB_ADAPTIVE=str(ctx.sampling["adaptive_threshold"]), NB_ADAPTIVE_MIN="0")
        del env["NB_UNIFORM_CAMERA"]
    else:
        env["NB_STILL_METALLIB"] = "1"
    check(env["BENCH_REQUIRE_GPU"] == env["DENOISE"] == "1" and cap == ctx.job["cycles"], "wrong Neo policy")
    dest = ctx.temp / ("main" if role == "main" else f"embedded-{seed}")
    return [binary, "still", ctx.source, ctx.w, ctx.h, cap, count, dest], env


def trace_tiles(tiles, count, visual):
    # The tile diagnostic is rounded to four decimals, the physical peak to six.
    def valid(ms):
        if visual.get("hard_ms") == 250:
            return 0 < ms < 250 and ms <= visual["peak_ms"] + .000051
        return 0 < ms <= 20
    check(len(tiles) == count and all(0 < int(n) <= int(limit) <= 65536 and valid(float(ms))
                                      for limit, n, ms in tiles), "missing or exceeded serial trace limit")


def check_neo(ctx, role, log, seed, count, dest):
    report = getattr(ctx, "summary", {})
    audit = (role == "candidate" and count == 1 and report.get("visual_audit") is True
             and report["phase"] == "capture")
    guard = ctx.guard(log, ctx.transport["devices"], **({"visual_audit": True} if audit else {}))
    guard.pop("runtime_library_ms")
    compare.require_effective(log, ctx.cfg["saved"])
    hot, = compare.jsonlines(log, "BENCH_HOT ")
    row, = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"first_ms"' in s]
    cap = ctx.job["cycles"]
    path = dest / f"{ctx.source.stem}_{cap}spp.f32"
    check(hot["seed"] == seed and hot["cap"] == cap and len(hot["ms"]) == count - 1
          and row["mode"] == "still" and row["png"] == str(path.with_suffix(".png"))
          and (row["w"], row["h"], row["spp"]) == (ctx.w, ctx.h, cap)
          and row["device"] == "metal" and row["denoiser"] == "oidn-quality-metal" and row["denoise"],
          "wrong Neo frame or sample count")
    tiles = re.findall(r"^nb: trace tiles=[1-9]\d* path_cap=(\d+) .* max_paths=(\d+) max_ms=([\d.]+) ", log, re.M)
    trace_tiles(tiles, count, guard if audit else {})
    guard["actual_mean_spp"] = None
    if role == "main":
        spans = re.findall(r"^nb: commands .* span=([\d.]+) ms$", log, re.M)
        check(len(spans) == count and all(0 < float(x) < 100 for x in spans), "invalid main command spans")
        first = compare.camera_parameters(ctx.sampling, cap)[2]
        steps = [re.search(r"^hb: adaptive after\s+(\d+) spp:", s, re.M)
                 for s in re.split(r"^nb: trace tiles=", log, flags=re.M)[:-1]]
        check(len(steps) == count and all(m and int(m[1]) == first for m in steps), "missing main adaptive check")
        guard["adaptive_first"] = first
    else:
        still_parity.oidn(log, 1)
        check(log.splitlines().count(still_parity.NATIVE_NORMAL) == 1, "invalid native guides")
        camera, = compare.jsonlines(log, "CAMERA_RECEIPT ")
        guard["actual_mean_spp"] = compare.volume_camera.verify(camera, ctx.w, ctx.h, cap, sampling=ctx.sampling)
        command, = compare.jsonlines(log, "NB_METAL_COMMANDS ")
        from projects import check_peak
        check_peak(still_parity.metal_max([command]), guard if audit else {})
    return path, guard


def bind_control(ctx, cy, seed):
    cap = ctx.job["cycles"]
    cycles_policy.validate(cy["sampling"], False)
    check(cy["sample_range"] == [seed, cap, 0, cap] and cy["adaptive"] and cy["denoised"]
          and cy["threshold"] == cy["sampling"]["adaptive_threshold"], "wrong timed seed or policy")
    ctx.bind_transport(cy["transport"])
    ctx.sampling = camera_input(cy["sampling"], cap)
    return dict(sampling=cy["sampling"], devices=ctx.transport["devices"], actual_mean_spp=None)


def preview_reference(ctx, source, pins, original):
    # The mean f32 was removed by raw_pair. A later contested cycles.rgb is never a reference.
    parts = progression(ctx.job, 2)
    hashes = []
    for i, part in enumerate(parts[:3]):
        ticket = source / "tickets" / f"{ctx.label}-ref{i:02}"
        cmd, = receipt(ticket, i == 2)
        row = previous_cycles(ctx, ticket, cmd, part, True)
        if i < 2:
            hashes.append(row["rgb_sha256"])
    ticket = source / "tickets" / f"{ctx.label}-view"
    cmd, = receipt(ticket, False)
    linear = data(ticket / "linear.json")
    display = data(ticket / "display.json")
    request = json.loads(cmd["argv"][-1])
    check(cmd["log"] == "display.log" and request["task"] == "display" and request["view"] == ctx.view
          and display == dict(view=ctx.view, count=3) and linear["sha256"] == hashes
          and [im[1] for im in request["images"]] == [linear["mean"], *hashes], "unmatched preview")
    ctx.boxes = products.perfume_boxes(original, ctx.job)
    psnr = raw_pair.crosscheck(ctx.temp, ctx.boxes)
    check(psnr["display"] == pins["displays"] and not psnr["full"]["above_floor"], "changed preview")
    ctx.ref = None
    return dict(origin="preview-rgb8-only", display_sha256=pins["mean"], transport=ctx.transport,
                boxes=ctx.boxes, psnr=psnr, samples=parts[:2], linear_sha256=None)


def prepare(source, artifacts):
    pins = OBSERVED[source.name]
    pinned(source / "summary.json", pins["summary"])
    doc = data(source / "summary.json")
    scene = doc["scene"]
    original, job = products.jobs(scene)
    seed = job["seeds"][0]
    out = source.parent / (scene + "-visual")
    check(not out.exists() and not out.is_symlink(), "visual pass already reserved; never replay")
    check(doc["error"] == "ValueError: " + CONTEST and doc["size"] == job["size"]
          and all(doc[k] == v for k, v in compare.preflight(job).items()), "wrong scene or prior execution")
    package = source.parent / "package-fea703ff/checks.json"
    pinned(package, PACKAGE)
    ci = data(package)
    check(ci["status"] == "package_verified" and ci["run"] == artifacts.parent.name, "unexpected CI package")
    binaries = {}
    for role in ("main", "candidate"):
        binary = artifacts / role / "gpu_bench"
        pinned(binary, ci["files"][role + "/gpu_bench"])
        pinned(binary.parent / "revision", ci["files"][role + "/revision"])
        check(ci["files"][role + "/gpu_bench"] == doc["binaries"][role] and os.access(binary, os.X_OK),
              "changed build")
        binaries[role] = binary
    pinned(BLENDER, doc["host"]["blender"])
    check(digest(OIDN) == doc["host"]["oidn"], "changed OIDN")
    for k in ("source", "blend"):
        pinned(source / "inputs" / job[k], job[k + "_sha256"])
        check(doc["inputs"][job[k]] == job[k + "_sha256"], "changed scene")
    folder = source / "reference"
    temp = source / str(seed)
    ctx = products.ProductFrame(job, 0, folder, folder, None, BLENDER, source / "inputs")
    ctx.env.update(NB_REVIEW_GUARD_MS="100", NB_OIDN_LIB=str(OIDN))
    tickets = source / "tickets"
    expected = {ctx.label + "-" + k: sha for k, sha in pins["leases"].items()}
    check({p.name for p in tickets.iterdir()} == set(expected), "unexpected prior ticket")
    for name, sha in expected.items():
        pinned(tickets / name / "lease.json", sha)
    check(not any((source / str(s)).exists() for s in job["seeds"][1:]) and
          not (source / "cache/candidate").exists(), "unregistered product run")
    if doc["preview"]:
        check(not temp.exists() and not (source / "cache").exists(), "prior attempt")
        ref = preview_reference(ctx, source, pins, original)
    else:
        ref = doc["reference"]
        check(data(folder / "evidence.json") == ref and ref["origin"] == "v2"
              and sum(p[3] for p in ref["samples"]) >= 4*job["cycles"]
              and not set(job["seeds"]).intersection(p[0] for p in ref["samples"]), "wrong reference")
        ctx.bind_transport(ref["transport"])
        ctx.ref = compare.read(folder / "reference.rgb", ctx.shape, ref["linear_sha256"])
        ctx.boxes = ref["boxes"]
    pinned(folder / "reference.png", ref["display_sha256"])
    check(ctx.transport["backend"] == "GPU" and ctx.transport["rt"] == "ON" and ctx.transport["persistent"]
          and ctx.transport["res"] == job["size"] and ctx.transport["saved"] == ctx.cfg["saved"]
          and ctx.view["view"] == "AgX" and ctx.view["frame"] == 0, "changed transport")
    ctx.env.update(compare.PACED)
    row = dict(seed=seed, order=[], images={}, linear={}, display_psnr_db={}, png_sha256={}, receipts={},
               tickets={}, linear_files={})
    films = {}
    if str(seed) in pins["leases"]:
        ticket = tickets / f"{ctx.label}-{seed}"
        cmds = receipt(ticket, True)
        check([c["log"] for c in cmds] in (["cycles.log"], ["cycles.log", "main.log"])
              and {f.name for f in temp.iterdir()} == ({"cycles.rgb"} if len(cmds) == 1 else {"cycles.rgb", "main"}),
              "unregistered or previously started arm")
        ctx.temp = temp
        ctx.cfg.update(scratch=str(temp))
        cy = previous_cycles(ctx, ticket, cmds[0], (seed, job["cycles"], 0, job["cycles"]), False)
        row["receipts"]["cycles"] = bind_control(ctx, cy, seed)
        films["cycles"] = temp / "cycles.rgb"
        row["images"]["cycles"] = cy["rgb_sha256"]
        if len(cmds) == 2:
            args, env = neo_command(ctx, "main", binaries["main"], seed, 3)
            env["NB_CACHE_DIR"] = str(source / "cache/main")
            check(cmds[1]["argv"] == list(map(str, args)) and cmds[1]["flags"] == flags(env), "changed main arguments")
            films["main"], row["receipts"]["main"] = check_neo(
                ctx, "main", (ticket / "main.log").read_text(), seed, 3, args[-1])
            row["images"]["main"] = pins["main"]
        for role, path in films.items():
            pinned(path, row["images"][role])
            compare.read(path, ctx.shape, row["images"][role])
            row["tickets"][role] = str(ticket.relative_to(source.parent))
            row["order"].append(role)
    ctx.out = ctx.temp = out / str(seed)
    ctx.cfg.update(scratch=str(ctx.temp))
    ctx.env.update(TMPDIR=str(ctx.temp))
    result = {k: doc[k] for k in ("scene", "seeds", "size", "cap", "host", "inputs", "binaries", "review_required")}
    result.update(status="incomplete", diagnostic_only=True, visual_only=True, timing_valid=False,
                  rows=[row], original=source.name, original_sha256=pins, reference=ref, revisions=ci["revisions"],
                  prior_roles=list(films), limitations=doc["limitations"] + [
                      "Separate tickets, one visual frame per missing role. No performance or quality verdict.",
                      "Original ticket affected by external ffmpeg. Original hashes pinned before visual pass."])
    if ctx.ref is None:
        result["limitations"].append("No retained linear reference. Below 40 dB. RGB8 comparisons only.")
    return ctx, out, result, binaries, films


def check_assets(ctx, source, result, binaries):
    pins = result["original_sha256"]
    pinned(source / "summary.json", pins["summary"])
    # An earlier rejected reference reservation can be empty. Never work
    # around a previously started command by changing the output directory.
    for path in source.parent.glob(f"*/tickets/{ctx.label}-*"):
        if path.parent.parent in (source, ctx.out.parent):
            continue
        rec = data(path / "lease.json")
        check(rec["commands"] == [] and rec["error"] == "busy before first command"
              and rec["device"] is False and rec["events"] == [] and rec["files"] == {}
              and "watchdog" not in rec and "diagnostic_error" not in rec,
              f"another attempt exists in {path}")
    tickets = source / "tickets"
    check({p.name for p in tickets.iterdir()} == {f"{ctx.label}-{k}" for k in pins["leases"]},
          "another ticket appeared")
    for k, sha in pins["leases"].items():
        pinned(tickets / f"{ctx.label}-{k}/lease.json", sha)
    for name, sha in result["inputs"].items():
        pinned(source / "inputs" / name, sha)
    for role, path in binaries.items():
        pinned(path, result["binaries"][role])
    pinned(source / "reference/reference.png", result["reference"]["display_sha256"])
    check(digest(OIDN) == result["host"]["oidn"] and digest(BLENDER) == result["host"]["blender"],
          "changed worker")


def one_ticket(ctx, source, result, binaries, label, tag, work):
    """Always exit the FIFO before reading the lease's device and watchdog evidence."""
    path = ctx.out.parent / "tickets" / label
    try:
        with ctx.queue.take(label) as t:
            check_assets(ctx, source, result, binaries)
            products.space(t.path)
            work(t)
    except ValueError as exc:
        if str(exc) not in (CONTEST, "empty or contested ticket"):
            raise
        # The queue rejects contested clocks. A fully completed film is
        # still usable here if the *only* issue was an external encoder.
        contested = True
    else:
        contested = False
    cmd, = receipt(path, contested)
    products.space(path)
    check(cmd["log"] == tag + ".log", "unexpected worker")
    log = (path / cmd["log"]).read_text()
    if tag in ("cycles", "display"):
        pose, = compare.jsonlines(log, "PRODUCT_VIEW ")
        check(pose == ctx.pose and "UNIFIED_BLENDER_02f0899d78e3" in log.splitlines(), "changed view")
    result.setdefault("leases", {})[label] = dict(sha256=digest(path / "lease.json"), contested=contested)
    return log


def complete(ctx, out, result, binaries, films, source):
    row, = result["rows"]
    seed = row["seed"]
    label = f"{ctx.label}-visual-{seed}"
    ctx.temp.mkdir()
    result["cycles_project"] = ctx.pose
    ref = source / "reference/reference.png"

    def ticket(suffix, tag, work):
        return one_ticket(ctx, source, result, binaries, label + "-" + suffix, tag, work)

    def display(roles):
        products.space(out)
        files = [(role, films[role]) for role in roles]
        for role, path in files:
            row["linear_files"][role] = str(path.relative_to(source.parent))
            pinned(path, row["images"][role])
            pixels = compare.read(path, ctx.shape, row["images"][role])
            if ctx.ref is not None:
                row["linear"][role] = compare.score(pixels, ctx.ref)
        write(out / "summary.json", result)
        log = ticket("display-" + "-".join(roles), "display", lambda t: ctx.display(t, "display", files))
        report, = compare.jsonlines(log, "RESULT ")
        check(report == dict(view=ctx.view, count=len(roles)), "incomplete display conversion")
        for role, path in files:
            pinned(path, row["images"][role])
            png = ctx.out / (role + ".png")
            with Image.open(png) as image, Image.open(ref) as reference:
                row["display_psnr_db"][role] = raw_pair.display_psnr(np.asarray(image), np.asarray(reference))["db"]
            row["png_sha256"][role] = digest(png)
        write(out / "summary.json", result)

    if films:
        display(list(films))
    for role in compare.ENGINES:
        if role in films:
            continue
        check(role not in row["order"], "duplicate visual role")
        row["order"].append(role)
        row["tickets"][role] = str(out.relative_to(source.parent) / "tickets" / f"{label}-{role}")
        write(out / "summary.json", result)
        if role == "cycles":
            path = ctx.temp / "cycles.rgb"
            opts = dict(task="visual", seed=seed, dest=str(path), transport=ctx.transport,
                        cycles_protocol=cycles_policy.POLICY)
            log = ticket(role, role, lambda t: ctx.bg(t, role, products.HERE / "product_visual_cycles.py", opts))
            cy, = compare.jsonlines(log, "RESULT ")
            row["receipts"][role] = bind_control(ctx, cy, seed)
            row["images"][role] = cy["rgb_sha256"]
        else:
            with compare.worker_home(ctx, out / "cache" / role):
                args, env = neo_command(ctx, role, binaries[role], seed, 1)
                tag = "native" if role == "candidate" else role
                log = ticket(role, tag, lambda t: t.call(tag, args, env))
            path, row["receipts"][role] = check_neo(ctx, role, log, seed, 1, args[-1])
            row["images"][role] = digest(path)
        films[role] = path
        display([role])
    if ctx.ref is None:
        products.detail_panel(ctx.out, ref, ctx.boxes)
    else:
        images = {name: np.array(Image.open(ctx.out / (name + ".png"))) for name in films}
        images["ref"] = np.array(Image.open(ref))
        row["gates"] = {a + "_vs_" + b: compare.compare(ctx, images, row["linear"], a, b)
                        for a, b in (("candidate", "main"), ("candidate", "cycles"), ("main", "cycles"))}
    result.update(status="diagnostic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--offline", action="store_true", help="only read and validate prior evidence")
    args = parser.parse_args()
    source = args.source.resolve()
    if source.name not in OBSERVED:
        parser.error("unregistered source, review the ticket and hashes first")
    ctx, out, result, binaries, films = prepare(source, args.artifacts.resolve())
    check_assets(ctx, source, result, binaries)
    print(result["scene"], "existing", list(films), "missing", [k for k in compare.ENGINES if k not in films],
          "reference_dB", result["reference"]["psnr"]["full"]["db"], "output", out, flush=True)
    if args.offline:
        return 0
    products.space(out.parent)
    leases = compare.studio_fifo(args.context.resolve())
    import run
    check(run.machine_info(BLENDER) == result["host"], "machine differs from original")
    out.mkdir()  # Permanent one-shot reservation, including crashes and failed leases.
    write(out / "summary.json", result)
    try:
        ctx.queue = products.ProductQueue(leases.Queue(out, minimum=products.FLOOR))
        complete(ctx, out, result, binaries, films, source)
    except Exception as exc:
        result.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
    write(out / "summary.json", result)
    print(result["scene"], result["status"], result.get("error", ""), flush=True)
    return int(result["status"] != "diagnostic")


if __name__ == "__main__":
    sys.exit(main())
