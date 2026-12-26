"""Advance Lone Monk's two independent Cycles sums in a private v2 cache."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

from projects import (BLENDER, FLOOR, ROOT, SCENES, TARGETS, CheckedQueue, Frame, camera_control,
                      check, check_space, data, details, digest, passes, project, read, score, write)
from plan import checksum, complete
from quality import inspect_ticket
import raw_pair
import reference_cache

NAME = "lone-monk"
JOB = SCENES[NAME]
OIDN = BLENDER.parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
EXTRA = 260_000_000  # Input, rolling sums, a new arm, output proofs and scratch RGBs.


def reserve(path, size):
    check(shutil.disk_usage(path).free >= FLOOR + size, f"need 4 GB plus {size} bytes")


class PrivateEntry(reference_cache.Entry):
    def save(self, ctx, parts, sums, history):
        # Account for the atomic replacement .npy and three RGBs before the next display ticket.
        reserve(self.path, 105_000_000)
        super().save(ctx, parts, sums, history)

    def publish(self, ctx, revision):
        reserve(self.path, 85_000_000)
        super().publish(ctx, revision)


def origin(context, ctx):
    root = context / "cycles-references-v2"
    # This manifest supplies the registered Studio fingerprint only. Entry
    # independently reconstructs the Lone Monk key from its own script/input hashes.
    manifest, = (root / "spring").glob("5.3.0-02f0899d78e3/000/*/manifest.json")
    studio = data(manifest)["keys"]["studio"]
    check(digest(BLENDER) == studio["blender"] and digest(OIDN) == studio["oidn"],
          "Blender or OIDN differs from the registered reference producer")
    source = reference_cache.Entry(root, ctx, studio)
    check(source.checkpoint.is_file() and not source.manifest.exists(), "no pending v2 entry on this Studio")
    before = digest(source.checkpoint)
    parts, hashes, sums, history = source.restore(ctx)
    camera_control(ctx.transport, TARGETS[NAME])
    check(len(history) == complete(parts, JOB) and len(hashes) == len(parts), "not a complete paired boundary")
    for i, step in enumerate(history):
        check(step["view"] == raw_pair.view_name(ctx.label, i+1)
              and step["per_arm"] == (i+1) * 256, "wrong recorded progression")
        inspect_ticket(source.path, step["view"])
    _, _, proof = raw_pair.combine(ctx, sums, parts)
    check(proof == data(source.tickets / history[-1]["view"] / "linear.json")
          and raw_pair.crosscheck(source.folder, [])["full"] == history[-1]["full"],
          "pending reference does not reproduce its last completed display")
    check(before == digest(source.checkpoint), "source checkpoint changed during validation")
    return source, studio, dict(key=source.key, pending_sha256=before, blocks=len(parts),
                                rounds=len(history), last=history[-1])


def verify_host(studio):
    raw = subprocess.check_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], timeout=30)
    hw, = json.loads(raw)["SPHardwareDataType"]
    uid = hw.get("platform_UUID") or hw.get("serial_number")
    check(uid and checksum(uid) == studio["machine"] and hw["chip_type"] == studio["chip"]
          and platform.mac_ver()[0] == studio["os"], "different Studio or OS")


def private_copy(source, store, start):
    """Copy the two sums and only the committed receipts. No shared file is linked or edited."""
    pending = data(source.checkpoint)
    names = [f"{NAME}-000-ref{i:02}" for i in range(start["blocks"])]
    names += [step["view"] for step in pending["history"]]
    for label in names:
        src = source.tickets / label
        dest = store.tickets / label
        dest.mkdir()
        for file in src.iterdir():
            check(file.is_file() and not file.is_symlink(), "unexpected source evidence")
            check_space(dest)
            shutil.copyfile(file, dest / file.name)
    for name, sha in pending["arrays"]:
        src = source.path / name
        check(src.parent == source.path and not src.is_symlink(), "invalid sum path")
        reserve(store.path, src.stat().st_size)
        dest = store.path / name
        shutil.copyfile(src, dest)
        check(digest(dest) == sha, "changed sum during private copy")
    shutil.copyfile(source.checkpoint, store.checkpoint)
    check(digest(store.checkpoint) == start["pending_sha256"], "changed source boundary")


def score_completed(out, ctx, store):
    """Evaluate only this directory's measured films. Keep the timing record immutable."""
    if not (out / "summary.json").is_file():
        return None
    timed = data(out / "summary.json")
    if timed.get("status") != "diagnostic":
        return None
    check(timed["scene"] == NAME and timed["target"] == TARGETS[NAME]
          and timed["inputs"] == store.keys["inputs"], "different timed scene")
    records = []
    for index, row in enumerate(timed["rounds"], 1):
        check(row["seed"] == 17431 and set(row["arms"]) == {"candidate", "cycles"}, "wrong timed pair")
        folder = out / f"round-{index}"
        metrics = {}
        for role, arm in row["arms"].items():
            check(arm["status"] == "measured" and arm["ticket"] == f"{ctx.label}-{index}-{role}",
                  "unverified timed worker")
            inspect_ticket(out, arm["ticket"])
            ticket = out / "tickets" / arm["ticket"]
            if role == "cycles":
                result = data(ticket / "cycles.json")
                ctx.bind_transport({k: result[k] for k in ("version", "configured", "project_device", "transport")})
                expected = result["rows"][-1]["rgb_sha256"]
            else:
                expected = data(ticket / "post.json")["rows"][-1]["sha"]
            check(arm["rgb_sha256"] == expected and digest(folder / role / "frame.png") == arm["png_sha256"],
                  "timed image changed")
            metrics[role] = score(read(folder / role / "frame.rgb", ctx.shape, expected), ctx.ref)
        linear = passes(metrics["candidate"], metrics["cycles"])
        # Place new panels in the independent cache, outside the original timing evidence.
        regions = details(ctx, folder, {"png": store.folder / "reference.png"},
                          panel=store.path / f"detail-{index}.png")
        records.append(dict(linear=metrics, linear_pass=linear, crops=regions,
                            quality=linear and all(crop["passed"] for crop in regions)))
    return dict(summary_sha256=digest(out / "summary.json"), reference=ctx.refhash, rounds=records)


def extend(args, cache, scratch, result):
    original = Frame(JOB, 0, ROOT, ROOT, None, None, ROOT)
    source, studio, start = origin(args.context, original)
    result["origin"] = start
    verify_host(studio)
    src, result["inputs"] = project(args.context, JOB, scratch)
    ctx = Frame(JOB, 0, cache, scratch, None, BLENDER, scratch)
    ctx.source, ctx.cfg["blend"] = src, str(src)
    ctx.env.update(NB_OIDN_LIB=str(OIDN), NB_REVIEW_GUARD_MS="100")
    store = PrivateEntry(cache, ctx, studio)
    result["cache"] = str(store.path)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with store.writer():
        private_copy(source, store, start)
        ctx.out = store.folder
        ctx.queue = CheckedQueue(args.context, store.path)
        try:
            raw_pair.acquire(ctx, None, studio, store, max_rounds=start["rounds"] + args.rounds)
        except raw_pair.ReferencePending:
            pending = data(store.checkpoint)
            step = pending["history"][-1]
            check(not step["full"]["above_floor"] and len(pending["history"]) == start["rounds"] + args.rounds,
                  "unexpected reference stop")
            result.update(status="pending", latest=step, score=None)
        else:
            store.publish(ctx, revision)
            store.load(ctx)
            result.update(status="verified", linear_sha256=ctx.refhash, psnr=ctx.psnr["full"],
                          score=score_completed(args.out, ctx, store))
    check(digest(source.checkpoint) == start["pending_sha256"], "source changed independently")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, default=Path.home() / "Documents/.neoblender-context")
    parser.add_argument("--out", type=Path, help="this run's lone-monk directory")
    parser.add_argument("--rounds", type=int, default=1, help="additional complete pairs, default 1")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.context = args.context.resolve()
    if args.offline:
        project(args.context, JOB, None)
        frame = Frame(JOB, 0, ROOT, ROOT, None, None, ROOT)
        print(json.dumps(origin(args.context, frame)[2], indent=2))
        return
    if args.out is None or args.rounds < 1:
        parser.error("specify --out and a positive number of rounds")
    args.out = args.out.resolve()
    reserve(args.out if args.out.is_dir() else args.out.parent, EXTRA)
    if (args.out / "summary.json").is_file():
        timed = data(args.out / "summary.json")
        check(timed["scene"] == NAME and timed["status"] == "diagnostic",
              "do not replay a failed or unfinished scene")
    cache = args.out / "reference-v2"
    cache.mkdir(parents=True)
    result = dict(scene=NAME, status="incomplete", additional_rounds=args.rounds, start=time.time())
    try:
        with tempfile.TemporaryDirectory(dir=cache, prefix=".scratch-") as work:
            extend(args, cache, Path(work), result)
    except BaseException as exc:
        result.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["end"] = time.time()
        write(cache / "result.json", result)
    print(result["status"], cache / "result.json")


if __name__ == "__main__":
    main()
