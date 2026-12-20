"""Run continuous Spring takes and independent references using the shared GPU lease."""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import native
import official
from audit import HALVES, SEEDS
from linear_groups import SAMPLES
from linear_groups import SEEDS as HIGH
from run import BLENDER, ROOT, guarded


def cycles(tag, steps, spp, seed):
    sweep = ",".join(f"{spp}:{seed}:1" for _ in steps)
    args = SimpleNamespace(
        tag=tag,
        backend="cycles",
        scenes=["spring"],
        debug=False,
        compositor="project",
        sweep=sweep,
        strategy="build",
        aux_passes=False,
        software_bvh=False,
        optimization=None,
        states=None,
        take=steps,
    )
    os.environ.update(
        CYCLES_CONCURRENT_STATES_MAX="2097152",
        CYCLES_CONCURRENT_STATES_GROW_PERCENT="0",
    )
    output = ROOT / "r3" / tag / "spring/cycles"
    for attempt in range(16):
        try:
            return official.execute(args, "spring")
        except RuntimeError as error:
            if "discard 0 {" not in str(error):
                raise
            print("discarded", tag, attempt, error, flush=True)
            output.rename(output.with_name(f"contested-{time.time_ns()}"))
            check_space()
    raise RuntimeError("GPU contention")


def check_space():
    if shutil.disk_usage(".").free < 680 << 20:
        raise RuntimeError("insufficient space for the next proof")


def reference(prefix):
    for spp, seeds in [(32, SEEDS[1:]), (128, HALVES), (SAMPLES["spring"], HIGH)]:
        for seed in seeds:
            # Release the lock between long exposures. Result hashes and
            # the evaluated pose are retained independently at every step.
            for j in range(1, 5):
                check_space()
                tag = prefix + f"r{seed}f{j}"
                out = ROOT / "r3" / tag / "spring/cycles"
                if (out / "result.json").exists():
                    continue
                print(tag, time.ctime(), flush=True)
                cycles(tag, [j], spp, seed)


def export(prefix, source, controls=False):
    out = ROOT / "takes" / prefix
    out.mkdir(parents=True, exist_ok=False)
    src = (ROOT / "r4" / source / "spring").resolve()
    asset = official.asset("spring").resolve()
    with asset.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != json.loads((src / "result.json").read_text())["sha256"]
        ):
            raise ValueError("different scene")
    command = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        str(asset),
        "-t",
        "6",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).with_name("take_export.py").resolve()),
        "--",
        str(src),
        str(out.resolve()),
    ]
    if controls:
        command.insert(-2, "--controls")
    stats = guarded(command, out, watch_compiler=True)
    (data,) = [
        json.loads(line[7:])
        for line in (out / "run.log").read_text().splitlines()
        if line.startswith("RESULT ")
    ]
    (out / "result.json").write_text(
        json.dumps(dict(data, source=source, **stats), indent=2)
    )
    print([row["ms"] for row in data["rows"]], flush=True)


def replay(prefix, take, spp, seed):
    packet = json.loads((ROOT / "takes" / take / "result.json").read_text())
    params = SimpleNamespace(
        action="paired",
        tag=prefix,
        source=packet["source"],
        keys=["spring"],
        spp=spp,
        repeat=5,
        seed=seed,
        replay=False,
        compositor="project",
        edits=None,
        shared_film=True,
        take=take,
    )
    check_space()
    native.run(params, "spring")

    def read(path):
        return json.loads((path / "result.json").read_text())

    base = ROOT / "r4"
    a = read(ROOT / "takes" / take)
    b = read(base / prefix / "spring")
    c = read(base / ("c" + prefix) / "spring")
    for i, (exported, update, post) in enumerate(
        zip(a["rows"], b["frame_updates"], c["rows"], strict=True)
    ):
        assert (
            exported["moved"] == update["moved"]
            and exported["meshes"] == update["meshes"]
            and exported["frame"] == post["frame"]
        )
        print(
            i,
            round(exported["ms"] + b["ms"][i] + b["handoff_ms"][i] + post["ms"], 2),
            round(update["ms"], 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument(
        "action", choices=["pilot", "timed", "reference", "export", "native"]
    )
    p.add_argument("--controls", action="store_true")
    p.add_argument("--take")
    p.add_argument("--source", default="mesh12")
    p.add_argument("--spp", type=int, default=12)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    args = p.parse_args()
    if (
        not args.prefix.isalnum()
        or not args.source.isalnum()
        or (args.take and not args.take.isalnum())
    ):
        p.error("use a fresh alphanumeric tag")
    if args.action == "native":
        if not args.take:
            p.error("provide an exported take")
        replay(args.prefix, args.take, args.spp, args.seed)
    elif args.action == "export":
        export(args.prefix, args.source, args.controls)
    elif args.action == "reference":
        reference(args.prefix)
    else:
        cycles(
            args.prefix, list(range(5)), 1 if args.action == "pilot" else 32, SEEDS[0]
        )
