#!/usr/bin/env python3
"""Compare two release directories on CPU. See docs/CPU_RENDERING.md.

Each directory contains neoblender and examples/gpu_bench (bench-linear).
Keep one priming pair out of the summaries. Alternate executable order
within each scene and rotate scene order to balance thermal effects.
"""

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("hot-raw", "hot-denoised", "cli-raw", "cli-denoised")
ARMS = ("base", "candidate")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def executables(root, modes):
    suffix = ".exe" if os.name == "nt" else ""
    files = {}
    if any(mode.startswith("hot") for mode in modes):
        name = "gpu_bench" + suffix
        path = root / "examples" / name
        files["hot"] = path if path.is_file() else root / name
    if any(mode.startswith("cli") for mode in modes):
        files["cli"] = root / ("neoblender" + suffix)
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def measure(args, binaries, arm, scene, mode, trial):
    work = args.out / arm
    work.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_", "BENCH_"))}
    env.update(
        NB_DEVICE="cpu", NB_DISABLE_METAL="1", NB_OIDN_DEVICE="cpu", NEOBLENDER_DAEMON="0",
        NB_CACHE_DIR=str(work / "cache"), NB_ADAPTIVE="0", BENCH_DEVICE="cpu", SEED="42",
    )
    kind, output = mode.split("-")
    exe = binaries[arm][kind]
    if kind == "hot":
        env.update(DENOISE="0" if output == "raw" else "1", NB_BENCH_LINEAR="1")
        stem = f"{scene.stem}_{args.spp}spp"
        cmd = [exe, "still", scene, args.width, args.height, args.spp, args.repeats + 2, work]
    else:
        stem = scene.stem
        cmd = [exe, "eval", scene, "--pathtrace", work / (stem + ".png"),
               "-W", args.width, "-H", args.height, "-s", args.spp, "--device", "cpu", "--json"]
        if output == "raw":
            cmd.append("--no-denoise")
    start = time.perf_counter()
    proc = subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, capture_output=True, text=True, timeout=args.timeout)
    elapsed = (time.perf_counter() - start) * 1000
    if proc.returncode:
        raise RuntimeError(f"{arm} {mode} {scene.name}\n{proc.stderr[-1400:]}\n{proc.stdout[-600:]}")
    row = dict(arm=arm, mode=mode, scene=scene.stem, trial=trial, png=digest(work / (stem + ".png")))
    info = json.loads(proc.stdout.splitlines()[-1])
    if kind == "hot":
        line = next((x for x in proc.stderr.splitlines() if x.startswith("BENCH_HOT ")), None)
        if not line:
            raise RuntimeError("Build gpu_bench with --features bench-linear")
        data = json.loads(line.split(" ", 1)[1])
        # The example already omits the first frame. Its final frame
        # captures linear RGB for verification and is also excluded.
        ms = data["ms"][:-1]
        size = info["w"], info["h"], info["spp"]
        if len(ms) != args.repeats or data["seed"] != 42 or data["cap"] != args.spp:
            raise ValueError("Unexpected sample or timing record")
        linear = work / (stem + ".f32")
        pixels = array.array("f", linear.read_bytes())
        if sys.byteorder != "little":
            pixels.byteswap()
        if len(pixels) != 3 * args.width * args.height or not all(map(math.isfinite, pixels)):
            raise ValueError("Invalid linear RGB output")
        row.update(ms=statistics.median(ms), first=info["first_ms"], hot=ms,
                   trace=data["trace"][:-1], linear=digest(linear))
    else:
        info = info["artifacts"][0]["details"]
        size = info["width"], info["height"], info["requested_spp"]
        row.update(ms=elapsed, trace=info["trace_ms"], internal=info["ms"], denoise=info["denoise_ms"])
    if size != (args.width, args.height, args.spp) or info["device"] != "cpu":
        raise ValueError(f"Unexpected render configuration: {info}")
    if (info["denoiser"] == "none") != (output == "raw"):
        raise ValueError(f"Unexpected denoiser: {info}")
    row.update(device=info["device"], denoiser=info["denoiser"])
    return row


def summarize(runs):
    rows = [r for r in runs if r["trial"] >= 0]
    groups = [[r for r in rows if r["arm"] == a] for a in ARMS]
    old, new = ([r["ms"] for r in g] for g in groups)
    paired = [x / y for x, y in zip(old, new)]
    before, after = statistics.median(old), statistics.median(new)
    result = dict(scene=rows[0]["scene"], mode=rows[0]["mode"], baseline=before, candidate=after,
                  speedup=before / after, paired=statistics.median(paired), n=len(paired),
                  wins=sum(p > 1 for p in paired), denoisers=sorted({r["denoiser"] for r in rows}))
    for key in ("png", "linear"):
        if key in rows[0]:
            result[key + "_identical"] = len({r[key] for r in rows}) == 1
            result[key + "_unique"] = [len({r[key] for r in g}) for g in groups]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scene", type=Path, action="append", help="Repeat to replace the default four examples.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["hot-raw", "cli-raw", "cli-denoised"])
    parser.add_argument("--require-identical", action="store_true", help="Fail on any PNG or linear RGB difference.")
    for name, default in (("rounds", 8), ("repeats", 4), ("spp", 8), ("width", 320), ("height", 192), ("timeout", 240)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.rounds, args.repeats, args.spp, args.width, args.height, args.timeout) < 1:
        parser.error("Counts, dimensions and timeout must be positive")
    scenes = [p.resolve() for p in args.scene] if args.scene else sorted((ROOT / "examples").glob("0[1234]_*.nb"))
    if not scenes or len({p.stem for p in scenes}) != len(scenes) or len(set(args.modes)) != len(args.modes):
        parser.error("Specify unique modes and distinct scene names")
    binaries = {a: executables(getattr(args, a).resolve(), args.modes) for a in ARMS}
    report = dict(parameters={k: v for k, v in vars(args).items() if k not in (*ARMS, "scene", "out")},
                  scenes={p.stem: digest(p) for p in scenes},
                  binaries={a: {k: digest(v) for k, v in binaries[a].items()} for a in ARMS},
                  rows=[], summary=[])
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "runs.json"
    for mode in args.modes:
        for i in range(-1, args.rounds):
            pivot = max(i, 0) % len(scenes)
            for scene in scenes[pivot:] + scenes[:pivot]:
                arms = ARMS if (i + scenes.index(scene)) % 2 == 0 else ARMS[::-1]
                pair = [measure(args, binaries, arm, scene, mode, i) for arm in arms]
                report["rows"].extend(pair)
                path.write_text(json.dumps(report, indent=2))
                if args.require_identical and any(pair[0].get(k) != pair[1].get(k) for k in ("png", "linear")):
                    raise ValueError(f"Output mismatch for {scene.stem} {mode}, round {i}")
            print(f"{mode} {i + 1}/{args.rounds}", flush=True)
        for scene in scenes:
            entry = summarize([r for r in report["rows"] if r["scene"] == scene.stem and r["mode"] == mode])
            report["summary"].append(entry)
            path.write_text(json.dumps(report, indent=2))
            print(f"{mode} {scene.stem} {entry['baseline']:.2f} -> {entry['candidate']:.2f} ms, "
                  f"{entry['speedup']:.2f}x, {entry['wins']}/{entry['n']} wins, PNG equal={entry['png_identical']}",
                  flush=True)
            if args.require_identical and not (entry["png_identical"] and entry.get("linear_identical", True)):
                raise ValueError(f"Non-deterministic output for {scene.stem} {mode}")


if __name__ == "__main__":
    main()
