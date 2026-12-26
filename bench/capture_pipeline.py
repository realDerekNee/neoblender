#!/usr/bin/env python3
"""Compare two release CLIs on a pooled Three.js capture, including writes and readback.

Needs macOS or Linux, Python 3.10+ and FFmpeg. Use a fresh report path.
Peak RSS comes from wait4 for the CLI. It is not the sum of all processes.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FRAMES = 192, 120, 14
BUNDLE = ("out.mp4", "out.glb", "out.usda")
CASES = {
    "load": (),
    "glb": ("out.glb",),
    "usd": ("out.usda",),
    "movie": ("out.mp4",),
    "bundle": BUNDLE,
    "mixed": (*BUNDLE, "studio.png", "trace.png"),
    "sampled": (*BUNDLE, "studio.png"),
    "relight": ("out.mp4",),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def fixtures(root, env, baseline, n, cases):
    # Use the native frontend as a schema fixture. Never start Blender.
    seed = root / "seed.json"
    subprocess.run([baseline, "bpy", ROOT / "examples/05_bpy_compat.py", "--native-only",
                    "--ir", seed, "--json"], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
    scene = json.loads(seed.read_bytes())
    scene["cameras"][0].update(position=[1.2, -3.4, 2.1], target=[0, 0, 0], up=[0., 0., 1.],
                               lens_mm=43., dof_focus_dist=4., dof_fstop=2.8)
    next(iter(scene["objects"].values()))["transform"]["translation"] = [0., 0., 0.]
    scene["environment"].update(strength=.24, bg_color=[.15, .22, .33])
    # A single, flat-shaded height field with shared vertex IDs.
    verts, faces, uvs, normals = [], [], [], []
    for j in range(n + 1):
        for i in range(n + 1):
            k = len(verts)
            u, v = i / n, j / n
            x, y = u * 3.2 - 1.6, v * 2.3 - 1.15
            z = .08 * math.cos(x * 9) * math.sin(y * 10) + .12 * math.sin(x * 4 + y * 5)
            vx = .72 * math.sin(x * 9) * math.sin(y * 10) - .48 * math.cos(x * 4 + y * 5)
            vy = -.8 * math.cos(x * 9) * math.cos(y * 10) - .6 * math.cos(x * 4 + y * 5)
            inv = 1 / math.sqrt(vx * vx + vy * vy + 1)
            verts.append([round(t, 7) for t in (x, y, z)])
            normals.append([round(t * inv, 7) for t in (vx, vy, 1)])
            uvs.append([round(u, 7), round(v, 7)])
            if i and j:
                faces.extend([[k-n-2, k-n-1, k], [k-n-2, k, k-1]])
    mesh = next(iter(scene["meshes"].values()))
    mesh.update(positions=verts, normals=normals, uvs=uvs, indices=faces, smooth_angle_deg=0.)
    stage = {k: scene[k] for k in ("objects", "lights", "cameras", "environment")}
    stage["render"] = {"look": "agx", "exposure": 0.}
    frames = []
    for i in range(FRAMES):
        t = i / (FRAMES - 1)
        f = copy.deepcopy(stage)
        f["cameras"][0].update(position=[1.2 - 1.4*t, -3.4, 2.1], lens_mm=43 + 7*t,
                                dof_focus_dist=3.6 + .65*t, dof_fstop=2. + 1.4*t)
        frames.append(f)
    for variant in {"sampled", "relight"}.intersection(cases) | {"rigid"}:
        frames_for_file = copy.deepcopy(frames)
        for i, f in enumerate(frames_for_file):
            if variant == "sampled":
                f["render"]["exposure"] = .2 * (i % 3)
            if variant == "relight":
                t = i / (FRAMES - 1)
                light = f["lights"][0]
                light["kind"].update(position=[-1.9 + 3.8*t, -2.2, 2.5 + math.sin(t*math.pi)],
                                     target=[0., 0., 0.], size=[1.8+t, 2.])
                light.update(energy=140 + 60*t, color=[1., .45 + t*.5, .18 + t*.8])
        doc = dict(fps=24, width=WIDTH, height=HEIGHT, meshes=scene["meshes"], materials=scene["materials"],
                   frames=frames_for_file, format="neoblender-three-capture-v1")
        with (root / (variant + ".json")).open("w") as fp:
            json.dump(doc, fp, separators=(",", ":"))


def trial(root, env, exe, src, case):
    names = CASES[case]
    cmd = [exe, "render", src, "--device", "cpu", "-W", str(WIDTH), "-H", str(HEIGHT),
           "--frame", "7", "--json"]
    if "out.mp4" in names:
        cmd.extend(["-s", "2", "--seed", "73", "--mp4", "out.mp4", "--mp4-range", "1:12"])
        cmd.append("--temporal-filter=centered" if case == "mixed" else "--no-denoise")
    if "studio.png" in names:
        cmd.extend(["--render", "studio.png", "--view", "camera"])
    if "trace.png" in names:
        cmd.extend(["--pathtrace", "trace.png"])
    for name in ("out.glb", "out.usda"):
        if name in names:
            cmd.extend(["--out", name])
    # Fresh output names for every run. Never hash a previous trial's file.
    for name in names:
        (root / name).unlink(missing_ok=True)
    with (root / "result.json").open("wb") as out:
        start = time.monotonic()
        with subprocess.Popen(cmd, cwd=root, env=env, stdout=out) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        wall = 1000 * (time.monotonic() - start)
    raw = (root / "result.json").read_bytes()
    if process.returncode:
        raise RuntimeError((case, process.returncode, raw[-1200:]))
    info = json.loads(raw)
    if not info["ok"] or len(info["artifacts"]) != len(names):
        raise RuntimeError((case, info))
    checks = []
    for item in info["artifacts"]:
        check = item.get("readback")
        if (item["kind"] == "glb" and not check) or (check and not check["clean"]):
            raise RuntimeError((case, item))
        if check:
            checks.append((item["kind"], check["file_tris"], check["file_objects"]))
    hashes = {}
    for name in names:
        path = root / name
        if path.stat().st_size == 0:
            raise RuntimeError("empty " + name)
        if name == "out.mp4":
            rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                                           "-hwaccel", "none", "-i", path, "-map", "0:v:0", "-pix_fmt",
                                           "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
            if len(rgb) != WIDTH * HEIGHT * 3 * 12:
                raise RuntimeError(f"unexpected video size in {case}")
            hashes["decoded_rgb24"] = hashlib.sha256(rgb).hexdigest()
        else:
            hashes[name] = sha(path)
    values = dict(wall_ms=wall, peak_mib=usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))
    return values, dict(sha256=hashes, summary=info["summary"], frame=info.get("frame"), readback=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=384)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    if not hasattr(os, "wait4") or min(args.pairs, args.threads, args.grid) < 1:
        parser.error("requires wait4 and positive pairs, threads and grid")
    if args.output.exists():
        parser.error("choose a new output path")
    binaries = {k: p.resolve(strict=True) for k, p in (("before", args.before), ("after", args.after))}
    report = dict(triangles=2 * args.grid**2, threads=args.threads, platform=sys.platform,
                  binaries={k: sha(v) for k, v in binaries.items()}, cases={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=args.output.parent) as tmp:
        root = Path(tmp).resolve()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_", "RAYON_"))}
        env.update(NEOBLENDER_DAEMON="0", NB_DEVICE="cpu", NB_DISABLE_METAL="1", NB_OIDN_DEVICE="cpu",
                   NB_CACHE_DIR=str(root / "cache"), NB_VIDEO_RGB="1", NB_ADAPTIVE="0",
                   RAYON_NUM_THREADS=str(args.threads), TMPDIR=str(root))
        fixtures(root, env, binaries["before"], args.grid, args.cases)
        for case in args.cases:
            src = root / ((case if case in ("sampled", "relight") else "rigid") + ".json")
            row = dict(pairs=[], input_sha256=sha(src))
            for i in range(-1, args.pairs):
                pair = {}
                for label in (list(binaries) if i % 2 == 0 else reversed(binaries)):
                    pair[label], result = trial(root, env, binaries[label], src, case)
                    if row.setdefault("reference", result) != result:
                        raise RuntimeError(f"output mismatch in {case} at pair {i}, {label}")
                if i >= 0:
                    row["pairs"].append(pair)
            row["medians"] = {
                label: {k: round(statistics.median(pair[label][k] for pair in row["pairs"]), 3)
                        for k in ("wall_ms", "peak_mib")}
                for label in binaries
            }
            report["cases"][case] = row
            print(case, row["medians"], "matched", flush=True)
    with args.output.open("x") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
