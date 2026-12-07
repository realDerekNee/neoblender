#!/usr/bin/env python3
"""Animation quality/time protection bench (R14/R15 protocol), several binaries interleaved on one machine.

Each binary renders the 61-frame CLI path-traced MP4 (640x480, 12 spp, Metal, shutter 0, default denoiser and
temporal settings) of three scenes; time = the renderer's own "61 frames ... in X ms" (HB_DEBUG=1) line, PSNR = 8-bit
display PSNR of decoded frames 0/30/60 against independent Cycles 2048-spp references, reported as the mean of the
three. Rounds alternate binary order (A B / B A / A B) so drift on a shared machine hits both alike.

  python3 bench/anim_glass_bench.py --bin r15=/path/neoblender-r15 --bin r16=target/release/neoblender \
      --refs DIR --out DIR [--rounds 3] [--scenes turntable,robot,q02]

--refs DIR must hold turntable-10um-metal.png, turntable-10um-metal-frame{30,60}-2048spp.png (Cycles 10 um microgap,
R13 contact rule), robot-cycles-frame{0,30,60}-2048.png, q02-moving-cycles-frame{0,30,60}-2048.png and q02-moving.nb.
Writes metrics.json, per-scene comparison grids and a contact-ring crop sheet for the turntable.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
FRAMES = (0, 30, 60)
# Vessel base / contact ring of the turntable at 640x480 (frames 0/30/60 all keep it inside this box).
TT_BASE = (200, 270, 460, 400)


def refs_for(d):
    d = Path(d)
    return {
        "turntable": ("examples/02_studio_product_turntable.nb",
                      [d / "turntable-10um-metal.png", d / "turntable-10um-metal-frame30-2048spp.png",
                       d / "turntable-10um-metal-frame60-2048spp.png"]),
        "robot": ("examples/03_robot_arm_ik.nb", [d / f"robot-cycles-frame{f}-2048.png" for f in FRAMES]),
        "q02": (str(d / "q02-moving.nb"), [d / f"q02-moving-cycles-frame{f}-2048.png" for f in FRAMES]),
    }


def decode(mp4):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "pipe:1"])
    arr = np.frombuffer(raw, np.uint8).reshape(-1, 480, 640, 3)
    assert len(arr) == 61, (mp4, len(arr))
    return arr


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b):
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 99.0 if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def grid(rows, path, label_h=22):
    cw = max(im.width for r in rows for _, im in r)
    ch = max(im.height for r in rows for _, im in r)
    nc = max(len(r) for r in rows)
    canvas = Image.new("RGB", (nc * cw, len(rows) * (ch + label_h)), (20, 22, 26))
    dr = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        for j, (label, im) in enumerate(row):
            x, y = j * cw, i * (ch + label_h)
            canvas.paste(im, (x, y + label_h))
            dr.text((x + 6, y + 4), label, fill=(235, 235, 235))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="name=path (first one is the baseline)")
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--scenes", default="turntable,robot,q02")
    ap.add_argument("--extra", default="", help="extra CLI args for every run (space separated)")
    ap.add_argument("--binenv", action="append", default=[], help="name=KEY=VALUE: env var for one binary only")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin)
    binenv = {}
    for e in a.binenv:
        name, kv = e.split("=", 1)
        k, v = kv.split("=", 1)
        binenv.setdefault(name, {})[k] = v
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = refs_for(a.refs)
    metrics = {}
    for scene in a.scenes.split(","):
        src, paths = refs[scene]
        ref_imgs = [load(p) for p in paths]
        times = {k: [] for k in bins}
        scores, frames = {}, {}
        for r in range(a.rounds):
            order = list(bins) if r % 2 == 0 else list(bins)[::-1]
            for k in order:
                stem = out / f"{scene}-{k}-{r}"
                cmd = [bins[k], "eval", src, "--mp4", f"{stem}.mp4", "--mp4-pathtrace", "--samples", "12", "--width",
                       "640", "--height", "480", "--device", "gpu", "--shutter", "0"] + a.extra.split()
                env = dict(os.environ, HB_DEBUG="1", **binenv.get(k, {}))
                cp = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
                log = cp.stdout + cp.stderr
                Path(f"{stem}.log").write_text(log)
                if cp.returncode != 0:
                    sys.exit(f"{k} {scene} failed, see {stem}.log")
                m = re.search(r"61 frames .*? in ([\d.]+)ms", log)
                times[k].append(float(m[1]) if m else float("nan"))
                if r == 0:
                    arr = decode(f"{stem}.mp4")
                    scores[k] = [psnr(arr[f] / 255.0, ref) for f, ref in zip(FRAMES, ref_imgs)]
                    frames[k] = [Image.fromarray(arr[f]) for f in FRAMES]
                else:
                    Path(f"{stem}.mp4").unlink(missing_ok=True)
        metrics[scene] = {k: {"times_ms": times[k], "median_ms": statistics.median(times[k]),
                              "db": [round(x, 4) for x in scores[k]],
                              "mean_db": round(float(np.mean(scores[k])), 4)} for k in bins}
        for k, m in metrics[scene].items():
            print(f"{scene:9s} {k:10s} {m['median_ms']:8.1f} ms  {m['mean_db']:.3f} dB  {m['db']}", flush=True)
        rows = [[(f"{k} f{f} {scores[k][i]:.2f} dB", frames[k][i]) for k in bins] +
                [(f"Cycles f{f}", Image.open(paths[i]).convert("RGB"))] for i, f in enumerate(FRAMES)]
        grid(rows, out / f"{scene}.png")
        if scene == "turntable":
            x0, y0, x1, y1 = TT_BASE
            zoom = [[(lab, im.crop(TT_BASE).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST)) for lab, im in row]
                    for row in rows]
            grid(zoom, out / "turntable-contact.png")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
