#!/usr/bin/env python3
"""Round protection line, two binaries on one machine (R15 protect.py protocol).

1. Turntable stills at 12 / 32 spp (default denoiser) and 2048 spp (--no-denoise), frame 0, 640x480, Metal,
   adaptive off: pixel deltas between the binaries; if they differ, PSNR of each against the Cycles 10 um
   microgap 2048-spp reference (full frame and the vessel-base contact ROI) plus a side-by-side PNG.
2. Warm in-process 12-spp turntable render (warm_render example), 3 interleaved rounds, median.
3. Flange / pavilion `eval --lint --json`: wall time (5 interleaved rounds) and watertight flags equality.

  python3 bench/protect_bench.py --base r15=BIN,WARM --new r16=BIN,WARM --ref TURNTABLE_10UM_PNG --out DIR
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
BASE_ROI = (221, 275, 412, 371)  # vessel base / contact ring at 640x480 (R13 REGIONS["turntable"]["base"])


def run(cmd, env=None, log=None):
    cp = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True,
                        env=dict(os.environ, **(env or {})))
    if log:
        Path(log).write_text(cp.stdout + cp.stderr)
    if cp.returncode != 0:
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}\n{cp.stderr[-800:]}")
    return cp.stdout + cp.stderr


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def psnr(a, b):
    m = float(np.mean((a - b) ** 2))
    return 99.0 if m == 0 else -10 * np.log10(m)


def crop(a, r):
    x0, y0, x1, y1 = r
    return a[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bins = {}
    for spec in (a.base, a.new):
        name, paths = spec.split("=", 1)
        b, w = paths.split(",")
        bins[name] = (b, w)
    names = list(bins)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = load(a.ref)
    res = {"static": {}, "warm": {k: [] for k in names}, "geometry": {}}
    for spp in (12, 32, 2048):
        arr, tiles = {}, []
        for k in names:
            p = out / f"tt-{spp}-{k}.png"
            cmd = [bins[k][0], "eval", "examples/02_studio_product_turntable.nb", "--pathtrace", p, "--samples", spp,
                   "--width", 640, "--height", 480, "--device", "gpu", "--frame", 0]
            if spp == 2048:
                cmd.append("--no-denoise")
            run(cmd, env={"NB_ADAPTIVE": "off"}, log=out / f"tt-{spp}-{k}.log")
            arr[k] = load(p)
        d = np.abs(arr[names[0]] - arr[names[1]])
        row = {"max_pixel_delta": float(d.max() * 255), "mean_pixel_delta": float(d.mean() * 255),
               "contact_max_delta": float(crop(d, BASE_ROI).max() * 255)}
        for k in names:
            row[f"{k}_full_db"] = round(psnr(arr[k], ref), 3)
            row[f"{k}_base_db"] = round(psnr(crop(arr[k], BASE_ROI), crop(ref, BASE_ROI)), 3)
            tiles.append((f"{k} {spp} spp: full {row[f'{k}_full_db']:.2f} dB, base {row[f'{k}_base_db']:.2f} dB",
                          Image.open(out / f"tt-{spp}-{k}.png").convert("RGB")))
        tiles.append(("Cycles 10 um microgap 2048 spp (reference)", Image.open(a.ref).convert("RGB")))
        sheet = Image.new("RGB", (640 * len(tiles), 480 + 24 + 192), (20, 22, 26))
        dr = ImageDraw.Draw(sheet)
        for i, (lab, im) in enumerate(tiles):
            sheet.paste(im, (i * 640, 24))
            dr.text((i * 640 + 6, 6), lab, fill=(235, 235, 235))
            x0, y0, x1, y1 = BASE_ROI
            sheet.paste(im.crop(BASE_ROI).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).crop((0, 0, 640, 192)),
                        (i * 640, 504))
        sheet.save(out / f"tt-{spp}-compare.png")
        res["static"][spp] = row
        print("still", spp, row, flush=True)
    for r in range(3):
        for k in (names if r % 2 == 0 else names[::-1]):
            txt = run([bins[k][1], "examples/02_studio_product_turntable.nb", 12, 12, "gpu", 640, 480],
                      log=out / f"warm-{k}-{r}.log")
            m = re.search(r"median warm total ([\d.]+) ms", txt)
            res["warm"][k].append(float(m[1]) if m else float("nan"))
    res["warm_median"] = {k: statistics.median(v) for k, v in res["warm"].items()}
    print("warm", res["warm_median"], flush=True)
    for sc in ("01_precision_flange", "04_architectural_pavilion"):
        vals, wt = {k: [] for k in names}, {}
        for r in range(5):
            for k in (names if r % 2 == 0 else names[::-1]):
                t = time.perf_counter()
                txt = run([bins[k][0], "eval", f"examples/{sc}.nb", "--lint", "--json"])
                vals[k].append((time.perf_counter() - t) * 1000)
                j = json.loads(txt.strip().splitlines()[-1]) if txt.strip().startswith("{") else json.loads(
                    txt[txt.index("{"):])
                wt[k] = {n: o.get("wt") for n, o in j["summary"]["objects"].items()}
        res["geometry"][sc] = {"median_ms": {k: statistics.median(v) for k, v in vals.items()},
                               "watertight_equal": wt[names[0]] == wt[names[1]]}
        print(sc, res["geometry"][sc], flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
