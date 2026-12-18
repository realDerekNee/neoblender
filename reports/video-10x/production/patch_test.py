"""Re-test every previously disclosed local regression on the original tracks."""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import BG, GOLD, GREY, TEAL, WHITE, label

from bench import NEW, ROOT, SCRATCH, H, N, W, clean, decode, luma, mp4, truth

out = Path(__file__).resolve().parent
tmp = SCRATCH / "r2"
# Choose once per shot. Each entry is a 48x48 core with a 32px context on
# all sides (clipped at the film edge). The region is traced for every frame.
cases = {
    "interior": ("k3-10-1.3", [("floor", 144, 384, 163, 0), ("table", 432, 336, 20, 1)]),
    "perfume": ("k1-12-1.0", [("base", 240, 288, 176, 0), ("highlight", 432, 144, 47, 1)]),
}
names = ["地板接缝", "茶几边缘", "瓶底折射", "玻璃高光"]


def execute(scene, samples):
    key, points = cases[scene]
    k, spp, scale = key[1:].split("-")
    path = tmp / f"{scene}-patch{samples}.mp4"
    regions = ";".join(f"{x - 32},{y - 32},112,{min(112, H - y + 32)},{samples}" for _, x, y, _, _ in points)
    env = clean()
    env.update(NB_ANIM_SHOT=k, NB_ANIM_SHOT_SCALE=scale, NB_ANIM_SHOT_PATCH=regions)
    start = time.perf_counter()
    proc = subprocess.run(
        [NEW, scene, str(W), str(H), str(N), spp, "video", path],
        env=env,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    wall = time.perf_counter() - start
    if proc.returncode:
        print(proc.stderr)
        proc.check_returncode()
    record = json.loads(proc.stdout)
    record.update(json.loads(next(line[5:] for line in proc.stderr.splitlines() if line.startswith("shot "))))
    record.update(process_s=wall, windows=regions, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(scene, samples, wall, flush=True)
    path.with_suffix(".json").write_text(json.dumps(record))


def cells(a):
    return np.abs(a).reshape(H // 48, 48, W // 48, 48).mean((1, 3), dtype=np.float64)


def evaluate(samples):
    panel = Image.new("RGB", (1488, 1216), BG)
    draw = ImageDraw.Draw(panel)
    label(draw, (32, 40), "定点补样    /    首轮最差的四个局部", 28, WHITE, bold=True)
    label(draw, (1456, 40), f"48 × 48 px    /    5×    /    +{samples} spp", 20, GREY, mono=True, right=True)
    for j, (key, color) in enumerate(
        zip(["原版 4 spp", "首轮缓存", "本轮补样", "独立参考 256 spp"], [GOLD, GREY, TEAL, WHITE])
    ):
        label(draw, (304 + 300 * j, 101), key, 22, color, bold=True)
    records, maxima = [], []
    for s, (scene, (old, points)) in enumerate(cases.items()):
        seq = [decode(mp4(scene, key)) for key in ["d4", old]] + [
            decode(tmp / f"{scene}-patch{samples}.mp4"),
            truth(scene),
        ]
        prev = None
        errors = np.full((N, 2, 3, H // 48, W // 48), np.nan)
        for i in range(N):
            a, b, c, ref = [luma(data[i].astype("f")) for data in seq]
            e = np.stack([a - ref, b - ref, c - ref])
            errors[i, 0] = np.stack([cells(arr) for arr in e])
            if i:
                errors[i, 1] = np.stack([cells(arr) for arr in e - prev])
            prev = e
        for t, m in enumerate(["spatial", "temporal"]):
            d = errors[:, t, 2] - errors[:, t, 0]
            i, y, x = np.unravel_index(np.nanargmax(d), d.shape)
            maxima.append(
                [scene, m, i, x * 48, y * 48, d[i, y, x], *errors[i, t, :, y, x], np.nanmean(d[t:] > 0)]
            )
        for n, (name, x, y, i, t) in enumerate(points):
            idx = s * 2 + n
            data = errors[:, t, :, y // 48, x // 48]
            score = data[i]
            means = data[t:].mean(axis=0)
            row = [
                scene,
                name,
                ("spatial", "temporal")[t],
                i,
                x,
                y,
                *score,
                *means,
                int((data[t:, 2] > data[t:, 0]).sum()),
            ]
            records.append(row)
            print(name, "frame", i, score.round(3), "track", means.round(3), "worse", row[-1], flush=True)
            y0 = 134 + 268 * idx
            label(draw, (32, y0 + 56), names[idx], 24, WHITE, bold=True)
            label(draw, (32, y0 + 101), ["亮度 MAE", "时间 MAE"][t], 20, GREY)
            label(draw, (32, y0 + 143), f"F{i:03}   ({x}, {y})", 18, GREY, mono=True)
            label(
                draw,
                (32, y0 + 191),
                f"{score[0]:.2f} → {score[2]:.2f}",
                22,
                TEAL if score[2] <= score[0] else GOLD,
            )
            for j, images in enumerate(seq):
                crop = Image.fromarray(images[i, y : y + 48, x : x + 48])
                panel.paste(crop.resize((240, 240), Image.Resampling.NEAREST), (304 + j * 300, y0))
    panel.save(out / "repairs.png")
    for name, header, rows in [
        (
            "repairs",
            "scene,area,metric,frame,x,y,d4,cache,patched,d4_track,cache_track,patched_track,frames_above_d4",
            records,
        ),
        ("remaining", "scene,metric,frame,x,y,max_delta,d4,cache,patched,share_above_d4", maxima),
    ]:
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(rows)


if __name__ == "__main__":
    samples = int(sys.argv[2])
    if sys.argv[1] == "run":
        for scene in cases:
            execute(scene, samples)
    else:
        evaluate(samples)
