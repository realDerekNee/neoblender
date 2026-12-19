"""Re-test every previously disclosed local regression on the original tracks."""

import csv
import hashlib
import json
import shutil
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


# Common random numbers are an independent ablation for each shot.
def locked(scene):
    return ("--lock" if scene == "interior" else "--lock-glass") in sys.argv


def level(area, samples, table):
    if area == "table":
        return table
    if area in ("base", "highlight"):
        return next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--glass-spp=")), samples)
    return samples


def suffix(scene, samples, table):
    if scene == "perfume":
        samples = level("base", samples, table)
    if locked(scene):
        return f"{samples}-table{table}-lock" if scene == "interior" else f"{samples}-lock"
    return f"{samples}-table{table}" if scene == "interior" and table != samples else str(samples)


def execute(scene, samples, table):
    key, points = cases[scene]
    k, spp, scale = key[1:].split("-")
    path = tmp / f"{scene}-patch{suffix(scene, samples, table)}.mp4"
    regions = ";".join(
        f"{x - 32},{y - 32},112,{min(112, H - y + 32)},{level(area, samples, table)}"
        for area, x, y, _, _ in points
    )
    env = clean()
    env.update(NB_ANIM_SHOT=k, NB_ANIM_SHOT_SCALE=scale, NB_ANIM_SHOT_PATCH=regions)
    if locked(scene):
        env.update(NB_ANIM_SHOT_LOCK="1")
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
    record.update(
        locked=locked(scene),
        process_s=wall,
        windows=regions,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    print(scene, regions, wall, flush=True)
    path.with_suffix(".json").write_text(json.dumps(record))


def cells(a):
    return np.abs(a).reshape(H // 48, 48, W // 48, 48).mean((1, 3), dtype=np.float64)


def evaluate(samples, table):
    panel = Image.new("RGB", (1488, 1216), BG)
    draw = ImageDraw.Draw(panel)
    label(draw, (32, 40), "定点补样    /    首轮最差的四个局部", 28, WHITE, bold=True)
    label(draw, (1456, 40), "48 × 48 px    /    5×", 20, GREY, mono=True, right=True)
    for j, (key, color) in enumerate(
        zip(["原版 4 spp", "首轮缓存", "本轮补样", "独立参考 256 spp"], [GOLD, GREY, TEAL, WHITE])
    ):
        label(draw, (304 + 300 * j, 101), key, 22, color, bold=True)
    records, maxima, timeline, budgets = [], [], [], []
    for s, (scene, (old, points)) in enumerate(cases.items()):
        path = tmp / f"{scene}-patch{suffix(scene, samples, table)}.mp4"
        row = json.loads(path.with_suffix(".json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        budgets.append(
            [scene, row["windows"], row["locked"], row["process_s"], row["patch_pixels"], row["sha256"]]
        )
        seq = [decode(mp4(scene, key)) for key in ["d4", old]] + [
            decode(path),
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
            for j in range(t, N):
                y_ref = luma(seq[-1][j, y : y + 48, x : x + 48].astype("f"))
                timeline.append([scene, name, j, *data[j], data[j, 2] - data[j, 0], y_ref.std()])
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
            label(
                draw,
                (32, y0 + 56),
                names[idx] + f"   {level(name, samples, table)} spp",
                20,
                WHITE,
                bold=True,
            )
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
        ("repairs-sequence", "scene,area,frame,d4,cache,patched,increase,reference_std", timeline),
        ("repairs-cost", "scene,windows,locked,seconds,patch_pixels,sha256", budgets),
    ]:
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(rows)


def movie(samples, table):
    # Display all 240 frames of each 48px window at a fixed 4x magnification.
    # Never use frame interpolation or the reference to change either image.
    clips = []
    for scene, (key, points) in cases.items():
        native = out / "sources"
        native.mkdir(exist_ok=True)
        path = tmp / f"{scene}-patch{suffix(scene, samples, table)}.mp4"
        shutil.copyfile(path, native / f"{scene}-patch.mp4")
        frame_sets = [decode(mp4(scene, k)) for k in ("d4", key)] + [
            decode(path),
            truth(scene),
        ]
        for area, x, y, i, t in points:
            clips.append(
                (
                    [f[:, y : y + 48, x : x + 48].copy() for f in frame_sets],
                    i,
                    t,
                    level(area, samples, table),
                )
            )
    template = Image.new("RGB", (1280, 1024), BG)
    draw = ImageDraw.Draw(template)
    label(draw, (32, 42), "NEOBLENDER    /    四处局部回放", 26, bold=True)
    xs = (281, 531, 781, 1031)
    for x, text, color in zip(
        xs, ["原版 4 spp", "首轮缓存", "本轮补样", "参考 256 spp"], [GOLD, GREY, TEAL, WHITE]
    ):
        label(draw, (x, 104), text, 21, color, bold=True)
    for n, (_, i, t, spp) in enumerate(clips):
        y = 144 + 216 * n
        label(draw, (32, y + 41), names[n], 24, WHITE, bold=True)
        label(draw, (32, y + 90), f"补样   {spp} spp", 18, TEAL)
        label(draw, (32, y + 137), f"首轮最大偏差  F{i:03}", 17, GREY)
        draw.line((32, y - 11, 1247, y - 11), "#34414a")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1280x1024",
            "-pixel_format",
            "rgb24",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "13",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            out / "repairs.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    for j in range(N):
        p = template.copy()
        draw = ImageDraw.Draw(p)
        label(
            draw,
            (1248, 42),
            f"48 × 48 px    /    4×       FRAME  {j:03} / 239",
            20,
            GREY,
            right=True,
            mono=True,
        )
        for n, (sets, i, t, _) in enumerate(clips):
            y = 144 + 216 * n
            if i - t <= j <= i:
                draw.rectangle((18, y, 23, y + 191), fill=GOLD)
            for x, seq in zip(xs, sets):
                p.paste(Image.fromarray(seq[j]).resize((192, 192), Image.Resampling.NEAREST), (x, y))
        proc.stdin.write(p.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    samples = int(sys.argv[2])
    table = int(sys.argv[3]) if len(sys.argv) > 3 else samples
    if sys.argv[1] == "run":
        for scene in cases:
            if (tmp / f"{scene}-patch{suffix(scene, samples, table)}.json").exists():
                continue
            execute(scene, samples, table)
    elif sys.argv[1] == "movie":
        movie(samples, table)
    else:
        evaluate(samples, table)
