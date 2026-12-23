"""Untimed diagnostic for a discarded Metal trial. CPU-only prefixes, never requeue the batch."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image
from product_linear import image
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_allocate import pilot
from trace_halo import LENS
from trace_plate import diagnostic, plate
from trace_prefix import FOLDER, H, W, film, filter_frame, pm, read
from trace_tangent_cpu import get, sample

IDS = (37447, 18427, 3041, 44119)


def field(s):
    dest = FOLDER / f"s{s}/full32.npy"
    if not dest.exists():
        with TemporaryDirectory(dir=FOLDER) as td:
            p = Path(td)
            rec = subprocess.run(
                [
                    FOLDER / "tape",
                    "still",
                    pm.work / "scenes/phone_dark.nb",
                    str(W),
                    str(H),
                    "48",
                    "1",
                    p,
                ],
                env={
                    **film.ENV,
                    "NB_RENDER_CORE": "1",
                    "NB_ADAPTIVE": "0.03",
                    "NB_ADAPTIVE_MIN": "32",
                    "SEED": str(s),
                    "TAPE": str(p),
                },
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(rec.stdout.splitlines()[-1])
            assert result["device"] == "cpu" and result["denoiser"] == "none"
            data = np.fromfile(p / "prefix32", dtype="<f4").reshape(-1, 13)
            assert np.array_equal(data[:, 0].view("<u4"), np.arange(W * H))
            indices, values = read(s)[32]
            all_values = data[:, 1:].reshape(-1, 4, 3)
            assert np.allclose(all_values[indices], values, rtol=1.0e-6, atol=1.0e-6)
            np.save(dest, all_values[:, [0, 2, 3]].transpose(1, 0, 2) / 32)
    return np.load(dest, mmap_mode="r")


def changes(z, r):
    _, _, a, n = z.transpose(1, 0, 2)
    y, x = np.indices((H, W))
    ref = np.arange(W * H).reshape(H, W) - 1
    changes = []
    for dx, dy in (
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1),
        (0, -1),
        (-1, 0),
        (-1, -1),
        (-1, 1),
    ):
        j = np.clip(y + dy * r, 0, H - 1) * W + np.clip(x + dx * r, 0, W - 1)
        jumps = (abs(n[j] - n[ref]) > 0.045).any(-1)
        jumps |= (
            abs(a[j] - a[ref]) > 0.02 + 0.03 * np.maximum(abs(a[j]), abs(a[ref]))
        ).any(-1)
        changes.append(jumps)
    bits = np.stack(changes)
    return bits.any(0), (bits[:4] & bits[4:]).any(0)


def diagnostic_cpu(root):
    out = root / "round119"
    rows = []
    exe = build(True)
    canvas_img, _, txt = canvas(1536, 1410)
    txt(31, 50, "两侧遮挡的窄平面   /   CPU 光路回放", 36, FG, True)
    txt(1500, 50, "局部放大 6 倍    ·    不计时", 24, SOFT, anchor="rm")
    for j, name in enumerate(
        ("Cycles 128 成片", "原预算    CPU", "局部至少 32 样本    CPU")
    ):
        txt(141 + 455 * j, 118, name, 25, MINT if j == 2 else FG, True)
    for line, s in enumerate(IDS):
        sample(root, s, [(80, 0.085)])
        z = get(s, 80, 0.085)
        tape = read(s)
        pilots = tape[1][1]
        _, _, mx, avg = pilot(pilots)
        adjacent = changes(pilots, 1)[0]
        opposed = changes(pilots, 8)[1]
        hold = (
            ~adjacent & opposed & ((mx < 4) & (avg > 0.0045) & (avg < 1)).reshape(H, W)
        )
        hold[:3] = hold[-3:] = False
        hold[:, :3] = hold[:, -3:] = False
        swap = hold & (z["counts"] < 32)
        before = z["guide"]
        after = before.copy()
        after[:, swap] = field(s).reshape(before.shape)[:, swap]
        assert np.array_equal(after[:, ~swap], before[:, ~swap])
        d = root / f"round{116 if s == 37447 else 115}/cycles"
        ref = image(d / f"phone_dark_{s}.f32", W, H)
        mask = plate(
            np.mean(
                [image(p, W, H)[LENS] for p in sorted(d.glob("phone_dark_*.f32"))], 0
            )
        )
        films = [ref]
        for tag, source in (("before", before), ("opposed", after)):
            with TemporaryDirectory(dir=FOLDER) as td:
                den, width = filter_frame(Path(td), source)
            assert den is not None
            if tag == "before":
                assert np.allclose(den, z["den"], rtol=1e-5, atol=1e-6)
            r = diagnostic(den[LENS], ref[LENS], mask, s, tag)
            r.update(
                width=width,
                extra_paths=0
                if tag == "before"
                else int((32 - z["counts"][swap]).sum()),
                changed_pixels=0 if tag == "before" else int(swap.sum()),
            )
            rows.append(r)
            print(
                s,
                tag,
                r["extra_paths"],
                r["dip_count"],
                r["patch_pct"],
                r["plate_pct"],
                flush=True,
            )
            films.append(den)
        y = 151 + 295 * line
        txt(22, y + 120, str(s), 25, SOFT)
        with TemporaryDirectory(dir=FOLDER) as td:
            frame = Path(td) / "image.f32"
            for col, pic in enumerate(films):
                pic.astype("<f4").tofile(frame)
                png, _ = convert(exe, frame, Path(td) / "rgb", str(s))
                patch = png.crop((516, 144, 588, 185)).resize(
                    (432, 246), Image.Resampling.NEAREST
                )
                x = 141 + 455 * col
                canvas_img.paste(patch, (x, y))
                metric = rows[-2 + col - 1] if col else None
                label = (
                    "同颗参考"
                    if not col
                    else f"区域偏差 {metric['patch_pct']:+.2f}%    暗点 {metric['dip_count']}"
                )
                txt(x, y + 266, label, 20, SOFT)
    txt(
        31,
        1361,
        "区域为原黑点附近 5×6 像素。暗点为台面 3×3 均值偏暗超过 0.025 的位置数。统一 AgX。",
        22,
        SOFT,
    )
    canvas_img.save(out / "cpu.png")
    save(out / "cpu.csv", rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for seed in IDS:
        field(seed)
        print("verified", seed, flush=True)
    diagnostic_cpu(root)
