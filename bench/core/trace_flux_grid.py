"""Reconstruct saved glass films under alternate grid phases without retracing or pricing."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_amber_reference import IDS
from trace_closeup import stat
from trace_flux import blocks, probe, refs, replay
from trace_refill import SC, SEEDS
from trace_sparse_cpu import WINDOW


def variants():
    # Names, coarse pitch, fine pitch, fine weight, phase.
    return [
        ("control", 16, 8, 0.5, 0),
        ("half", 16, 8, 0.5, 1),
        ("fine", 16, 8, 1.0, 0),
        ("tight", 12, 6, 1.0, 0),
        ("offset", 12, 6, 1.0, 1),
        ("local", 8, 4, 1.0, 0),
        ("double", 16, 8, 1.0, 1),
        ("coarse", 16, 12, 1.0, 0),
        ("coarse_shift", 16, 12, 1.0, 1),
        ("reversed", 8, 16, 0.5, 0),
        ("reversed_half", 8, 16, 0.5, 1),
        ("medium", 12, 8, 0.75, 0),
        ("medium_half", 12, 8, 0.75, 1),
        ("consistent", 12, 12, 1.0, 0),
        ("balanced", 12, 6, 0.75, 0),
        ("balanced_half", 12, 6, 0.75, 1),
    ]


def programs():
    orig = probe()
    folder = orig.parent / "grid114"
    folder.mkdir(exist_ok=True)
    path = Path("crates/neoblender-render/src/pathtracer/glass_flux.rs").resolve()
    src = path.read_text()
    template = orig.with_suffix(".rs").read_text()
    for key, coarse, fine, strength, phase in variants():
        if key == "control":
            yield key, orig
            continue
        code = (
            src.replace("COARSE: usize = 16;", f"COARSE: usize = {coarse};")
            .replace("FINE: usize = COARSE / 2;", f"FINE: usize = {fine};")
            .replace("0.5 * fine.interpolate", f"{strength} * fine.interpolate")
        )
        if phase:
            code = (
                code.replace("/ pitch + 2", "/ pitch + 3")
                .replace("% self.width;", "% self.width + self.pitch/2;")
                .replace("/ self.width;", "/ self.width + self.pitch/2;")
            )
        (folder / "grid.rs").write_text(code)
        p = folder / f"{key}.rs"
        p.write_text(template.replace(str(path), str(folder / "grid.rs")))
        exe = p.with_suffix("")
        subprocess.run(["rustc", "--edition=2021", "-O", p, "-o", exe], check=True)
        yield key, exe


def data(root):
    for n, label in [(109, "refMask"), (99, "ref48")]:
        for s in SEEDS:
            d = root / f"round{n}"
            job = d / SC / f"{label}_{s}"
            c, nrm, net, final = [
                np.fromfile(job / f"linear.{v}", "<f4").reshape(720, 1280, 3)
                for v in ("raw", "normal", "oidn", "f32")
            ]
            cy = np.fromfile(d / f"cycles/{SC}_{s}.f32", "<f4").reshape(720, 1280, 3)
            yield n, s, c, nrm, net, final, cy
    for path in sorted((root / "round98").glob("fixed_*_*.npz")):
        z = np.load(path)
        if not all(k in z for k in ("c", "n", "oidn")):
            continue
        yield 98, path.stem[6:], z["c"], z["n"], z["oidn"], None, None


def main(root):
    d = root / "round109" / "grid"
    d.mkdir(exist_ok=True)
    progs = list(programs())
    targets = refs(root)
    mean = targets.mean(0)
    rows = []
    trim = []
    for n, s, c, nrm, net, final, cy in data(root):
        r = c[WINDOW].astype(float)
        if n == 109:
            for w in [0, 2, 4, 8, 12, 16]:
                area = np.s_[w : 69 - w, w : 59 - w]
                t = r[area]
                out = final[WINDOW][area].astype(float)
                target = mean[area]
                trim.append(
                    {
                        "seed": s,
                        "inset": w,
                        "pixels": t.shape[0] * t.shape[1],
                        "raw": t.mean(),
                        "post": out.mean(),
                        "reference": target.mean(),
                        "post_raw": stat(out, t)[0],
                        "post_reference": stat(out, target)[0],
                        "raw_reference": stat(t, target)[0],
                    }
                )
        for mode, exe in progs:
            _, (_, _, out) = replay(exe, c, nrm, net)
            if mode == "control" and final is not None:
                assert np.array_equal(out, final)
            cut = out[WINDOW].astype(float)
            row = {
                "run": n,
                "seed": s,
                "mode": mode,
                "raw_ref": stat(r, mean)[0],
                "post_ref": stat(cut, mean)[0],
                "post_raw": stat(cut, r)[0],
                "blocks": stat(blocks(cut), blocks(mean))[1],
                "pixel": stat(cut, mean)[1],
                "frame": stat(out.astype(float), cy.astype(float))[1]
                if cy is not None
                else "",
                **{
                    f"ref_{j}": stat(cut, t)[0]
                    for j, t in zip(IDS, targets, strict=True)
                },
            }
            if n == 109:
                np.save(d / f"{mode}_{s}.npy", cut)
                print(
                    n,
                    s,
                    mode,
                    *[
                        round(row[k], 3)
                        for k in ("post_ref", "post_raw", "blocks", "pixel", "frame")
                    ],
                    flush=True,
                )
            rows.append(row)
        save(d / "grid.csv", rows)
        save(d / "insets.csv", trim)
    for key, _ in progs:
        group = [r for r in rows if r["mode"] == key]
        current = [r for r in group if r["run"] == 109]
        archived = [r for r in group if r["run"] != 109]
        print(
            key,
            len(archived),
            *[
                round(max(abs(r[k]) for r in current), 3)
                for k in ("post_ref", "post_raw", "blocks", "pixel", "frame")
            ],
            round(max(abs(r["post_raw"]) for r in archived), 3),
            sum(abs(r["post_raw"]) <= 2 for r in archived),
            flush=True,
        )


def compare(root):
    from physics_r2_report import FG, MINT, SOFT, canvas, read
    from product_linear import tile

    d = root / "round109" / "grid"
    chart, _, txt = canvas(1420, 1134)
    title = "能量与纹理    /    玻璃反射的网格校正"
    txt(26, 46, title, 32, FG, True)
    txt(1394, 46, "同一份 Metal 输入    ·    离线对照", 22, SOFT, anchor="rm")
    records = read(d / "grid.csv")
    for j, name in enumerate(
        ("已计时    16 / 8", "更局部    12 / 6", "12 / 6    半格平移", "8192 参考均值")
    ):
        txt(128 + 324 * j, 111, name, 23, MINT if j == 0 else FG, True)
    target = refs(root).mean(0)
    for i, s in enumerate(SEEDS):
        y = 143 + i * 299
        txt(24, y + 127, str(s), 23, SOFT)
        for j, mode in enumerate(("control", "tight", "offset", "reference")):
            left = 128 + j * 324
            if mode == "reference":
                v = target
                label = "原始参考"
            else:
                (r,) = [
                    v
                    for v in records
                    if v["run"] == "109" and v["seed"] == str(s) and v["mode"] == mode
                ]
                v = np.load(d / f"{mode}_{s}.npy")
                label = f"{float(r['post_raw']):+.2f}%   /   {float(r['pixel']):.2f}%"
            chart.paste(tile(v * 6, 212, 248), (left, y))
            txt(left, y + 270, label, 20, SOFT)
    txt(
        26,
        1064,
        "每格下方为相对未降噪图的均值偏差和对参考的像素线性误差。亮度统一放大 6 倍显示。",
        21,
        SOFT,
    )
    txt(
        26,
        1101,
        "更局部的校正改善了均值，反而增加色块和纹理误差。未替换已计时设置。",
        21,
        SOFT,
    )
    chart.save(d / "residual.png")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    main(dest)
    compare(dest)
