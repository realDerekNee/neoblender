"""Show transport changes on development frames without using the old image as a truth target."""

from pathlib import Path
import sys, json
from PIL import Image
from evidence import load, plate, table
from inspect_stages import patch, glass, W
from slot import base
from scipy.ndimage import gaussian_filter
import numpy as np


def show(out):
    tiles = base / "supported" / "crops"
    tiles.mkdir(exist_ok=True)
    cols = ["NeoBlender   /   物理 R5", "NeoBlender   /   物理 R6"]
    old = base / "tiers" / "take"
    new = base / "supported" / "take"
    dst = out / "proof/r6-product"
    accepted = set()
    for c in new.glob("*/cost.jsonl"):
        for r in load(c):
            accepted.add((c.parent.name, int(r["name"]) + 1))
    shots = [
        ("perfume", 31, 878, 486, "竖边"),
        ("perfume", 6, 880, 415, "入光角"),
        ("perfume", 36, 585, 318, "左肩"),
        ("perfume", 36, 1130, 345, "右壁"),
        ("phone", 31, 848, 200, "镜头上缘"),
        ("stage", 31, 460, 820, "低位烟雾"),
    ]
    w, h = 260, 122
    rows = []
    comparison = []
    details = []
    for n, i, x, y, part in shots:
        if (n, i) not in accepted:
            continue
        paths = [folder / n / f"{i-1:03d}.png" for folder in [old, new]]
        assert paths[0].with_suffix(".nb").read_bytes() == paths[1].with_suffix(".nb").read_bytes()
        if n == "perfume" and part != "右壁":
            for label, path in zip(("before", "after"), paths):
                lum = patch(path, *glass[n, i]) @ W
                hf = lum - gaussian_filter(lum, 1.1)
                details.append(
                    dict(
                        scene=n,
                        frame=i,
                        transport=label,
                        high_pass_45=int((hf >= 45).sum()),
                        above_200=int((lum >= 200).sum()),
                        std=hf.std(),
                        p98=np.percentile(lum, 98),
                    )
                )
        real = base / "port6/ladder/raw.jsonl"
        cyc = (
            next((a for a in load(real) if a["scene"] == n and a["frame"] == i), None)
            if real.exists()
            else None
        )
        if cyc:
            assert (cyc["indirect"], cyc["blur"], cyc["glossy"]) == (0, 0, 8)
            paths.append(Path(cyc["path"]))
        row = []
        for j, path in enumerate(paths):
            with Image.open(path) as f:
                assert f.size == (1920, 1080)
                zoom = (
                    f.convert("RGB")
                    .crop((x, y, x + w, y + h))
                    .resize((w * 2, h * 2), Image.Resampling.NEAREST)
                )
            t = tiles / f"{n}-{i}-{x}-{y}-{j}.png"
            zoom.save(t)
            caption = (
                f"F{i:02d}    /    " + part
                if j == 0
                else (
                    f"x {x}    y {y}    /    1080p"
                    if j == 1
                    else f"上限 {cyc['max_spp']}   /   阈值 {cyc['threshold']:.4f}"
                )
            )
            row.append((t, caption, None))
        rows.append(row[:2])
        if len(row) == 3:
            comparison.append(row)
    if details:
        table(dst / "glints.csv", details)
    for name, panels, title, note, lab in [
        (
            "transport-200",
            rows,
            "体积光    /    物理参数移植前后",
            "开发帧    ·    同一采样预算    ·    原图裁切    ·    200% 最近邻",
            cols,
        ),
        (
            "practical-200",
            comparison,
            "产品档    /    实用参数对照",
            "开发帧    ·    200% 最近邻    ·    中、右列采用新光路参数    ·    右列开自适应和降噪，非高采样参考",
            cols + ["Cycles   /   OIDN"],
        ),
    ]:
        if not panels:
            continue
        target = out / (name + ".png")
        plate(target, title, note, lab, panels, (2 * w, 2 * h))
        with Image.open(target) as f:
            for a, row in enumerate(panels):
                for b, (tile, _, _) in enumerate(row):
                    left = 40 + b * (2 * w + 16)
                    top = 170 + a * (2 * h + 74)
                    assert (
                        f.crop((left, top, left + 2 * w, top + 2 * h)).tobytes()
                        == Image.open(tile).tobytes()
                    )
        print(name, len(panels))


if __name__ == "__main__":
    show(Path(sys.argv[1]))
