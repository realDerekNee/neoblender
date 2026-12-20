"""Attribute residuals to the center-ray material without claiming causality."""

import csv
import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image
from product_linear import image, load, tile
from product_metal import seeds

# Material names on the exported phone_dark.blend.
NAMES = {
    "black_glass": ("镜头黑玻璃", "#e98484"),
    "matte_glass_1": ("手机背板", "#6997d4"),
    "matte_glass_2": ("摄像头凸台", "#71c1ad"),
    "satin_titanium": ("钛金属", "#dbb878"),
    "stainless_steel": ("镜头钢圈", "#c594df"),
    "gloss_plastic_3": ("闪光灯", "#eeeeee"),
    "shot_backdrop": ("背景板", "#334760"),
    "miss": ("环境", "#202c3c"),
}


def compare(stage, src, variant):
    info = load(src / "phone-materials.json")
    labels = np.load(src / "phone-mask.npz", allow_pickle=False)["index"]
    h, w = labels.shape
    plan = load(stage / "cycles/plan.json")["cases"]
    if stage.name == "round54":
        assert load(stage / "discarded/completed.json") == ["product_candidate"]
        assert variant == "queued"
    elif stage.name == "round57":
        assert 0 < load(stage / "lease.json")["seconds"] < 600
    else:
        group = "candidate" if variant == "queued" else variant
        assert 0 < load(stage / group / "lease.json")["seconds"] < 600
    assert set(info["names"]) == NAMES.keys()
    assert np.array_equal(np.bincount(labels.ravel()), info["pixels"])
    cy, nb = [], []
    for seed in seeds[:2]:
        key = f"phone_dark_{seed}"
        assert info["blend_sha256"] == plan[key]["blend_sha256"]
        assert (h, w) == (plan[key]["h"], plan[key]["w"])
        cy.append(image(stage / "cycles" / f"{key}.f32", w, h))
        nb.append(image(stage / variant / key / "linear.f32", w, h))
    right, left = [np.mean(v, axis=0, dtype=np.float64) for v in (cy, nb)]
    diff = left - right
    sse = np.sum(diff * diff, axis=2)
    total = right.sum()
    rows = []
    rgb = np.zeros_like(left, dtype=np.uint8)
    for name, (title, color) in NAMES.items():
        mask = labels == info["names"].index(name)
        rgb[mask] = list(bytes.fromhex(color[1:]))
        # Remove the 2-pixel border in every direction. Do not wrap the film.
        pad = np.pad(mask, 2)
        inner = np.logical_and.reduce(
            [pad[dy : dy + h, dx : dx + w] for dx in range(5) for dy in range(5)]
        )

        def bias(area):
            value = right[area].sum()
            return (
                100 * diff[area].sum() / value
                if value > area.sum() * (total / labels.size) * 0.001
                else None
            )

        rows.append(
            {
                "stage": stage.name,
                "variant": variant,
                "material": name,
                "pixels": int(mask.sum()),
                "pixel_pct": 100 * mask.mean(),
                "energy_error_pct": bias(mask),
                "interior_pixels": int(inner.sum()),
                "interior_error_pct": bias(inner),
                "frame_delta_pp": 100 * diff[mask].sum() / total,
                "sse_share_pct": 100 * sse[mask].sum() / sse.sum(),
            }
        )
    assert np.isclose(sum(x["sse_share_pct"] for x in rows), 100)
    assert np.isclose(sum(x["frame_delta_pp"] for x in rows), 100 * diff.sum() / total)
    if variant == "queued":
        result, draw, text = canvas(1920, 1032)
        text(44, 60, "手机   /   按首个可见材质统计误差", 40, FG, True)
        text(
            1878, 60, f"{w} × {h}   ·   两种子均值   /   只看画质", 24, MINT, True, "rm"
        )
        text(
            45,
            119,
            "按 Blender 相机的像素中心射线分组，含抗锯齿和降噪跨边界的影响。画面经 x/(1+x) 转 sRGB，数值直接来自线性 RGB。",
            23,
            SOFT,
        )
        for i, (name, img) in enumerate(
            [
                ("Cycles", tile(right, 598, 336)),
                ("NeoBlender", tile(left, 598, 336)),
                (
                    "首个可见材质",
                    Image.fromarray(rgb).resize((598, 336), Image.Resampling.NEAREST),
                ),
            ]
        ):
            text(44 + i * 616, 176, name, 24, FG, True)
            result.paste(img, (44 + i * 616, 210))
        for i, name in enumerate(
            [
                "材质",
                "画面占比",
                "区域均值偏差",
                "去除 2 px 边界后",
                "对全图偏差的贡献",
                "平方误差占比",
            ]
        ):
            text(
                [46, 540, 848, 1186, 1546, 1876][i],
                590,
                name,
                23,
                SOFT,
                True,
                "rm" if i else "lm",
            )
        for i, row in enumerate(rows):
            title, col = NAMES[row["material"]]
            y = 641 + i * 43
            draw.rounded_rectangle((48, y - 12, 74, y + 12), 5, col)
            text(92, y, title, 22, FG, True)
            for pos, field, unit, fmt in [
                (540, "pixel_pct", "%", ".2f"),
                (848, "energy_error_pct", "%", "+.2f"),
                (1186, "interior_error_pct", "%", "+.2f"),
                (1546, "frame_delta_pp", " 个百分点", "+.3f"),
                (1876, "sse_share_pct", "%", ".2f"),
            ]:
                v = row[field]
                text(
                    pos,
                    y,
                    "—" if v is None else format(v, fmt) + unit,
                    22,
                    FG,
                    False,
                    "rm",
                )
        text(
            44,
            1000,
            "均值偏差以 Cycles 为分母。低于全图均值 0.1% 的暗区省略相对值。按可见表面归类只能定位残差，无法单独证明成因。",
            21,
            SOFT,
        )
        result.save(src / "phone.png")
    return rows


def run(stage, dest, options):
    records = []
    for mode in options:
        records.extend(compare(stage, dest, mode))
    with (dest / "phone.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    if d.name == "round54":
        run(d, d.parent / "round56/phone720", ["queued"])
    elif d.name == "round56":
        run(d, d, ["queued", "core", "reference"])
    else:
        raise ValueError(d)
