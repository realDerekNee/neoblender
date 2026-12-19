"""Full-frame linear scores. Contact sheets are previews only."""

import csv
import json
import sys
from pathlib import Path

from gates import assess
from PIL import Image, ImageDraw, ImageFont
from render import ROOT, np, score

GROUPS = [
    (
        "Principled BSDF",
        "Simple Subsurface Sheen Coat CoatTint ThinFilm Anisotropic SpecularTint EmissionP Alpha",
    ),
    ("Shaders", "Diffuse Glossy Glass Refraction Translucent Transparent Emission MixShader AddShader"),
    (
        "Textures",
        "Noise Voronoi Wave Magic Gradient Brick Checker WhiteNoise ImageUV ImageBox ImageNonColor ImageAlpha",
    ),
    (
        "Coordinates and color",
        "Mapping TextureCoordinate ColorRamp Math VectorMath MixColor SeparateXYZ CombineXYZ SeparateColor CombineColor",
    ),
    ("Surface inputs", "Bump NormalMap Fresnel LayerWeight Geometry Attribute ObjectInfo"),
    ("Extended modes", "DiffuseRoughness RoughDiffuse RandomWalk Skin ThinWall TransmissionP ThinGlass"),
    ("Blender demo", "Monster"),
]


def preview(a):
    x = np.maximum(a, 0)
    return Image.fromarray(np.uint8(255 * np.power(x / (1 + x), 1 / 2.2) + 0.5))


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    linear = {}
    runs = {}
    font = lambda size: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    for gi, (group, names) in enumerate(GROUPS):
        names = names.split()
        size = 240 if group == "Blender demo" else 128
        margin = 18
        width = 240 + 4 * (size + 5)
        height = 96 + len(names) * (size + 6)
        sheet = Image.new("RGB", (width, height), "#111820")
        draw = ImageDraw.Draw(sheet)
        draw.text((margin, 14), group, font=font(25), fill="#ecf2fa")
        draw.text(
            (width - 16, 20), "64 spp    /    linear RGB RMSE", anchor="ra", font=font(15), fill="#afbccc"
        )
        for k, title in enumerate(["Cycles 42", "Neo 117", "Cycles 83", "|Neo – 42| × 5"]):
            draw.text((224 + k * (size + 5), 58), title, font=font(15), fill="#bec9d5")
        for i, name in enumerate(names):
            d = ROOT / name
            spec = json.loads((d / "scene.json").read_text())
            audit = json.loads((d / "audit.json").read_text())
            info = json.loads((d / "run.json").read_text())
            ref = json.loads((d / "reference.json").read_text())
            assert ref["spp"] == info["job"]["spp"] == 64 and info["result"]["seeds"] == [117]
            assert ref["seeds"] == [42, 83]
            (a, b, x), (err, noise, other, bias) = score(d)
            assert a.shape == (spec["height"], spec["width"], 3)
            runs[name] = info
            for key, rgb in [("cycles42", a), ("cycles83", b), ("neo117", x)]:
                linear[f"{name}__{key}"] = rgb.astype("<f4")
            assert noise > 0
            judgement = assess(a, b, x)
            passed = judgement["passed"]
            path = (
                next(iter(audit.values())).get("path", "legacy")
                if name != "Monster"
                else f"{sum(v.get('path') == 'nodes' for v in audit.values())}/{len(audit)} nodes"
            )
            notes = " | ".join(sorted({s for v in audit.values() for s in v["approximations"]}))
            records.append(
                dict(
                    case=name,
                    path=path,
                    neo_A=err,
                    A_B=noise,
                    **judgement,
                    neo_B=other,
                    mean_rgb_error=bias,
                    notes=notes,
                )
            )
            y = 84 + i * (size + 6)
            color = "#76d5af" if passed else "#ffaf7d"
            draw.text((margin, y + 15), name, font=font(20), fill="white")
            draw.text(
                (margin, y + 48),
                f"{judgement['ratio']:.3f} ×   {'PASS' if passed else 'FAIL'}",
                font=font(16),
                fill=color,
            )
            draw.text((margin, y + 79), f"{err:.6f}  /  {noise:.6f}", font=font(14), fill="#a7b5c2")
            for k, im in enumerate([a, x, b, 5 * abs(a - x)]):
                sheet.paste(preview(im).resize((size, size)), (224 + k * (size + 5), y))
            if name == "Monster":
                (out / "monster-audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
        sheet.save(out / f"sheet-{gi + 1}.png")
    with (out / "coverage.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    assert len({v["sha256"]["production"] for v in runs.values()}) == 1
    (out / "runs.json").write_text(json.dumps(runs, indent=2))
    np.savez_compressed(out / "raw-linear.npz", **linear)
    count = sum(row["passed"] for row in records[:-1])
    nodes = sum(row["passed"] for row in records[1:-1] if row["path"] == "nodes")
    print(count, len(records) - 1, records[-1])
    lines = [
        f"# 材质节点 · {out.name.upper()}",
        "",
        f"**原生图用例 {nodes}/{len(records) - 2} 通过**。计入 Simple 固定材质对照共 {count}/{len(records) - 1}。Monster 单独计分，见表末。",
        "",
        "本机 Blender "
        + ref["version"]
        + "，Cycles CPU 两种子 42 / 83，NeoBlender Metal 种子 117。全部 64 spp，关闭降噪和自适应。小场景 128 × 128，Monster 沿用原相机并缩到 180 × 180。用未曝光的线性浮点 RGB 全帧 RMSE，比值为 Neo 对两个 Cycles 种子中较大的误差除以两种子之间的误差。两侧比值都要 ≤ 1，全图均值偏差 ≤ 2%，最大通道均值偏差 ≤ 3%。局部诊断和均值偏差见 [完整数据](coverage.csv)。单次通过只代表当前场景和种子。",
        "",
        "拼图按 Cycles 42、Neo 117、Cycles 83、绝对差 × 5 排列。预览统一用 Reinhard 和 2.2 伽马，分数来自变换前数据。",
        "",
    ]
    for gi, (group, _) in enumerate(GROUPS):
        lines.append(f"[{group}](sheet-{gi + 1}.png)  ")
    lines += ["", "| 测试 | 路径 | Neo − 42 | 42 − 83 | 比值 | 判定 |", "|---|---|---:|---:|---:|---|"]
    for row in records:
        lines.append(
            "| {case} | {path} | {neo_A:.6f} | {A_B:.6f} | {ratio:.3f} | {verdict} |".format(
                **row, verdict="通过" if row["passed"] else "未过"
            )
        )
    lines += [
        "",
        "nodes 表示原生图，fixed 表示原有固定材质。Monster 数量按导出的材质记录（含实例变体）计，[逐项回退](monster-audit.json) 记录限制。",
        "",
        "原始 [Monster Under The Bed](https://download.blender.org/demo/cycles/monster_under_the_bed_sss_demo_by_metin_seven.blend) 由 Metin Seven 制作，基于 Blake Stevenson 的概念设计，CC BY。此处调整分辨率、采样和显示，Neo 图使用转换后的材质与灯光。",
    ]
    (out / "coverage.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
