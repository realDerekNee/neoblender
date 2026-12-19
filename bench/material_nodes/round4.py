"""Recompute the extended suite and gallery from linear pixels, including failed cases."""

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from gates import assess
from PIL import Image, ImageDraw, ImageFont
from render import ROOT, score
from report import GROUPS, preview

EXP = Path("target/expanded")
GROUPS4 = GROUPS[:-1] + [
    (
        "Additional closures",
        "Hair PrincipledHair PrincipledVolume Absorption Scatter VolumeEmission Toon SheenBSDF Holdout",
    ),
    (
        "Ray and geometry inputs",
        "LightPath AO Bevel Wireframe Tangent UVMap ColorAttribute CameraData LightFalloff",
    ),
    (
        "Color and conversion",
        "RGBCurves HueSaturation BrightContrast Gamma Invert MapRange Clamp Blackbody Wavelength",
    ),
    ("World, textures and graphs", "Sky Environment Gabor IES NestedGroup Displacement ConstantGraph"),
]
NOTES = {
    "Hair": "曲线，反射分量，常量参数",
    "PrincipledHair": "曲线，Chiang 直接颜色",
    "Absorption": "均匀封闭介质",
    "Scatter": "均匀介质，单次散射",
    "PrincipledVolume": "均匀介质，吸收、散射和发光",
    "VolumeEmission": "仅 Volume 接口，按相机光线调制",
    "Holdout": "仅检验非透明底的 RGB",
    "Sky": "Blender 世界环境全景导出",
    "Environment": "Blender 世界环境全景导出",
    "IES": "内嵌旋转对称 Type C，表面求值",
    "LightPath": "相机射线分支",
    "LightFalloff": "表面插口",
    "AO": "余弦方向可见性",
    "Bevel": "局部立方核，首个交点",
    "RGBCurves": "257 点插值表",
    "Gabor": "受测参数组合",
    "Displacement": "几何置换，波纹球",
    "NestedGroup": "着色器组内嵌颜色组",
    "ConstantGraph": "RGB 常量编译为固定材质",
    "Simple": "原固定材质对照",
}
PRIMARY = {0: "barbershop_interior", 4: "junkshop", 12: "Monk", 13: "Monster", 83: "Classroom"}


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def audit(d):
    mats = read(d / "audit.json") or read(d / "partial-audit.json")
    reasons = Counter(v["reason"] for v in mats.values() if v.get("reason"))
    approx = sum(bool(v.get("approximations")) for v in mats.values())
    return (
        len(mats),
        approx,
        sum(reasons.values()),
        " / ".join(f"{k} ×{v}" for k, v in reasons.most_common(6)),
    )


def failure(d, fallback):
    if (d / "timeout.txt").is_file():
        return (d / "timeout.txt").read_text().strip()[:120]
    for name in ("capture.log", "ref.log", "metal.log", "inventory.log"):
        log = d / name
        if log.is_file():
            s = log.read_text(errors="replace")
            if "np.isfinite(rgb).all()" in s and "AssertionError" in s:
                return "Cycles 参考图全黑或有非有限值"
            if (
                "current: command not found" in s or "syntax error near unexpected token" in s
            ) and "Blender quit" not in s:
                return "排队脚本更新期间中止，待重跑"
            if "Corrupt .blend file" in s:
                return "Blender 拒绝读取损坏的 .blend 文件"
            if "insufficient space for geometry" in s:
                return "临时空间不足，几何导出停止"
            if "Big Endian version of Blender" in s:
                return "旧版大端格式，Blender 5 无法读取"
            if "only compatible with" in s or "requires at least Blender" in s:
                return "Blender 版本不兼容"
            rows = re.findall(r"^(?:\w*Error|Exception|panic\w*): (.+)", s, re.MULTILINE)
            for row in reversed(rows):
                if "script failed" not in row and "Traceback" not in row and "Not freed memory" not in row:
                    return row[:135]
            if "panicked" in s:
                return " ".join(s.split("panicked")[-1].strip().splitlines()[:2])[-160:]
            if "not a blend file" in s.lower() or "not a blender" in s.lower():
                return "Blender 无法读取文件"
    if "current: command not found" in fallback:
        return "排队脚本更新期间中止，待重跑"
    if "no active render camera" in fallback:
        return "无活动相机"
    if "insufficient scratch space" in fallback:
        return "临时磁盘空间不足"
    if "curl" in fallback:
        return "下载未完成"
    if "timed out" in fallback:
        return "参考渲染超时"
    return (fallback.splitlines()[0] if fallback else "待运行")[:100]


def measure(d, label, tag="neo"):
    (a, b, x), (error, noise, other, bias) = score(d, tag)
    ref = read(d / "reference.json")
    record = read(d / "run.json") if tag == "neo" else {"result": read(d / "render.json")}
    assert ref["seeds"] == [42, 83] and record["result"]["seeds"] == [117]
    if tag == "neo":
        assert record["job"]["spp"] == ref["spp"]
        for name, value in record["sha256"].items():
            if name.startswith(("cycles", "neo-", "scene.")):
                assert hashlib.sha256((d / name).read_bytes()).hexdigest() == value, (d, name)
    elif "spp" in record["result"]:
        assert record["result"]["spp"] == ref["spp"]
    judgement = assess(a, b, x)
    n, approx, fallback, reasons = audit(d)
    row = dict(
        name=label,
        spp=ref["spp"],
        size=f"{x.shape[1]}x{x.shape[0]}",
        neo42=error,
        cycles4283=noise,
        neo83=other,
        **judgement,
        bias=bias,
        materials=n,
        approximate=approx,
        fallback=fallback,
        binary_sha256=record["result"].get("binary_sha256")
        or next(
            (
                v
                for k, v in record.get("sha256", {}).items()
                if k not in ("neo-0.aov", "cycles42.npy", "cycles83.npy", "scene.json")
            ),
            "",
        ),
        limitations=reasons or NOTES.get(label, ""),
    )
    return row, (a, x, b, abs(x - (a + b) * 0.5) * 5)


def sheets(out, key, title, data):
    for p in range(0, len(data), 9):
        rows = data[p : p + 9]
        width, height = 1112, 90 + 150 * len(rows)
        img = Image.new("RGB", (width, height), "#101621")
        pen = ImageDraw.Draw(img)

        def font(n):
            return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)

        pen.text((22, 15), title, font=font(24), fill="#e8eef9")
        pen.text(
            (width - 21, 22),
            "Max RMSE ratio ≤ 1    /    Mean ±2%    /    RGB ±3%",
            anchor="ra",
            font=font(15),
            fill="#96acc4",
        )
        for j, label in enumerate(["Cycles 42", "Neo 117", "Cycles 83", "|Neo − mean| × 5"]):
            pen.text((320 + 222 * j, 56), label, anchor="ma", font=font(16), fill="#d1dded")
        for i, (row, buffers) in enumerate(rows):
            y = 84 + 150 * i
            if i % 2 == 0:
                pen.rectangle((0, y, width, y + 146), fill="#18212e")
            name = row["name"]
            pen.text((17, y + 25), name[:23], font=font(17 if len(name) < 19 else 14), fill="#f4f8ff")
            pen.text(
                (17, y + 52),
                f"{row['ratio']:.4f}",
                font=font(22),
                fill="#76d8b8" if row["passed"] else "#ff9677",
            )
            pen.text((17, y + 89), f"{row['spp']} spp    {row['size']}", font=font(13), fill="#9eafc4")
            pen.text(
                (17, y + 110),
                f"Mean {row['energy_pct']:+.2f}%   RGB {row['channel_pct']:.2f}%",
                font=font(12),
                fill="#9eafc4" if row["energy_ok"] else "#ff9677",
            )
            for j, x in enumerate(buffers):
                im = preview(x)
                scale = min(206 / im.width, 140 / im.height)
                im = im.resize(
                    (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                    Image.Resampling.LANCZOS,
                )
                img.paste(im, (320 + j * 222 - im.width // 2, y + 73 - im.height // 2))
        img.save(out / f"{key}-{p // 9 + 1}.png")


def table(rows, out, name):
    if not rows:
        return
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    md = [
        f"# {name} · {sum(r['passed'] for r in rows)} / {len(rows)} 项图像过线",
        "",
        "相机、分辨率和采样数相同。线性 RGB 全帧 RMSE 分别除以 Cycles 42 与 83 之间的 RMSE，两侧都要 ≤ 1。相对两张参考的平均值，全图三通道均值偏差要在 ±2% 内，单通道偏差在 ±3% 内。单通道分母最低取全图均值的 1%。",
        "",
        "另把画面分成 4 × 4 块，列出绝对偏差最大的局部通道及其有符号偏差。分母下限为全图均值的 5%。超过 ±6% 标作警示，单列诊断，不改变主判据。原始 RMSE 和从左上角起算的零基分块坐标见同名 CSV。",
        "",
        "|测试|spp|对 42 比值|对 83 比值|全图均值|最大通道|最差分块|主判据|测试范围或限制|",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        reasons = [msg for k, msg in [("both_seeds", "RMSE"), ("energy_ok", "均值")] if not r[k]]
        md.append(
            "|{name}|{spp}|{ratio_42:.5f}|{ratio_83:.5f}|{energy_pct:+.3f}%|{channel_pct:.3f}%|{tile_channel} {signed_tile_pct:+.3f}%{alert}|{status}|{note}|".format(
                **r,
                alert="" if r["local_diagnostic"] else " ⚠",
                status="通过" if r["passed"] else "**未过 " + "、".join(reasons) + "**",
                note=r["limitations"].replace("|", "/") or "受测配置",
            )
        )
    (out / (name + ".md")).write_text("\n".join(md) + "\n")


def pack(z, name, d, tag="neo"):
    names = [
        "reference.json",
        "cycles42.npy",
        "cycles83.npy",
        tag + "-0.aov",
        "run.json",
        "render.json",
        "audit.json",
        "partial-audit.json",
        "source.json",
        "inventory.json",
    ]
    for f in names:
        if (d / f).is_file():
            z.write(d / f, name + "/" + f)


def main(out, frames, compiled=None, quality=None, large_atlas=None, fixtures=None):
    out.mkdir(exist_ok=True, parents=True)
    full = []
    with zipfile.ZipFile(
        out / "nodes.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as archive:
        for i, (title, names) in enumerate(GROUPS4):
            rows = []
            for name in names.split():
                d = (fixtures or (ROOT if i < 6 else EXP)) / name
                rows.append(measure(d, name))
                pack(archive, name, d)
            sheets(out, f"nodes-{i + 1:02}", title, rows)
            full.extend(r for r, _ in rows)
    table(full, out, "coverage")
    animation(out, frames)
    if compiled:
        animation(out, compiled, "compiled-")
    if quality:
        animation(out, quality, "quality-")
    packed = Path("target/packed4")
    if packed.is_dir():
        cases = []
        with zipfile.ZipFile(
            out / "packed.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
        ) as archive:
            for d in sorted(packed.glob("Image*")):
                if (d / "run.json").is_file():
                    cases.append(measure(d, d.name))
                    pack(archive, d.name, d)
        sheets(out, "packed", "RGBA8 texture storage", cases)
        table([r for r, _ in cases], out, "packed")
    if large_atlas:
        # Isolate storage capacity using one blend, one binary and the same reference pair.
        normal = EXP / "junkshop"
        assert read(normal / "source.json") == read(large_atlas / "source.json")
        variants = []
        with zipfile.ZipFile(out / "atlas.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for size, path in ((1, normal), (2, large_atlas)):
                label = f"Junkshop {size} GiB"
                variants.append(measure(path, label))
                pack(z, label, path)
        a, b = variants
        assert a[0]["binary_sha256"] == b[0]["binary_sha256"] and a[0]["binary_sha256"]
        assert all((a[1][i] == b[1][i]).all() for i in (0, 2))
        sheets(out, "atlas", "Junkshop   /   Packed image capacity", variants)
        table([row for row, _ in variants], out, "atlas")
    gallery(out)


def animation(out, frames, prefix=""):
    anim = []
    with zipfile.ZipFile(
        out / (prefix + "frames.zip"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as archive:
        if (frames / "comparison.json").exists():
            archive.write(frames / "comparison.json", "capture-comparison.json")
        for d in sorted(frames.glob("[0-9]*")):
            if (d / "render.json").exists():
                anim.append(measure(d, "Frame " + d.name, "frame"))
                pack(archive, d.name, d, "frame")
        archive.writestr("comparison.json", json.dumps([row for row, _ in anim], indent=2))
    sheets(out, prefix + "motion", "Animated sockets and displaced geometry", anim)
    table([r for r, _ in anim], out, prefix + "animation")


def gallery(out):
    catalog = read(Path(__file__).with_name("catalog.json"))
    rows = []
    summary = []
    materials = []
    with zipfile.ZipFile(
        out / "demo-data.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as archive:
        for i, entry in enumerate(catalog):
            root = Path(f"target/gallery/run/d{i:03d}")
            info = read(root / "status.json")
            if not info and i not in PRIMARY:
                root = Path(f"target/gallery/preflight/d{i:03d}")
                info = read(root / "status.json")
            if info:
                assert entry["url"] == info["url"]
                archive.write(root / "status.json", f"d{i:03d}/status.json")
            files = info.get("files") or {"view0": {}}
            for view, f in files.items():
                name = PRIMARY.get(i, f"d{i:03d}" + ("." + view[4:] if len(files) > 1 else ""))
                d = EXP / name if i in PRIMARY else root / view
                n, approx, missing, reason = audit(d)
                inventory = read(d / "inventory.json")
                source = read(d / "source.json")
                records = read(d / "audit.json") or read(d / "partial-audit.json")
                for material, data in records.items():
                    # Blender names can begin with a formula marker. Keep
                    # exported text inert in spreadsheet applications.
                    name_safe = (
                        "'" + material if material.lstrip().startswith(("=", "+", "-", "@")) else material
                    )
                    materials.append(
                        {
                            "archive": i,
                            "scene": name,
                            "material": name_safe,
                            "path": data.get("path", ""),
                            "nodes": " ".join(data.get("nodes", [])),
                            "fallback": data.get("reason", ""),
                            "approximations": " / ".join(data.get("approximations", [])),
                            "moved_vertices": sum(v["vertices"] for v in data.get("displacement", [])),
                        }
                    )
                if not reason and approx:
                    notes = Counter(
                        str(s)
                        for v in (read(d / "audit.json") or read(d / "partial-audit.json")).values()
                        for s in v.get("approximations", [])
                    )
                    reason = " / ".join(f"{k} ×{v}" for k, v in notes.most_common(4))
                row = {
                    "id": i,
                    "name": name,
                    "url": entry["url"],
                    "file": f.get("source", ""),
                    "archive_sha256": info.get("sha256", ""),
                    "blend_sha256": source.get("sha256", ""),
                    "camera": inventory.get("camera", ""),
                    "stage": "预检"
                    if info.get("inventory")
                    else ("渲染流程" if info or i in PRIMARY else "未开始"),
                    "objects": inventory.get("objects", ""),
                    "node_types": " ".join(sorted(inventory.get("nodes", {}))),
                    "materials": n,
                    "approximations": approx,
                    "fallback": missing,
                    "nodes": reason,
                    "spp": "",
                    "ratio": "",
                    "ratio_42": "",
                    "ratio_83": "",
                    "energy_pct": "",
                    "channel_pct": "",
                    "local_diagnostic": "",
                    "status": "待运行",
                    "extra_files": max(0, len(info.get("candidates", [])) - len(files)),
                }
                if (
                    (d / "neo-0.aov").exists()
                    and (d / "run.json").exists()
                    and not f.get("references_only")
                    and (i in PRIMARY or "ratio" in f or f.get("error_message") == "")
                ):
                    r, v = measure(d, name)
                    if v[1].max() <= 0:
                        reason = "Metal 全黑，有效参考图" + (" / " + reason if reason else "，成因未确认")
                        row["nodes"] = reason
                    row.update(
                        spp=r["spp"],
                        ratio=r["ratio"],
                        ratio_42=r["ratio_42"],
                        ratio_83=r["ratio_83"],
                        energy_pct=r["energy_pct"],
                        channel_pct=r["channel_pct"],
                        local_diagnostic=r["local_diagnostic"],
                        status="图像过线" if r["passed"] else "图像未过",
                    )
                    r["limitations"] = reason or (
                        "无记录回退，场景级成因未确认" if not r["passed"] else "受测场景"
                    )
                    if not r["passed"] and not row["nodes"]:
                        row["nodes"] = r["limitations"]
                    rows.append((r, v))
                elif info or i in PRIMARY:
                    e = f.get("error_message") or info.get("error_message", "")
                    if inventory and not inventory.get("camera"):
                        row.update(status="无活动相机")
                    elif info.get("inventory") and inventory:
                        row.update(status="已预检，未渲染")
                    elif f.get("references_only"):
                        row.update(status="已完成两张 Cycles CPU 参考图，待导出及 Metal 渲染", spp=info["samples"])
                    else:
                        state = failure(d, e)
                        if info.get("inventory") and state == "参考渲染超时":
                            state = "预检超时"
                        row.update(status=state)
                if (d / "inventory.json").is_file() or i in PRIMARY:
                    pack(archive, name, d)
                summary.append(row)
    if materials:
        with (out / "materials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=materials[0].keys())
            writer.writeheader()
            writer.writerows(materials)
    rows.sort(key=lambda pair: pair[0]["name"] not in PRIMARY.values())
    sheets(out, "demo", "Official Blender scenes", rows)
    table([r for r, _ in rows], out, "demo-scores")
    with (out / "catalog.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    md = [
        "# Blender 官方文件逐项审计",
        "",
        "数字编号对应 download.blender.org 下载清单。列出的误差比取两侧 RMSE 比值中的较大值。图像判定同时检查均值和各通道，详见 demo-scores.csv。预检仅读取默认场景、相机、对象和顶层节点，不计为图像验证。一个归档可能有多个入口。未参与测试的附加文件数列在 CSV 的 extra_files 列。带有近似、回退或缺失素材的场景即使图像过线，也不能证明节点完整支持。节点列来自导出日志，不表示已单独确定画面差值的原因。",
        "",
        "|编号|文件|状态|spp|误差比|材质 / 近似 / 回退|已识别限制|",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in summary:
        filename = r["url"].rsplit("/", 1)[-1]
        short = r["name"] if r["id"] in PRIMARY else filename
        if "." in r["name"] and r["file"]:
            short = r["name"] + " " + Path(r["file"]).name.replace("|", "/").replace("]", "")
        md.append(
            "|{id}|[{title}]({url})|{state}|{spp}|{value}|{materials} / {approximations} / {fallback}|{issues}|".format(
                **r,
                title=short,
                state=r["status"].replace("|", "/"),
                value=f"{r['ratio']:.4f}" if r["ratio"] != "" else "—",
                issues=r["nodes"].replace("|", "/"),
            )
        )
    (out / "catalog.md").write_text("\n".join(md) + "\n")
    print("archive statuses", Counter(row["status"][:28] for row in summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=Path, default=Path("target/wave"))
    parser.add_argument("--compiled", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--large-atlas", type=Path, help="Optional 2 GiB Junkshop experiment")
    parser.add_argument("--fixtures", type=Path, help="Single snapshot root for all 89 static tests")
    args = parser.parse_args()
    main(args.output, args.frames, args.compiled, args.quality, args.large_atlas, args.fixtures)
