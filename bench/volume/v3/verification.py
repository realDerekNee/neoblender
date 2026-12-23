"""Verify the common render inputs, display the worst signed patch and quantify encode losses."""

import hashlib
import json
import subprocess
import os
import sys
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from audit import all_names, batch, heldout, base, film, costs, crops, ref_pair, rgb, offsets
from evidence import names, plate, table
from lease import examples, root


def digest(b):
    return hashlib.sha256(b).hexdigest()


def equal_inputs(out):
    # Check the compiled IR. Exclude only native sampling controls that do
    # not appear anywhere in the Cycles node graph. Log every exclusion.
    data = []
    for n in all_names:
        for i in ([0, 35, 59] if n in batch else [35]):
            p, r = ref_pair(n, i)
            script = p.with_suffix(".nb")
            new = json.loads(
                subprocess.check_output(
                    [examples / "volume_ir", script], env=dict(os.environ, RAYON_NUM_THREADS="2")
                )
            )
            old = json.loads((r.parent / "scene.json").read_text())
            fields = []
            a, b = [m["environment"]["fog_box"] for m in (new, old)]
            for left, right, key in [
                (a, b, "steps"),
                (a.get("liquid") or {}, b.get("liquid") or {}, "guide"),
                (a.get("liquid") or {}, b.get("liquid") or {}, "ior"),
            ]:
                if left.get(key) != right.get(key):
                    assert n in batch and i == 35
                    fields.append(f"{key} {right[key]} -> {left[key]}")
                    del left[key], right[key]
            assert new == old, (n, i)
            canon = json.dumps(new, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            data.append(
                dict(
                    scene=n,
                    frame=i + 1 if n in batch else 1,
                    scene_sha=digest(script.read_bytes()),
                    common_ir_sha=digest(canon),
                    sampling_only=" | ".join(fields) or "none",
                    native_png_sha=digest(p.read_bytes()),
                    cycles_png_sha=digest(r.read_bytes()),
                )
            )
    table(out / "inputs.csv", data)


def worst(out):
    rows = []
    for n in all_names:
        p, r = ref_pair(n)
        hold = r.parent / "holdout.png"
        a, b = rgb(p), rgb(r)
        d = offsets(a, b)
        x, y = d["x"], d["y"]
        left, top = min(1920 - 304, max(x + 6 - 152, 0)), min(1080 - 146, max(y + 6 - 73, 0))
        row = []
        for j, src in enumerate([p, r, hold]):
            t = base / f"{n}-worst-{j}.png"
            crops(src, (left, top, ""), 304, 146).save(t)
            caption = [
                names[n],
                f"最大偏差  {d['worst']:.2f}     /     x {x}   y {y}",
                "同坐标的第二组参考",
            ][j]
            row.append((t, caption, None))
        rows.append(row)
    plate(
        out / "worst-200.png",
        "最大局部偏差   /   200%",
        "按每张图 14,400 个 12 × 12 像素块逐一检查，列出平均 RGB 差绝对值最大的区域。坐标为误差块左上角。",
        ["NeoBlender", "Cycles   /   2048 spp", "Cycles   /   1024 spp   B 组"],
        rows,
        (608, 292),
    )


def transport(out):
    rows = []
    tiles = []
    for n, x, y in [("stage", 392, 944), ("stage", 1376, 968), ("perfume", 1208, 536)]:
        folder = base / f"d{x}"
        if not folder.exists():
            continue
        row = []
        for j, source in enumerate(
            [
                "base",
                "min_light_bounces",
                "sample_clamp_indirect",
                "blur_glossy",
                "min_transparent_bounces",
                "use_light_tree",
                "volume_step_rate",
                "old",
                "new",
                "reference",
            ]
        ):
            if source in ["old", "new", "reference"]:
                p = {
                    "old": root / "film" / n / "035.png",
                    "new": ref_pair(n)[0],
                    "reference": ref_pair(n)[1],
                }[source]
                tile = Image.open(p).convert("RGB").crop((x, y, x + 96, y + 96))
            else:
                tile = Image.open(folder / (source + ".png")).convert("RGB")
            # Blender truncates the float32 border to integer pixels.
            # Use the common central 92 rows even for a 95 or 97 row image.
            offset = (
                0
                if source in ("old", "new", "reference")
                else 1080 - y - int(np.float32((1080 - y) / 1080) * np.float32(1080))
            )
            assert tile.width == 96 and 95 <= tile.height <= 97
            tile = tile.crop((0, 2 - offset, 96, 94 - offset))
            mu = np.asarray(tile)[38:62, 40:64].mean(axis=(0, 1))
            rows.append(
                dict(scene=n, x=x + 40, y=y + 40, source=source, red=mu[0], green=mu[1], blue=mu[2])
            )
            if j in (0, 1, 7, 8, 9):
                t = base / f"tile-{x}-{j}.png"
                tile.resize((288, 276), Image.Resampling.NEAREST).save(t)
                row.append((t, "   /   ".join(f"{k:.1f}" for k in mu), None))
        tiles.append(row)
    if rows:
        table(out / "ablation.csv", rows)
        plate(
            out / "ablation.png",
            "反光与瓶壁   /   光路消融",
            "左两列为 Cycles 局部 384 spp 诊断，最右列是整幅独立高采样参考。图下为固定 24 × 24 区域的 RGB 均值。",
            ["默认终止", "延迟终止", "上轮原生", "本轮原生", "Cycles 2048"],
            tiles,
            (288, 276),
        )


def examples_sheet(out):
    items = []
    for n, desc in [
        ("flask", "旋转切面瓶   /   外雾、玻璃和散射液体"),
        ("profile", "轮廓挤出体   /   烟密度剔除与遮光"),
    ]:
        p = film / n / "035.png"
        for ext in [".nb", ".png"]:
            shutil.copyfile(p.with_suffix(ext), out / (n + ext))
        info = costs(n)[35]
        items.append((p, f"{desc}    ·    独立首帧 {info['total']/1000:.2f} 秒", None))
    plate(
        out / "meshes.png",
        "网格边界   /   开发样例",
        "仅验证形状和密度，未计入留出测试或三支产品片的速度统计。",
        ["shell_mesh + liquid_mesh", "smoke_void"],
        [items],
        (960, 540),
    )
    shutil.copyfile(film / heldout / "035.nb", out / "crescent.nb")


def decode(out):
    data = []
    for n in batch:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-filter_threads",
            "2",
            "-i",
            str(out / "shots" / (n + ".mov")),
            "-vf",
            "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:
            for i in range(60):
                raw = pipe.stdout.read(1920 * 1080 * 3)
                image = np.frombuffer(raw, dtype=np.uint8).reshape(1080, 1920, 3)
                src = rgb(film / n / f"{i:03d}.png")
                err = np.abs(image - src)
                data.append(
                    dict(
                        scene=n,
                        frame=i + 1,
                        mae=float(err.mean()),
                        p99=float(np.percentile(err, 99)),
                        max=int(err.max()),
                    )
                )
            assert pipe.stdout.read() == b"" and pipe.wait() == 0
    table(out / "proof" / "encode.csv", data)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    for task in sys.argv[2:]:
        {
            "inputs": equal_inputs,
            "worst": worst,
            "transport": transport,
            "examples": examples_sheet,
            "decode": decode,
        }[task](d)
