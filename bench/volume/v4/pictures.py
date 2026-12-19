"""Contact sheets use only actual output pixels. Enlargement is nearest-neighbor."""

from pathlib import Path
import sys, secrets, zipfile, io
from PIL import Image
from audit import rgb, offsets, crops
from evidence import table, plate
from compare import scenes, studies, products
from capture import base, film
from regions import old, refs
from lease import root

labels = dict(
    phone="光束与手机",
    stage="舞台烟雾",
    perfume="香水瓶",
    crescent="凹形折面",
    rose_feet="粉色切面瓶",
    lantern="九棱玻璃灯",
    kite="半透明菱形晶体",
)
focus = {
    "phone": (856, 292, "摄像头"),
    "stage": (102, 50, "亮烟"),
    "perfume": (1064, 486, "窄高光"),
    "crescent": (620, 541, "左下折面"),
    "rose_feet": (955, 397, "液面与瓶壁"),
    "lantern": (823, 329, "内层液芯"),
    "kite": (797, 388, "折面交汇"),
}


def pictures(out, items):
    out.mkdir(parents=True, exist_ok=True)
    temp = base / "plates"
    temp.mkdir(exist_ok=True)

    def block(src, xy, tag, caption, w=320, h=178):
        file = temp / f"{tag}.png"
        crops(src, xy, w, h).save(file, compress_level=1)
        return (file, caption, None)

    worst = []
    for n in items:
        p, r = film / n / "035.png", refs(n)
        if n in studies:
            category = "主盲测" if n == "lantern" else "补充挑战" if n == "kite" else "开发对照"
            plate(
                out / f"{n}-full.png",
                f"{category}    /    {labels[n]}",
                "两列均为 1920 × 1080 原始尺寸。使用相同场景、相机、灯光和 AgX 变换。",
                ["NeoBlender    /    208 spp", "Cycles    /    2048 spp"],
                [
                    [
                        (p, "Metal   ·   OIDN Quality", None),
                        (r, "Metal   ·   8 × 256 spp   ·   无降噪", None),
                    ]
                ],
            )
        d = offsets(rgb(p), rgb(r))
        x, y = int(d["x"]), int(d["y"])
        xy = (min(max(0, x - 154), 1600), min(max(0, y - 83), 902), "")
        worst.append(
            [
                block(v, xy, f"{n}-worst-{j}", note)
                for j, (v, note) in enumerate(
                    [
                        (p, labels[n]),
                        (r, f"最大偏差   {d['worst']:.2f}     ·     x {x}   y {y}"),
                        (r.parent / "holdout.png", "独立后四组   ·   同坐标"),
                    ]
                )
            ]
        )
        if n in ("lantern", "kite"):
            rows = []
            detail = (876, 653, "灯体下沿与折射") if n == "lantern" else (891, 613, "下尖角与反光")
            for k, part in enumerate([focus[n], detail, (*xy[:2], "偏差最大处")]):
                rows.append(
                    [
                        block(v, part, f"{n}-{j}-{k}", f"{part[2]}     ·     x {part[0]}   y {part[1]}")
                        for j, v in enumerate((p, r))
                    ]
                )
            plate(
                out / f"{n}-200.png",
                labels[n] + "    /    200%",
                "同一像素区域放大两倍，保留原始颗粒和边缘。最后一行按全帧扫描选取。",
                ["NeoBlender    /    208 spp", "Cycles    /    2048 spp"],
                rows,
                (640, 356),
            )
    if set(products).issubset(items):
        plate(
            out / "products-full.png",
            "三支产品片    /    第 36 帧",
            "每列 1920 × 1080，使用同一相机与灯光。放大请查看原文件。",
            ["NeoBlender    /    Metal · OIDN Quality", "Cycles    /    Metal · 2048 spp"],
            [
                [
                    (film / n / "035.png", labels[n] + "    ·    " + spp, None),
                    (refs(n), "8 × 256 spp   ·   无降噪", None),
                ]
                for n, spp in zip(products, ["80–640 spp", "112 spp", "208 spp"])
            ],
        )
    if len(items) == len(scenes):
        plate(
            out / "worst-200.png",
            "七个场景    /    最差区域    ·    200%",
            "每张图划为 14,400 个 12 × 12 小块，取 RGB 平均差中绝对值最大的通道。坐标标记该块的左上角。",
            ["NeoBlender", "Cycles    /    2048 spp", "Cycles    /    1024 spp   B 组"],
            worst,
            (640, 356),
        )
    if "crescent" in items:
        n = "crescent"
        paths = [old / n / "035.png", film / n / "035.png", refs(n)]
        rows = []
        for k, part in enumerate([(611, 494, "左侧斜面"), (687, 617, "折面下沿")]):
            notes = []
            for j, p in enumerate(paths):
                x, y = [(744, 612), (780, 672)][k]
                pix = rgb(p)[y : y + 12, x : x + 12].mean((0, 1))
                notes.append(
                    block(
                        p,
                        part,
                        f"fold-{k}-{j}",
                        f"({x}, {y})     ·     RGB    " + "   /   ".join("%.1f" % q for q in pix),
                    )
                )
            rows.append(notes)
        plate(
            out / "fold-200.png",
            "凹形玻璃    /    折面红偏    ·    200%",
            "三列使用第三轮同一份原始场景。下方列出对应 12 × 12 像素小块的平均 RGB。",
            ["修正前", "修正后", "Cycles    /    2048 spp"],
            rows,
            (640, 356),
        )
    if "rose_feet" in items:
        n = "rose_feet"
        paths = [old / "flask/035.png", film / n / "035.png", refs(n)]
        overview = []
        for i, p in enumerate(paths):
            dest = temp / f"rose-{i}.png"
            with Image.open(p) as im:
                im.crop((420, 0, 1500, 1080)).convert("RGB").resize(
                    (640, 640), Image.Resampling.LANCZOS
                ).save(dest)
            overview.append(
                (
                    dest,
                    ["旧材质与矩形背光", "完整折射、渐变背光与微小底隙", "与中列完全相同的输入"][i],
                    None,
                )
            )
        rows = [
            overview,
            [
                block(p, (944, 381, ""), f"liquid-{i}", note, 320, 320)
                for i, (p, note) in enumerate(
                    zip(paths, ["液面右上方多重错位反射", "同位置   ·   200%", "同位置   ·   200%"])
                )
            ],
        ]
        plate(
            out / "rose-200.png",
            "切面瓶    /    液面与反光",
            "保留瓶型和相机。上排为主体全貌，下排为相同区域的两倍像素图。左列到中列含场景调整。",
            ["第三轮原图", "新版   ·   NeoBlender", "新版   ·   Cycles 2048 spp"],
            rows,
            (640, 640),
        )
        diag = [
            base / "flask_old/frame_128spp.png",
            root / "check/flask_orig/reference-128.png",
            base / "flask_a/frame.png",
        ]
        plate(
            out / "steps.png",
            "切面瓶    /    阶梯来源    ·    200%",
            "诊断用低采样局部。右列只将两层玻璃的 alpha 改为 1，仍可见面积灯本身的矩形反射。",
            [
                "原生    /    128 spp 原始采样",
                "Cycles    /    128 spp 原始采样",
                "原生    /    112 spp 重建",
            ],
            [
                [
                    block(p, (944, 381, ""), f"steps-{j}", note, 320, 320)
                    for j, (p, note) in enumerate(
                        zip(diag, ["旧灯光、旧材质", "同一输入", "完整折射、旧灯光"])
                    )
                ]
            ],
            (640, 640),
        )
    if "perfume" in items:
        n = "perfume"
        from regions import pair

        rows = []
        for k, (left, right, seed) in enumerate(
            zip(
                [old / n / "035.png", *pair("old", n)],
                [film / n / "035.png", *pair("current", n)],
                [42, 1789, 8737],
            )
        ):
            row = []
            for j, v in enumerate([left, right, refs(n)]):
                red = rgb(v)[384:396, 696:708, 0].mean()
                row.append(
                    block(
                        v,
                        (568, 302, ""),
                        f"wall-{j}-{k}",
                        ("种子 " + str(seed) if j < 2 else "固定参考") + f"    ·    R  {red:.1f}",
                    )
                )
            rows.append(row)
        plate(
            out / "shoulder-200.png",
            "香水瓶肩部    /    200%",
            "最大偏差在左上沿。R 为左上角 (696, 384) 起 12 × 12 像素的红色均值。",
            ["第三轮", "第四轮", "Cycles    /    2048 spp"],
            rows,
            (640, 356),
        )
        rows = []
        for i in [0, 35, 59]:
            reference = refs(n) if i == 35 else root / f"check/perfume-{i+1:02d}/reference-1024.png"
            row = []
            for k, path in enumerate([old / n / f"{i:03d}.png", film / n / f"{i:03d}.png", reference]):
                samples = 208 if k < 2 else (2048 if i == 35 else 1024)
                row.append(
                    block(
                        path,
                        (840, 812, ""),
                        f"base-{i}-{k}",
                        f"第 {i+1} 帧    ·    {samples} spp",
                        320,
                        140,
                    )
                )
            rows.append(row)
        plate(
            out / "bottom-200.png",
            "香水液体底部    /    极细的亮边  ·  200%",
            "各列取相同坐标。第一帧的亮线左端和上方较弱的反射在放大后仍有差别。",
            ["第三轮", "第四轮", "Cycles"],
            rows,
            (640, 280),
        )
    if "stage" in items and "perfume" in items:
        rows = []
        for k, (n, part) in enumerate(
            [("stage", focus["stage"]), ("perfume", focus["perfume"]), ("perfume", (1022, 888, "底部反光"))]
        ):
            rows.append(
                [
                    block(v, part, f"products-{j}-{k}", f"{labels[n]}   ·   {part[2]}")
                    for j, v in enumerate((old / n / "035.png", film / n / "035.png", refs(n)))
                ]
            )
        plate(
            out / "noise-200.png",
            "亮烟和窄高光    /    200%",
            "三个区域均取自各片第 36 帧。原生前后采样数不变，参考图未降噪。",
            ["第三轮", "第四轮", "Cycles    /    2048 spp"],
            rows,
            (640, 356),
        )


def pack(out):
    answers = []
    with zipfile.ZipFile(out / "AB-200.zip", "x", zipfile.ZIP_STORED) as z:
        for i, n in enumerate(scenes):
            xy = focus[n]
            for kind in ["full", "detail"]:
                flip = secrets.randbelow(2)
                answers.append(dict(id=i + 1, scene=n, view=kind, native="AB"[flip], cycles="BA"[flip]))
                for j in range(2):
                    p = (film / n / "035.png", refs(n))[j ^ flip]
                    with Image.open(p) as source:
                        im = source.convert("RGB") if kind == "full" else crops(p, xy)
                        # Use the same file format, no metadata or per-engine timestamps.
                        buf = io.BytesIO()
                        im.info.clear()
                        im.save(buf, format="PNG", compress_level=3)
                        z.writestr(zipfile.ZipInfo(f'{i+1:02d}/{kind}-{"AB"[j]}.png'), buf.getvalue())
    table(out / "AB-key.csv", answers)
    with zipfile.ZipFile(out / "AB-200.zip") as z:
        assert len(z.namelist()) == 4 * len(scenes) and z.testzip() is None


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["pack"]:
        pack(out)
    else:
        pictures(out / "proof", sys.argv[2:] or scenes)
