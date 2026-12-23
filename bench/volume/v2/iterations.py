"""Archive the original takes and the highlight we still need to match."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image
from evidence import load, plate, score, root, table
from lease import canonical


def redesign(out, old):
    rows = []
    for scene, left, right in [
        ("stage", "舞台    /    单层条纹", "前景低烟、中景光锥、后景烟团"),
        ("perfume", "香水    /    旧版填充物", "外雾、透明玻璃与瓶内散射"),
    ]:
        rows.append(
            [
                (old / (scene + ".png"), left, None),
                (root / "film" / scene / "035.png", right, None),
                (root / "hero" / scene / "reference-2048.png", "新版同机位    /    无降噪", None),
            ]
        )
    plate(
        out / "redesign.png",
        "舞台与香水    /    两次布光",
        "第 36 帧    ·    画面等比缩放    ·    旧版仅比较设计变化，像素评估使用右侧两列的 1080p 原帧",
        ["第一版    /    720p", "第二版    /    1080p", "新版 Cycles    /    2048 spp"],
        rows,
        (768, 432),
    )


def changes(out):
    rows, data = [], []
    for name, before, after, a, b, xy in [
        ("phone", "phone_fixed/035", "film/phone/035", "固定 192 spp", "96 至 640 spp", (797, 158)),
        (
            "perfume",
            "nested_before_phase/perfume/no_guide",
            "nested_before_roulette/perfume/warm",
            "传递相函数 PDF 之前",
            "传递相函数 PDF 之后",
            (668, 488),
        ),
    ]:
        ref = root / "hero" / name / "reference-2048.png"
        assert canonical(root / (before + ".nb")) == canonical(root / (after + ".nb"))
        row = []
        for take, label in [(before, a), (after, b)]:
            p = root / (take + ".png")
            (t,) = [c for c in load(p.parent / "cost.jsonl") if c["name"] == p.stem]
            m = score(p, ref)
            data.append(dict(scene=name, take=take, ms=t["total"], **m))
            row.append((p, f"{label}    /    {m['psnr']:.2f} dB    /    细节 {m['detail']:.2f} dB", xy))
        row.append((ref, "手机" if name == "phone" else "香水    /    两次均为 128 spp，关闭方向引导", xy))
        rows.append(row)
    table(out / "iteration.csv", data)
    plate(
        out / "iteration.png",
        "镜头边缘与折射后的间接光",
        "第 36 帧    ·    原尺寸局部    ·    PSNR 和细节分数取整帧    ·    香水成片进一步提高至 256 spp",
        ["修改前", "修改后", "Cycles    /    2048 spp"],
        rows,
        (624, 374),
    )


def reflection(out):
    ref = root / "hero/perfume/reference-2048.png"
    native = root / "film/perfume/035.png"
    before = root / "before_roulette/035.png"
    assert before.with_suffix(".nb").read_bytes() == native.with_suffix(".nb").read_bytes()
    info = []

    def measure(p, xy):
        x, y = xy
        im = Image.open(p).convert("RGB")
        values = np.array(im.crop((x, y, x + 24, y + 24))).mean(axis=(0, 1))
        info.append(dict(image=str(p.relative_to(root)), **dict(zip("RGB", values))))
        return "  /  ".join("%.1f" % v for v in values)

    row = [(p, measure(p, (1201, 948)), (958, 772)) for p in (before, native, ref)]
    plate(
        out / "reflection.png",
        "透明面的路径终止    /    瓶底右侧反光",
        "原尺寸裁切    ·    下方为 x 1201、y 948 起 24 × 24 像素的平均 RGB（8 位）",
        ["修正前    /    256 spp", "修正后    /    256 spp", "Cycles    /    2048 spp"],
        [row],
        (456, 308),
    )
    for label in ("original", "unclamped", "no_key", "no_gloss_filter", "direct"):
        p = root / "reflection2" / (label + ".png")
        assert Image.open(p).size == (128, 128)
        measure(p, (49, 60))
    for label in ("base", "light", "pass", "both"):
        p = root / "roulette" / (label + ".png")
        assert Image.open(p).size == (128, 128)
        measure(p, (49, 60))
    table(out / "reflection.csv", info)
    stats = []
    # Endpoints use the camera motion to check a different part of the bottle.
    for frame in (36, 1, 60):
        target = ref if frame == 36 else root / "check" / f"perfume-{frame:02d}" / "reference-1024.png"
        ident = f"{frame-1:03d}"
        for folder in (before.parent, native.parent):
            image = folder / (ident + ".png")
            assert image.with_suffix(".nb").read_bytes() == (native.parent / (ident + ".nb")).read_bytes()
            cost = load(folder / "cost.jsonl")[frame - 1]
            assert cost["name"] == ident and cost["spp"] == 256
            stats.append(
                dict(
                    frame=frame,
                    image=str(image.relative_to(root)),
                    reference_spp=2048 if frame == 36 else 1024,
                    ms=cost["total"],
                    **score(image, target),
                )
            )
    table(out / "roulette.csv", stats)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    redesign(out, Path(sys.argv[2]))
    reflection(out)
    changes(out)
