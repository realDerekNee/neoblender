"""Localize net excess squared error on the unseen reference pixels. Diagnostic only."""

import sys
from math import log10
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from score13 import p, t, g, q, reference
from ledger13 import save
from reel13 import label, scenes, ink, white, muted, gold, teal
from PIL import Image, ImageDraw


def plate(tag, i, ref, base, new, error):
    scene = tag.split("-")[0]
    _, title, _, credit = scenes[scene]
    tile = error.reshape(12, 90, 20, 96).sum(axis=(1, 3))
    j, k = np.unravel_index(tile.argmax(), tile.shape)
    left = max(0, min(1920 - 576, k * 96 + 48 - 288))
    top = max(0, min(1080 - 432, j * 90 + 45 - 216))
    area = np.s_[top : top + 432, left : left + 576]
    sheet = Image.new("RGB", (1800, 800), ink)
    draw = ImageDraw.Draw(sheet)
    label(draw, (20, 36), f"NEOBLENDER    /    13     F{i:03}", 24, teal, bold=True, mono=True)
    label(draw, (612, 36), title + "    ·    参考点中 PSNR 下降最多的一帧", 25, white, bold=True)
    label(draw, (1780, 36), f"1:1   x {left:04}    y {top:04}", 20, muted, right=True, mono=True)
    draw.line((20, 66, 1780, 66), "#354952", 3)
    for x, src, head, hue in [
        (20, ref, "独立参考    /    256 spp", teal),
        (612, base, "逐帧    /    64 spp", gold),
        (1204, new, "视频降噪    /    固定 16 spp", white),
    ]:
        label(draw, (x, 104), head, 23, hue, bold=True)
        sheet.paste(Image.fromarray(src[area]), (x, 135))
        if x == 20:
            label(draw, (x, 620), "下排显示相同局部中间 128 行", 21, white)
            label(draw, (x, 662), "各通道相对参考的绝对误差 × 6", 20, muted)
            label(draw, (x, 706), "色阶超过 255 时截断，仅供观察", 19, muted)
        else:
            strip = np.abs(src[area].astype("i2") - ref[area].astype("i2"))[152:280]
            sheet.paste(Image.fromarray(np.minimum(strip * 6, 255).astype("u1")), (x, 595))
    label(draw, (20, 768), credit, 17, muted)
    label(draw, (1780, 768), "中心取净新增平方误差最大的 96 × 90 像素块", 18, muted, right=True)
    sheet.save(p / f"{tag}-F{i:03}-detail.png")


def detail(tag):
    scene = tag.split("-")[0]
    ref = reference(tag, True)
    summary = next(x for x in q.table(p / "summary.csv") if x["clip"] == tag)
    quality = {(int(x["frame"]), x["method"]): float(x["psnr"]) for x in q.table(p / f"{tag}-frames.csv")}
    output = []
    for i, (a, b) in enumerate(
        zip(q.frames(t / f"{scene}-64.mp4"), q.frames(p / f"{tag}.mp4"), strict=True)
    ):
        if i not in ref:
            continue
        target = ref[i].astype("f")
        y = g.assess6.luma(target)
        span = maximum_filter(y, 3) - minimum_filter(y, 3)
        aa, bb = [np.square(src - target).sum(axis=2, dtype="f8") for src in (a, b)]
        for error, arm in [(aa, "base"), (bb, "new")]:
            assert abs(10 * log10(3 * 255**2 / error.mean()) - quality[i, arm]) < 0.0001
        if i == int(summary["lowest_delta_frame"]) and "--verify" not in sys.argv:
            plate(tag, i, ref[i], a, b, bb - aa)
        for k, mask in [("low", span <= 2), ("medium", (span > 2) & (span <= 12)), ("high", span > 12)]:
            output.append(
                dict(
                    frame=i,
                    contrast=k,
                    px=int(mask.sum()),
                    base_sse=int(aa[mask].sum()),
                    new_sse=int(bb[mask].sum()),
                )
            )
    assert len(output) == 60
    save(p / f"{tag}-detail.csv", output)
    total = sum(x["new_sse"] - x["base_sse"] for x in output)
    for k in ("low", "medium", "high"):
        subset = [x for x in output if x["contrast"] == k]
        pixels = sum(x["px"] for x in subset)
        delta = sum(x["new_sse"] - x["base_sse"] for x in subset)
        print(tag, k, "area", pixels / (1920 * 1080 * 20), "net delta", delta, "share", delta / total)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if tag != "--verify":
            detail(tag)
