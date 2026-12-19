"""Describe raw residuals after capture. Reference contours never enter Metal."""

from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter

from assess6 import here, read, luma, save, table, cases
from compare import label, BG, GREY, WHITE, TEAL, GOLD

regions = {
    "classroom": {"front": np.s_[640:, :], "window": np.s_[:640, 1488:]},
    "blind": {"metal": np.s_[306:614, 836:1764]},
}


def analyze(candidate, verify=False):
    entries = []
    panel = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(panel)
    label(d, (24, 40), "编码前    /    与 256 spp 参考的亮度绝对误差", 28, WHITE, bold=True)
    label(
        d, (1896, 40), "亮度差放大 8 倍    ·    白色误差最大    ·    数字为原尺度 MAE", 21, GREY, right=True
    )
    titles = ["原版   ·   64 spp", "第五轮   ·   光路分离", "第六轮   ·   分层积分"]
    index = 0
    for scene, ids in cases.items():
        for i in sorted(ids):
            truth = read("truth", scene, i)[0].astype("f")
            y = luma(truth)
            edges = (maximum_filter(y, 3) - minimum_filter(y, 3)) >= 24.0
            details = []
            if scene == "classroom" and i == 103:
                details = [("F103   前排倒影", 1312, 844), ("F103   右窗", 1312, 154)]
            if scene == "blind" and i == 201:
                details = [("F201   金属边", 1110, 310)]
            for j, tag in enumerate(["base64", "hold17", candidate]):
                raw = read(tag, scene, i, True)[1].astype("f")
                err = np.abs(luma(raw) - y)
                sq = np.mean(np.square(raw - truth), axis=2, dtype="f8")
                for name, sl in regions[scene].items():
                    for group, mask in [("edge", edges[sl]), ("interior", ~edges[sl])]:
                        entries.append(
                            dict(
                                scene=scene,
                                frame=i,
                                tag=tag,
                                region=name,
                                group=group,
                                pixels=int(mask.sum()),
                                total_ae=float(err[sl][mask].sum(dtype="f8")),
                                total_se=float(sq[sl][mask].sum()),
                            )
                        )
                x = 24 + j * 632
                label(d, (x, 100), titles[j], 24, [GOLD, WHITE, TEAL][j], bold=True)
                for k, (title, left, top) in enumerate(details):
                    v = 176 + 296 * (index + k)
                    block = err[top : top + 226, left : left + 608]
                    label(d, (x, v - 25), title, 20, GREY)
                    label(d, (x + 608, v - 25), f"{block.mean():.3f}", 20, WHITE, mono=True, right=True)
                    tile = Image.fromarray(np.clip(8.0 * block, 0, 255).astype("u1"))
                    panel.paste(tile, (x, v))
            index += len(details)
    label(
        d,
        (24, 1048),
        "Classroom   /   Christophe Seux   /   CC0       ·       Race Spaceship   /   Alessandro Chiffi   /   ONdata Studio   /   CC BY",
        17,
        GREY,
    )
    file = here / "detail.csv"
    if verify:
        assert [{k: str(v) for k, v in r.items()} for r in entries] == table(file)
    else:
        panel.save(here / "residuals.png")
        save(file, entries)
    for name in ("front", "window", "metal"):
        print(name)
        for tag in ["base64", "hold17", candidate]:
            rows = [r for r in entries if r["region"] == name and r["tag"] == tag]
            ae = []
            for g in ("edge", "interior"):
                selected = [r for r in rows if r["group"] == g]
                ae.append(sum(r["total_ae"] for r in selected) / sum(r["pixels"] for r in selected))
            print(tag, " ".join(f"{x:.4f}" for x in ae))


if __name__ == "__main__":
    with ZipFile(here / "exports.zip") as z:
        selected = z.read("raw.txt").decode().splitlines()[0]
    analyze(selected, "--verify" in sys.argv)
