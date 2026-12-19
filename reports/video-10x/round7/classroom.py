"""Compare area estimates to path separation at the three fixed poses only."""

import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from gate7 import here7 as p, native, table, save
from score7 import assess6
from review7 import encoder
from review6 import board
from detail6 import regions

scene = "classroom"
cards = [
    (
        "clip",
        "单次镜面  /  覆盖率",
        [("slim21", "6 × 6 网格"), ("cut21", "平面三角形裁剪"), ("tangent21", "局部切平面近似")],
    ),
    (
        "classroom",
        "反射终点  /  材质",
        [("base64", "原版   ·   64 spp"), ("layers21", "三组光路"), ("suffix21", "三组光路 + 材质响应")],
    ),
]


def evaluate(verify):
    stats = []
    movie = None if verify else encoder(p / "classroom.mp4")
    try:
        with ZipFile(p / "native.zip") as z:
            for i in sorted(assess6.cases[scene]):
                truth = assess6.read("truth", scene, i)[0]
                y = assess6.luma(truth.astype("f"))
                edge = maximum_filter(y, 3) - minimum_filter(y, 3) >= 24
                images = {"base64": native("base64", scene, i)}
                for row in table(p / "experiments.csv"):
                    if row["scene"] != scene:
                        continue
                    tag = row["tag"]
                    trial, _ = assess6.trial(tag, scene, i)
                    images[tag] = assess6.photo(z.read(tag + "/" + Path(trial["name"]).stem + ".png"))
                for tag, image in images.items():
                    err = abs(assess6.luma(image.astype("f")) - y)
                    mse = np.square(image.astype("f") - truth).mean(axis=2, dtype="f8")
                    for name, sl in regions[scene].items():
                        for group, mask in (("edge", edge[sl]), ("interior", ~edge[sl])):
                            stats.append(
                                dict(
                                    frame=i,
                                    tag=tag,
                                    region=name,
                                    group=group,
                                    pixels=int(mask.sum()),
                                    ae=err[sl][mask].sum(dtype="f8"),
                                    se=mse[sl][mask].sum(),
                                )
                            )
                if movie:
                    for key, stage, options in cards:
                        card = board(scene, i, [(title, images[t]) for t, title in options], stage, truth)
                        if i == 103:
                            card.save(p / f"{key}-F103.png")
                        payload = card.tobytes()
                        for _ in range(40):
                            movie.stdin.write(payload)
    finally:
        if movie:
            movie.stdin.close()
            assert movie.wait() == 0
    file = p / "contours.csv"
    if verify:
        assert [{k: str(v) for k, v in row.items()} for row in stats] == table(file)
    else:
        save(file, stats)
    for tag in images:
        print(tag, end=" ")
        for region in ("front", "window"):
            for group in ("edge", "interior"):
                pool = [
                    v for v in stats if v["region"] == region and v["group"] == group and v["tag"] == tag
                ]
                print(round(sum(x["ae"] for x in pool) / sum(x["pixels"] for x in pool), 5), end=" ")
        print()


if __name__ == "__main__":
    evaluate("--verify" in sys.argv)
