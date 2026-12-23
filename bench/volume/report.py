"""Generate side-by-side, full-scale crops and the corresponding CSVs from finished runs."""

import csv
import statistics
import sys
from pathlib import Path

import numpy as np

from confirm import settings, seeds
from gate import choose
from score import root, score, metrics, pixels
from sheets import board

labels = dict(zip(settings, ("聚光灯", "面光雾", "舞台烟", "浑浊介质", "窗格")))


def save(out, name, rows):
    with (out / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(out, names, tags, label, ref, spp, cytag, counts=(16, 64)):
    data = list(score(names, tags, ref, spp))
    save(out, label, data)
    gate = []
    for scene in names:
        rows = [r for r in data if r["scene"] == scene]
        for count in counts:
            spec = next(r for r in rows if r["tag"] == cytag and r["spp"] == count)
            best = choose(rows, spec, [tag for tag in tags if not tag.startswith("cy")])
            rec = dict(
                scene=scene,
                gate=count,
                cy_ms=spec["warm"],
                nb=best["tag"] if best else "",
                samples=best["spp"] if best else "",
                nb_ms=best["warm"] if best else "",
                ratio=round(spec["warm"] / best["warm"], 2) if best else "",
            )
            gate.append(rec)
            print(rec)
    save(out, label + "-gate", gate)


def film(out):
    names = ["phone", "perfume", "stage"]
    compare(out, names, ["cut", "cutnn", "cutad", "cycut"], "film", "cycutref", 512, "cycut")
    for name in names:
        a = pixels(Path("target/film") / name / "035.png")
        b = pixels(root / "cut" / f"{name}_64spp.png")
        print(name, "film rerender", metrics(a, b))
        assert np.abs(a - b).max() < 0.005
    board(
        out / "film.png",
        "成片抽帧    /    1280 × 720",
        "第 36 帧    ·    原尺寸    ·    左列取自剪辑母版编码前的图像序列    ·    右列为同一场景 Cycles 512 spp 原始图",
        ["NeoBlender + OIDN 64 spp", "Cycles 512 spp"],
        [
            (
                label,
                [
                    (Path("target/film") / n / "035.png", "成片"),
                    (root / "cycutref" / f"{n}_512spp.png", "参考"),
                ],
            )
            for n, label in zip(names, ["暗场手机", "薄雾香水", "音箱亮相"])
        ],
    )


def confirm(out):
    rows = list(score(list(settings), [f"confirm{s}" for s in seeds] + ["cy1"]))
    save(out, "seeds", rows)
    tiles = []
    for n, label in labels.items():
        nb = [r for r in rows if r["scene"] == n and r["tag"] != "cy1"]
        assert len(nb) == len(seeds)
        cy = next(r for r in rows if r["scene"] == n and r["tag"] == "cy1" and r["spp"] == 64)
        print(
            n,
            "pass",
            sum(all(r[k] >= cy[k] for k in ["psnr", "ssim", "detail"]) for r in nb),
            "median",
            statistics.median(r["warm"] for r in nb),
            "ratio",
            cy["warm"] / statistics.median(r["warm"] for r in nb),
            [round(min(r[k] for r in nb) - cy[k], 6) for k in ["psnr", "ssim", "detail"]],
        )
        tiles.append(
            (
                label,
                [
                    (root / "confirm365" / f"{n}_{settings[n][0]}spp.png", f"{settings[n][0]} spp 上限"),
                    (root / "cy1" / f"{n}_64spp.png", "64 spp"),
                    (root / "cyhi" / f"{n}_4096spp.png", "4096 spp"),
                ],
            )
        )
    board(
        out / "confirm.png",
        "04    /    未参与选档的种子",
        "固定展示种子 365    ·    左列和中列均开启 OIDN    ·    共同对照右列    ·    完整三组测量见 seeds.csv",
        ["NeoBlender", "Cycles", "Cycles 参考"],
        tiles,
    )


def multiple(out):
    compare(
        out, labels, ["multi", "multiraw", "multihigh", "cymulti"], "multiple", "cyb2", 1024, "cymulti", (64,)
    )
    tiles = []
    for n, label in labels.items():
        tiles.append(
            (
                label,
                [
                    (root / "cyb0" / f"{n}_1024spp.png", "0 次 / 1024 spp"),
                    (root / "multi" / f"{n}_256spp.png", "2 次 / 256 spp"),
                    (root / "cymulti" / f"{n}_64spp.png", "2 次 / 64 spp"),
                    (root / "cyb2" / f"{n}_1024spp.png", "2 次 / 1024 spp"),
                ],
            )
        )
    board(
        out / "multiple.png",
        "05    /    增加两次体积反弹",
        "左列展示原本会少掉多少间接光    ·    中间两列使用 OIDN    ·    三列数值都对照右列    ·    384 × 216",
        ["Cycles 直接散射", "NeoBlender", "Cycles", "Cycles 参考"],
        tiles,
    )
    save(out, "sensitivity", list(score(labels, ["cyb0", "confirm365"], "cyb2", 1024)))


def outside(out):
    save(
        out,
        "outside-seeds",
        list(score(["outside"], [f"outside{s}" for s in seeds] + ["cyoutside"], "cyoutsidehi", 2048)),
    )
    board(
        out / "outside-seeds.png",
        "瓶外条灯    /    三个新种子",
        "384 spp 加 OIDN    ·    每列独立种子    ·    右列为 Cycles 两次反弹未降噪参考",
        ["种子 365", "种子 2027", "种子 7919", "Cycles 参考"],
        [
            (
                "浑浊介质",
                [(root / f"outside{seed}" / "outside_384spp.png", "384 spp") for seed in seeds]
                + [(root / "cyoutsidehi" / "outside_2048spp.png", "2048 spp")],
            )
        ],
    )
    compare(out, ["outside"], ["external2", "cyoutside"], "outside", "cyoutsidehi", 2048, "cyoutside", (64,))
    save(
        out,
        "exterior",
        list(score(["outside"], ["external0", "external2", "cyoutside"], "cyoutsidehi", 2048)),
    )
    board(
        out / "outside.png",
        "06    /    瓶外布光",
        "无内置灯板    ·    前两列同为 256 spp 与 OIDN    ·    右列为两次体积反弹的 Cycles 参考",
        ["NeoBlender 直接散射", "NeoBlender 两次反弹", "Cycles 两次反弹", "Cycles 参考"],
        [
            (
                "外部条灯",
                [
                    (root / tag / f"outside_{count}spp.png", f"{count} spp")
                    for tag, count in [
                        ("external0", 256),
                        ("external2", 256),
                        ("cyoutside", 64),
                        ("cyoutsidehi", 2048),
                    ]
                ],
            )
        ],
    )


def recheck(out):
    compare(out, labels, ["recheck", "cy1"], "recheck", "cyhi", 4096, "cy1", (64,))
    compare(
        out, ["phone", "perfume", "stage"], ["recut", "recutad", "cycut"], "recut", "cycutref", 512, "cycut"
    )
    for n in labels:
        f = f"{n}_{settings[n][0]}spp.png"
        print(n, metrics(pixels(root / "recheck" / f), pixels(root / "confirm365" / f)))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    for job in sys.argv[2:]:
        {"confirm": confirm, "film": film, "multiple": multiple, "recheck": recheck, "outside": outside}[job](
            dest
        )
