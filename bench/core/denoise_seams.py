"""Measure the two real OIDN band joins at film resolution on R61 inputs.

Use display-code differences as a secondary diagnostic on dark backgrounds.
Spatial and luminance gates remain the official linear-frame tests.
"""

import csv
import re
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save, verify_execution
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from PIL import Image, ImageDraw
from product_linear import image, load
from product_metal import digest, seeds

SCENES = {"phone_dark": "手机", "perfume_glass": "香水", "speaker_light": "音箱"}
JOIN = re.compile(
    r"oidn region Band \{ width: 768, left: (\d+), right: (\d+), step: (\d+) \}"
)


def display(linear):
    v = np.maximum(linear, 0)
    v = v / (1 + v)
    return 255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def patch(arr, w, h):
    return Image.fromarray(np.rint(np.clip(arr, 0, 255)).astype("u1")).resize(
        (w, h), Image.Resampling.NEAREST
    )


def frames(d, scene, mode, group):
    data = []
    edges = set()
    for seed in group:
        folder = d / mode / f"{scene}_{seed}"
        log = (folder / "gpu.log").read_text()
        verify_execution(log, mode)
        rec = load(folder / "actual.json")
        assert (
            rec["file_sha256"] == digest(folder / "linear.f32")
            and rec["drift"] == 0
            and rec["seed"] == seed
        )
        data.append(image(folder / "linear.f32").astype(float))
        if mode != "full":
            e = JOIN.findall(log)
            assert len(e) == 4
            edges.update((int(a), 768 - int(b), int(step)) for a, b, step in e)
    assert len(edges) == int(mode != "full")
    return np.mean(data, 0), next(iter(edges), None)


def stats(full, test, edge):
    # A jump compares finite differences at exactly the join.
    # The 16-column strips include eight native columns per side.
    x = slice(edge - 8, edge + 8)
    baseline = full[:, x]
    delta = test[:, x] - baseline
    signed = display(test[:, x]) - display(baseline)
    err = np.abs(signed)
    jump = np.abs(signed[:, 8] - signed[:, 7])
    return {
        "x": edge,
        "strip_linear_pct": 100 * np.sqrt(np.sum(delta**2) / np.sum(baseline**2)),
        "strip_abs_codes_p99": np.quantile(err, 0.99),
        "strip_abs_codes_max": err.max(),
        "jump_abs_codes_p99": np.quantile(jump, 0.99),
        "jump_abs_codes_max": jump.max(),
        "pixels_over_2": int(np.count_nonzero(err.max(2) > 2)),
    }


def run(d):
    assert list(seeds) == [233, 9941, 365]
    board, _, text = canvas(1792, 1260)
    text(48, 60, "分区降噪    /    边界检查", 40, FG, True)
    text(1744, 60, "768 × 432    ·    OIDN    ·    Metal", 24, MINT, True, "rm")
    text(
        48,
        122,
        "每行选出双种子平均后接缝变化最大的像素位置。右侧为 64 × 64 局部，按最近邻放大。差图显示每通道的绝对码值差。",
        23,
        SOFT,
    )
    for x, label in [
        (302, "取样位置"),
        (676, "全图"),
        (935, "分区"),
        (1194, "差异 × 128"),
        (1535, "接缝变化，8 位码值"),
    ]:
        text(x, 190, label, 23, FG, True, "mm")
    strips = {}
    rows = []
    for i, (scene, title) in enumerate(SCENES.items()):
        y = 234 + 315 * i
        mode = "packed" if scene == "perfume_glass" else "pilot"
        pair = []
        for name, group in [("pair", seeds[:2]), ("holdout", seeds[2:])]:
            ref, _ = frames(d, scene, "full", group)
            for variant in ["packed"] if mode == "packed" else ["packed", "pilot"]:
                out, (left, right, step) = frames(d, scene, variant, group)
                for side, e in (("left", left), ("right", right)):
                    row = dict(
                        scene=scene,
                        variant=variant,
                        group=name,
                        side=side,
                        stride=step,
                        **stats(ref, out, e),
                    )
                    key = f"{scene}_{variant}_{name}_{side}_{e}"
                    strips[key] = np.stack(
                        (ref[:, e - 8 : e + 8], out[:, e - 8 : e + 8])
                    )
                    rows.append(row)
                    if variant == mode and name == "pair":
                        pair.append(row)
                if variant == mode and name == "pair":
                    full = display(ref)
                    selected = display(out)
                    joins = (left, right)
        diff = selected - full
        peak = max(pair, key=lambda r: r["jump_abs_codes_max"])
        edge = peak["x"]
        row = int(np.argmax(np.abs(diff[:, edge] - diff[:, edge - 1]).max(1)))
        start = max(0, min(row - 32, 432 - 64))
        region = np.s_[start : start + 64, edge - 32 : edge + 32]
        overview = Image.fromarray(np.rint(selected).astype("u1")).resize(
            (416, 234), Image.Resampling.LANCZOS
        )
        mark = ImageDraw.Draw(overview)
        f = 416 / 768
        for x in joins:
            mark.line([(x * f, 0), (x * f, 233)], fill=MINT, width=1)
        mark.rectangle(
            [
                (int((edge - 32) * f), int(start * f)),
                (int((edge + 32) * f), int((start + 64) * f)),
            ],
            outline=GOLD,
            width=2,
        )
        board.paste(overview, (94, y))
        for j, src in enumerate([full, selected, 128 * abs(diff)]):
            cx = 676 + 259 * j
            board.paste(patch(src[region], 234, 234), (cx - 117, y))
            text(cx, y - 8, "▼", 14, GOLD, False, "mm")
        text(
            94,
            y + 262,
            f"{title}    /    " + ("双预滤" if mode == "packed" else "选择性预滤"),
            21,
            FG,
            True,
        )
        text(
            1356,
            y + 45,
            f"两侧 P99 上限   {max(r['jump_abs_codes_p99'] for r in pair):.2f}",
            23,
            SOFT,
        )
        text(
            1356,
            y + 108,
            f"最大变化   {peak['jump_abs_codes_max']:.2f}",
            26,
            MINT,
            True,
        )
        text(1356, y + 169, f"位置   x = {edge}    y = {row}", 22, SOFT)
        text(1356, y + 225, f"降采样间隔   {peak['stride']} px", 21, SOFT)
    text(
        46,
        1217,
        "以相邻两列的颜色差计算接缝变化。两种方案使用同一显示变换，不舍入。正式画质验收仍按线性空间全图计算。",
        21,
        SOFT,
    )
    save(d / "seams.csv", rows)
    board.save(d / "seams.png")
    np.savez_compressed(d / "strips.npz", **strips)


def verify(d):
    with (
        (d / "seams.csv").open() as file,
        np.load(d / "strips.npz", allow_pickle=False) as data,
    ):
        rows = list(csv.DictReader(file))
        assert len(rows) == len(data) == 20
        checked = set()
        for row in rows:
            key = "_".join(row[k] for k in ("scene", "variant", "group", "side", "x"))
            full, test = data[key]
            assert test.shape == full.shape == (432, 16, 3)
            for field, value in stats(full, test, 8).items():
                if field != "x":
                    np.testing.assert_allclose(
                        value, float(row[field]), rtol=1e-8, atol=1e-10
                    )
            checked.add(key)
        assert checked == set(data)
    print("Verified all 20 pairs of 16-column strips.")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() / "round61"
    if sys.argv[2:] != ["verify"]:
        assert len(sys.argv) == 2
        run(root)
    verify(root)
