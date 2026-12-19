"""Report and archive the unchanged Normal Map fixture and controlled ablations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from gates import assess
from normal_probe import CASES, ROOT, SEEDS
from PIL import Image, ImageDraw, ImageFont
from report import preview

LABELS = {
    "mapped": "原 Principled",
    "normal": "法线 XYZ 映射到发光颜色",
    "flat": "强度为零",
    "diffuse": "纯 Diffuse",
    "world": "只留环境光",
    "mapped-off": "原 Principled 关闭校正",
    "diffuse-off": "纯 Diffuse 关闭校正",
    "world-off": "只留环境光且关闭校正",
}


def load(name, after):
    d = ROOT / name
    ref = json.loads((d / "reference.json").read_text())
    assert ref["seeds"] == list(SEEDS) and ref["spp"] == 64
    images = {"cycles": np.stack([np.load(d / f"cycles{s}.npy", allow_pickle=False) for s in SEEDS])}
    metadata = {"cycles": ref}
    for tag, prefix in (("before", "before"), ("after", after)):
        run = json.loads((d / (prefix + ".json")).read_text())
        assert run["job"]["spp"] == 64 and run["result"]["device"] == "metal"
        assert run["result"]["seeds"] == [117 + 41 * i for i in range(len(SEEDS))]
        metadata[tag] = run["result"]
        planes = []
        for i in range(len(SEEDS)):
            data = np.fromfile(d / f"{prefix}-{i}.aov", dtype="<u4")
            assert tuple(data[:2]) == (128, 128) and data.size == 2 + 128 * 128 * 9
            planes.append(data[2 : 2 + 128 * 128 * 3].view("<f4").reshape(128, 128, 3))
        images[tag] = np.stack(planes)
    assert all(t.shape == (8, 128, 128, 3) and np.isfinite(t).all() for t in images.values())
    return images, metadata


def block(f):
    return f[:, 64:96, 64:96, 0].mean((1, 2))


def grid(x):
    return x.reshape(4, 32, 4, 32, 3).mean((1, 3))[:, :, 0]


def pass_count(ref, stack):
    # Diagnostic only. Hold the two reference seeds fixed across trials.
    return sum(assess(ref[0], ref[1], x)["passed"] for x in stack)


def diagram(out, images):
    a, b = images["cycles"][:2]
    target = (a + b) * 0.5
    old, new = images["before"][0], images["after"][0]
    im = Image.new("RGB", (1112, 739), "#111926")
    p = ImageDraw.Draw(im)

    def text(x, y, s, n=17, c="#e1ebfb", anchor="la"):
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
        p.text((x, y), s, fill=c, font=font, anchor=anchor)

    text(28, 21, "Normal Map     /     Diffuse shadow correction", 29)
    text(1084, 30, "128 × 128     /     64 spp     /     linear RGB", 16, "#b3c7dc", "ra")
    for i, (name, v) in enumerate(
        [("Cycles mean    42 + 83", target), ("Neo 117    before", old), ("Neo 117    after", new)]
    ):
        x = 34 + 356 * i
        text(x + 160, 84, name, 20, anchor="ma")
        im.paste(preview(v).resize((320, 320), Image.Resampling.LANCZOS), (x, 120))
        p.rectangle((x + 160, 280, x + 239, 359), outline="#ffd085", width=2)
        text(x + 160, 452, f"Red in marked tile    {grid(v)[2, 2]:.7f}", 17, anchor="ma")
    text(37, 506, "Regional red bias", 21)
    text(37, 547, "Each block is 32 × 32 pixels.", 17, "#b3c7dc")
    text(37, 576, "Deviation from the Cycles mean", 17, "#b3c7dc")
    text(37, 605, "Orange marks the original outlier.", 17, "#b3c7dc")
    text(37, 657, "Independent warning at ±6%", 17, "#ffd085")
    for i, v in enumerate((old, new)):
        pct = 100 * (grid(v) - grid(target)) / np.maximum(grid(target), 0.05 * target.mean())
        for (row, col), val in np.ndenumerate(pct):
            x, y = 390 + 356 * i + 80 * col, 500 + 50 * row
            highlight = (col, row) == (2, 2)
            p.rectangle(
                (x, y, x + 78, y + 48),
                fill="#492e28" if abs(val) > 6 else "#1d2a3b",
                outline="#ffd085" if highlight else "#283a50",
                width=2,
            )
            text(x + 39, y + 24, f"{val:+.3f}%", 15, "#ffd085" if highlight else "#ccdae9", "mm")
    im.save(out / "NormalMap.png")


def main(out, after="after"):
    archive, meta, rows = {}, {}, []
    for name in CASES:
        data, meta[name] = load(name, after)
        archive.update({name + "__" + k: v for k, v in data.items()})
        data = {k: v.astype(float) for k, v in data.items()}
        if name == "mapped":
            diagram(out, data)
        ref = data["cycles"]
        controls = pass_count(ref, ref[2:])
        for tag in ["before", "after"]:
            v = data[tag]
            C, N = block(ref), block(v)
            rows.append(
                dict(
                    case=name,
                    variant=tag,
                    red42=C[0],
                    red83=C[1],
                    red117=N[0],
                    red_pct=100 * (N[0] / C[:2].mean() - 1),
                    cycles_mean=C.mean(),
                    neo_mean=N.mean(),
                    red_eight_pct=100 * (N.mean() / C.mean() - 1),
                    cycles_sd=C.std(ddof=1),
                    neo_sd=N.std(ddof=1),
                    neo_pass_count=pass_count(ref, v),
                    cycles_control_count=controls,
                    image_sd_ratio=np.sqrt(v.var(0, ddof=1).mean() / ref.var(0, ddof=1).mean()),
                    mean_image_rmse=np.sqrt(((v.mean(0) - ref.mean(0)) ** 2).mean()),
                    **assess(ref[0], ref[1], v[0]),
                )
            )
    for tag in ("before", "after"):
        assert len({r[tag]["binary_sha256"] for r in meta.values()}) == 1
    failed = "、".join(LABELS[r["case"]] for r in rows[1::2] if not r["passed"]) or "无"
    np.savez_compressed(out / "normal-linear.npz", **archive)
    (out / "normal-runs.json").write_text(json.dumps(meta, indent=2))
    with (out / "normal-measures.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    m, n = rows[:2]
    off = next(v for v in rows if v["case"] == "mapped-off" and v["variant"] == "after")
    effect = 100 * (off["cycles_mean"] / n["cycles_mean"] - 1)
    lines = [
        "# Normal Map 红通道偏差复查",
        "",
        f"原 128 × 128 画面中，从左上角起算的 x、y 都在 64 至 95 的方块超线。该块红通道偏差从 {m['red_pct']:+.4f}% 变为 {n['red_pct']:+.4f}%。整图最差分块移至第 {n['tile_y'] + 1} 行第 {n['tile_x'] + 1} 列的 {n['tile_channel']} 通道，偏差 {n['signed_tile_pct']:+.4f}%。",
        "",
        "![同一场景的校正前后及分块误差](NormalMap.png)",
        "",
        f"只关闭 Cycles 材质的 Bump Map Correction，8 个种子的该块平均红通道从 {n['cycles_mean']:.8f} 升至 {off['cycles_mean']:.8f}，增加 {effect:.4f}%。原先 Metal 将扰动后的漫反射法线直接用于球面照明，缺少 Cycles 在掠射方向施加的遮蔽。保留未扰动平滑法线，按 Cycles 的半球条件和 Smith GGX 可见度修正漫反射贡献，保留采样概率。开关关闭时仍检查半球。实现参照本机 Cycles 的 kernel/closure/bsdf.h 和 kernel/svm/tex_coord.h。",
        "",
        "原材质、相机、灯光和分辨率不变。下表在 64 spp 分别用两个 Cycles 参考和一个 Metal 输出计算双侧误差与能量主判据。另用各 8 个种子检查同一位置是否持续偏亮，额外种子没有参与准入计分。",
        "",
        "|对照|原红块偏差，修正前|修正后|8 种子前|8 种子后|双侧最大误差比，修正后|主判据|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for a, b in zip(rows[::2], rows[1::2]):
        lines.append(
            f"|{LABELS[a['case']]}|{a['red_pct']:+.4f}%|{b['red_pct']:+.4f}%|{a['red_eight_pct']:+.4f}%|{b['red_eight_pct']:+.4f}%|{b['ratio']:.5f}|{'通过' if b['passed'] else '未过'}|"
        )
    lines += [
        "",
        f"法线编码为 0.5 × XYZ + 0.5，接入发光颜色以隔离材质照明。该输出和零强度对照均无超过 6% 的分块。修正后仍未过主判据的对照为 {failed}。这些额外消融只用于归因，不计入原 89 项。",
        "",
        "## 换种子后的稳定性",
        "",
        "固定 Cycles 42 和 83，分别把 8 张修正后的 Neo 输出和另 6 张 Cycles 输出作为待测图。表中统计同时通过两侧 RMSE 和均值条件的次数。正式结果仍只取 Neo 117。波动比取每个像素与通道在 8 张图上的样本方差，全图平均后开方，再用 Neo 除以 Cycles。均值图 RMSE 比较两组各自的 8 张平均图，仍含有限样本噪声。",
        "",
        "|对照|Neo 通过次数|Cycles 自测通过次数|波动比|均值图 RMSE|",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows[1::2]:
        lines.append(
            f"|{LABELS[row['case']]}|{row['neo_pass_count']} / 8|{row['cycles_control_count']} / 6|"
            f"{row['image_sd_ratio']:.4f}|{row['mean_image_rmse']:.6f}|"
        )
    lines += [
        "",
        "Cycles 种子为 42、83、149、211、307、433、547、641。Metal 种子为 117、158、199、240、281、322、363、404。每一项使用相同相机和采样预算。关闭降噪和自适应。",
        "",
        "[指标及样本标准差](normal-measures.csv) · [种子和构建](normal-runs.json) · [192 张线性浮点图](normal-linear.npz) · [R3 原始图重判](r3-recheck.csv)",
    ]
    (out / "NORMAL_MAP.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--after", default="after", choices=("after", "switch"))
    args = parser.parse_args()
    main(args.output, args.after)
