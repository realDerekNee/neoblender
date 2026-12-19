"""Read-only replay of surviving Studio receipts from superseded configurations.

These runs predate the matched physics audit. Never emit an equivalence
decision or speed ratio, even when a whole seed set happened to complete.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from product_metrics import audit, profile
from product_score import (
    Ref,
    base_path,
    best_baselines,
    controls,
    point,
    root,
    rows_of,
    studio,
    subjects,
)
from score import csvout, records, sheet

TITLES = {
    33: "96 spp 再判断，换种子",
    37: "OIDN Balanced 颜色降噪",
    38: "暗部 4 spp 和亮部 8 spp 早停",
    39: "矩形灯专用计算",
    40: "稳定透射区提前停止",
    42: "稳定透射区换种子",
    43: "暗部后滤换种子",
}
NAMES = dict(zip(subjects, ("手机", "香水", "音箱")))


def archive(number):
    title = TITLES[number]
    d = root / f"round{number}"
    seeds = json.loads((d / "recipe.json").read_text())["seeds"]
    assert controls == root / "round26" and len(set(seeds)) == 3
    audit(d)
    recovered = list(rows_of(d / "recoveries.csv"))
    groups = {r["group"] for r in rows_of(d / "leases.csv")}
    assert groups == {r["group"] for r in recovered} and recovered
    assert not any(int(r["recovery_timestamps_inside"]) for r in recovered)
    if number == 39:
        profile(d, raw_only=True)
    ref = json.loads((studio / "eq5/results.json").read_text())
    rows, strips, lines = [], [], []
    with TemporaryDirectory(dir=d) as temp:
        for scene in subjects:
            _, base = best_baselines(scene)
            photo = ref[scene]["nbref"]["png"]
            reference = Ref(photo)
            strip = []
            for seed in seeds:
                key = f"{scene}_shared{seed}"
                if key not in groups:
                    continue
                groups.remove(key)
                (r,) = records(d / (key + ".jsonl"))
                assert r["denoise"] and r["scene"] == scene
                x = point(scene, "prototype", f"shared{seed}", r, reference)
                rows.append(
                    dict(
                        x,
                        seed=seed,
                        classic_ms=base["classic"]["ms"],
                        **{
                            "cycles_" + k: base["cycles"][k]
                            for k in ("ms", "psnr", "ssim", "edge_db", "outliers")
                        },
                    )
                )
                lines.append(
                    f"| {NAMES[scene]} | {seed} | {x['ms']:.2f} | {x['trace_ms']:.2f} | "
                    f"{x['denoise_ms']:.2f} | {x['psnr']:.2f} | {x['ssim']:.6f} | "
                    f"{x['edge_db']:.2f} | {x['outliers']} |"
                )
                if strip:
                    continue
                tiles = [
                    (base_path(base[k]), f"{label}   ·   {base[k]['spp']} spp")
                    for k, label in (("cycles", "Cycles"), ("classic", "原路径"))
                ]
                tiles.extend(
                    [
                        (r["png"], f"旧原型   ·   种子 {seed}"),
                        (photo, "NeoBlender   ·   8192 spp"),
                    ]
                )
                for i, (source, label) in enumerate(tiles):
                    tile = Path(temp) / f"{scene}-{i}.png"
                    with Image.open(source) as im:
                        assert im.size == (1280, 720)
                        im.crop((384, 32, 896, 708)).save(tile)
                    strip.append((tile, f"{NAMES[scene]}   /   {label}"))
            if strip:
                strips.append(strip)
        assert groups == (
            {f"{s}_pass_{v}" for s in subjects for v in ("rect", "local")}
            if number == 39
            else set()
        )
        sheet(
            d / "compare.png",
            f"第 {number} 轮    /    {title}",
            strips,
            view="720p    /    原尺寸局部    /    历史观察，未按 R2 验收",
        )
    csvout(d / "speed.csv", rows)
    note = (
        "已覆盖原计划的全部种子。"
        if len(rows) == 9
        else "其余任务因验收标准和内核更新而停止。"
    )
    extra = ""
    if number == 39:
        extra = "\n[着色分项](shading.csv)对照了三景 8 spp 的两种选灯方式。未降噪的 8 位显示图逐像素相同。分项使用独立插桩，不能与成片计时相加。\n"
    md = f"""# 第 {number} 轮 · {title}

保留 {len(rows)}/9 张已完成的成片。{note}本轮使用旧版快照，未通过 R2 统一流程验证，所有时间仅供定位开销。第 26 轮历史对照的设置与当前物理档不同，不计算等质倍数。
{extra}
| 场景 | 种子 | 总耗时 ms | 追踪 ms | 降噪 ms | PSNR dB | SSIM | 细节 dB | 离群像素 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

时间为预热后的渲染调用，含上表未单列的其他开销。显示域以各引擎自己的 8192 spp 图为参考。离群指任一通道相差超过 24 个灰阶。每景按原计划顺序展示首个有回执的种子。

![局部并排](compare.png)

[逐图与历史对照](speed.csv) · [实验设置](recipe.json) · [计时锁](leases.csv) · [时间窗核对](recoveries.csv)
"""
    (d / "REPORT.md").write_text(md)
    print(number, len(rows), "frames", flush=True)


if __name__ == "__main__":
    for index in sys.argv[2:]:
        archive(int(index))
