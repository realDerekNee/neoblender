"""Measure the effect of a single OIDN prefilter on full-frame glass, isolated from opaque changes."""

import json
import re

import numpy as np
from PIL import Image
from product_metrics import clean
from product_score import Ref, best_baselines, legacy_gate, point, root, studio
from score import csvout, pixels, records, sheet

scene = "perfume_glass"
seeds = (365, 2027, 7919)
dest = root / "round36"
_, controls = best_baselines(scene)
target = controls["cycles"]
data = json.loads((studio / "eq5/results.json").read_text())[scene]
ref = Ref(data["nbref"]["png"])
x = ref.x
weights = (x.mean(-1) * 255)
masks = {"dark": weights < 20, "midtone": (weights >= 20) & (weights < 235), "bright": weights >= 235}
rows, tiles = [], []
for seed in seeds:
    label = f"{scene}_shared{seed}"
    shots = []
    for stage in (34, 36):
        base = root / f"round{stage}" / label
        (entry,) = records(base.with_suffix(".jsonl"))
        log = clean(base.with_suffix(".log"))
        assert entry["scene"] == scene and entry["spp"] == 160 and entry["denoise"]
        assert log.count("network 448x720") == 4
        assert log.count("trans true") >= 4
        counts = re.findall(r"nb: active (\d+)/921600 after (\d+)", log)
        assert len(counts) == 8 and [int(t) for live, t in counts] == [12, 80] * 4
        if stage == 34:
            baseline = counts
        else:
            assert baseline == counts
            assert log.count("prefilter albedo=true normal=false") == 4
        row = point(scene, "prototype", label, entry, ref)
        err = (pixels(entry["png"]) - x) * 255
        row.update(
            seed=seed,
            stage=stage,
            passed=legacy_gate(row, target),
            after_12=int(counts[-2][0]),
            after_80=int(counts[-1][0]),
            **{k + "_rms": round(float(np.sqrt((err[m] ** 2).mean())), 4) for k, m in masks.items()},
        )
        rows.append(row)
        title = "双预滤" if stage == 34 else "仅预滤反照率"
        shots.append((entry["png"], f"{title}    {row['denoise_ms']:.2f} ms    ·    {row['psnr']:.2f} dB"))
    shots.append((data["nbref"]["png"], f"原始参考    8192 spp    /    测试种子 {seed}"))
    line = []
    for j, (file, desc) in enumerate(shots):
        path = dest / f"glass_{seed}_{j}.png"
        with Image.open(file) as im:
            im.crop((432, 40, 848, 716)).save(path)
        line.append((path, desc))
    tiles.append(line)
csvout(dest / "glass.csv", rows)
sheet(dest / "glass.png", "香水    /    OIDN 辅助通道对照    /    仅列降噪耗时", tiles, view="720p    1:1    同一采样分布")
