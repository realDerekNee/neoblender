"""Full-frame contact sheet. No crops or adjustments. Scores use the original images."""

import json
import sys

from PIL import Image
from product_score import base_path, best_baselines, root, rows_of, studio, subjects
from score import records, sheet


def overview(stage):
    d = root / stage
    data = json.loads((studio / "eq5" / "results.json").read_text())
    best = {r["scene"]: r for r in rows_of(d / "speed.csv") if r["engine"] == "prototype"}
    rows = []
    for s in subjects:
        new = best[s]
        _, old = best_baselines(s)
        cyc, classic = old["cycles"], old["classic"]
        renders = records(d / (s + "_" + new["setting"] + ".jsonl"))
        winner = next(x["png"] for x in renders if x["spp"] == int(new["spp"]))
        status = "" if new["passed"] == "True" else "  未过线"
        files = [
            (base_path(classic), f"原路径   ·   {float(classic['ms']):.0f} ms"),
            (winner, f"新内核   ·   {float(new['ms']):.0f} ms{status}"),
            (data[s]["nbref"]["png"], "NeoBlender   ·   8192 spp 参考"),
            (base_path(cyc), f"Cycles   ·   {float(cyc['ms']):.0f} ms"),
            (data[s]["ref"]["png"], "Cycles   ·   8192 spp 参考"),
        ]
        row = []
        for j, (file, label) in enumerate(files):
            thumb = d / f"frame_{s}_{j}.png"
            with Image.open(file) as im:
                assert im.size == (1280, 720)
                im.convert("RGB").resize((496, 279), Image.Resampling.LANCZOS).save(thumb)
            row.append((thumb, label))
        rows.append(row)
    default = "三款产品完整画幅   /   逐场景选最快达标档"
    if (d / "recipe.json").exists():
        recipe = json.loads((d / "recipe.json").read_text())
        steps = " → ".join(str(recipe[k]) for k in ("dim", "surround", "pilot", "mid", "cap") if recipe.get(k))
        seed = recipe["seeds"][0]
        assert all(r["setting"] == f"shared{seed}" for r in best.values())
        default = f"三款产品完整画幅   /   统一 {steps} spp   /   种子 {seed}"
        if recipe.get("stable") == 3 or recipe.get("opaque_mid"):
            default = f"三款产品完整画幅   /   中段不透明 {recipe.get('opaque_mid', recipe['mid'])} spp   /   透射 {recipe['mid']} spp   /   种子 {seed}"
    sheet(
        d / "overview.png",
        {
            "round21": "三款产品完整画幅   /   统一 12 → 144 spp   /   新种子 365",
            "round19": "三款产品完整画幅   /   统一 12 → 144 spp",
            "round20": "三款产品完整画幅   /   按场景设置预算",
        }.get(stage, default),
        rows,
        view="原图 1280 × 720   /   热运行   /   两款引擎分别对照自身参考图",
    )


if __name__ == "__main__":
    overview(sys.argv[2])
