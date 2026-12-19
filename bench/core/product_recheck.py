"""Confirm a frozen per-image rule across seeds. No variance map or image is shared between runs."""

import json
import sys

from product_refine import trial
from product_score import compare, root, rows_of
from products import scenes
from score import csvout


def main():
    action, stage, version, fixed, roi, pilot, mid, cap, raw_seeds = sys.argv[2:11]
    surround = int(sys.argv[11]) if len(sys.argv) > 11 else 0
    early_span = int(sys.argv[12]) if len(sys.argv) > 12 else 0
    assert early_span in (0, 1)
    glass = sys.argv[13] if len(sys.argv) > 13 else "default"
    color = sys.argv[14] if len(sys.argv) > 14 else "default"
    dim = int(sys.argv[15]) if len(sys.argv) > 15 else 0
    rect = int(sys.argv[16]) if len(sys.argv) > 16 else 0
    stable = int(sys.argv[17]) if len(sys.argv) > 17 else 0
    dark = int(sys.argv[18]) if len(sys.argv) > 18 else 0
    opaque_mid = int(sys.argv[19]) if len(sys.argv) > 19 else 0
    assert opaque_mid == 0 or (int(pilot) < opaque_mid < int(mid) and opaque_mid >= 16 and opaque_mid % 4 == 0)
    assert dark in (0, 1)
    assert stable in (0, 1, 2, 3)
    assert rect in (0, 1, 2)
    assert dim == 0 or (dim == 4 and surround == 8 and int(pilot) > 8)
    assert glass in ("default", "albedo")
    assert color == "default" or (version == "v37" and color == "balanced")
    d = root / stage
    d.mkdir(exist_ok=True)
    seeds = [int(v) for v in raw_seeds.split(",")]
    assert len(set(seeds)) == len(seeds) == 3
    shot = {
        "binary": version,
        "fixed": int(fixed),
        "stride": int(roi),
        "pilot": int(pilot),
        "mid": int(mid),
        "cap": int(cap),
        "seeds": seeds,
    }
    if surround:
        shot["surround"] = surround
    if early_span:
        shot["early_span"] = early_span
    if glass != "default":
        shot["glass"] = glass
    if color != "default":
        shot["color"] = color
    if opaque_mid:
        shot["opaque_mid"] = opaque_mid
    if dark:
        shot["dark"] = dark
    if stable:
        shot["stable"] = stable
    if rect:
        shot["rect"] = rect
    if dim:
        shot["dim"] = dim
    file = d / "recipe.json"
    if file.exists():
        assert json.loads(file.read_text()) == shot
    else:
        file.write_text(json.dumps(shot, indent=2) + "\n")
    if action == "run":
        for seed in seeds:
            for scene in scenes:
                trial(
                    stage,
                    version,
                    scene,
                    f"shared{seed}",
                    int(pilot),
                    int(mid),
                    int(cap),
                    int(roi),
                    int(fixed),
                    seed=seed,
                    NB_CORE_SURROUND=surround,
                    NB_CORE_EARLY_SPAN=early_span,
                    NB_CORE_GLASS_AUX=glass,
                    NB_BENCH_FILTER=color,
                    NB_CORE_DIM=dim,
                    NB_CORE_RECT=rect,
                    NB_CORE_STABLE=stable,
                    NB_CORE_DARK=dark,
                    NB_CORE_OPAQUE_REFINE=opaque_mid,
                )
    elif action == "score":
        rows = []
        title = " → ".join(n for n in [str(surround), pilot, mid, cap] if n != "0")
        if dim:
            title = f"{dim} → {title}"
        if stable == 3:
            title = f"不透明 {dim} → {surround} → {pilot} → {opaque_mid or mid} → {cap}    透射 2 → {pilot} → {mid} → {cap}"
        elif opaque_mid:
            title = f"不透明中段 {opaque_mid}    透射中段 {mid}    上限 {cap}"
        for seed in reversed(seeds):
            compare(
                stage,
                {s: [f"shared{seed}"] for s in scenes},
                f"统一 {title} spp   /   种子 {seed}",
            )
            rows.extend(
                dict(v, seed=seed) for v in rows_of(d / "speed.csv") if v["engine"] == "prototype"
            )
        rows.sort(key=lambda r: seeds.index(r["seed"]))
        csvout(d / "shared.csv", rows)
        csvout(
            d / "measurements.csv",
            [
                {k: v for k, v in r.items() if k not in ("vs_classic", "vs_cycles", "seed")}
                for r in rows
            ],
        )
    else:
        raise SystemExit("expected run or score")


if __name__ == "__main__":
    main()
