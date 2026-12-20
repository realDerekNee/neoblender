"""Compare observed first frames on one independent fixed Cycles reference.

Eligibility is the same five-direction comparison as the initial campaign.
The 8192-cap target is always separate from the optional lower-cap comparisons.
"""

import json
import math
import sys
from pathlib import Path

from glass_report import base, candidate, configs, size
from glass_score import evaluate, fixed_film
from glass_sheets import compose, gold, ink, muted, openpng, teal
from run import out
from score import csvfile, load

criteria = ("psnr", "ssim", "edge", "subject", "receiver")
tiers = (8192, 6144, 4608, 3072, 2304, 1536, 768)


def inputs(name, w):
    hd = w == 1920
    path = base / str(w) / name
    cy = path / "cycles"
    ref = fixed_film(cy)
    if ref is None:
        return
    full = ref.name == "full.png"
    bands = False
    if not full:
        combined = json.loads((cy / "combine.json").read_text())
        assert (combined["spp"], combined["scene"], combined["w"]) == (8192, name, w)
        bands = combined.get("stage") == "stitch"
        if bands:
            assert combined["bands"] == 8
    length = 8192 if full or bands else 1024
    for i in range(1 if full else 8):
        file = "full.json" if full else f"part{i}.json"
        if bands:
            file = f"band{i}.json"
        meta = json.loads((cy / file).read_text())
        if bands:
            assert meta["stage"] == f"band{i}" and (meta["y0"], meta["y1"]) == (
                w * 9 * (7 - i) // 128,
                w * 9 * (8 - i) // 128,
            )
        assert (meta["scene"], meta["w"], meta["h"], meta["device"]) == (name, w, w * 9 // 16, "metal")
        assert (meta["seed"], meta["spp"], meta["offset"], meta["count"]) == (
            117,
            8192,
            0 if bands else i * length,
            length,
        )
        assert not meta["threshold"] and not meta["denoise"]
    yield "reference", ref, 117, 8192, "", ref.name
    for limit in tiers:
        tag = ("adaptive" if hd else "adaptive42") if limit == 8192 else f"tier{limit}"
        file = cy / (tag + ".json")
        if not file.exists():
            continue
        v = json.loads(file.read_text())
        assert v["seed"] == 42 and abs(v["threshold"] - 0.010) < 1e-6 and v["denoise"]
        assert (v["spp"], v["count"], v["w"], v["device"]) == (limit, limit, w, "metal")
        assert all(v[k] == meta[k] for k in ("scene", "h", "glossy", "clamp", "look", "exposure", "version"))
        assert v["offset"] == 0 and not v["persistent_warmup"]
        tile = 768 if hd and name in ("ring", "whisky", "water") else None
        if hd and name == "whisky" and limit == 768:
            tile = 256
        if hd and name == "whisky" and limit == 8192:
            raise ValueError("No successful whole-frame Cycles adaptive 8192 for whisky")
        if hd and name == "water" and limit == 8192:
            tile = 384
        if hd and name == "ring" and limit in (4608, 6144):
            tile = 256
        assert v.get("auto_tile") == tile
        yield "cycles", file.with_suffix(".png"), 42, limit, v["ms"], tag
    if not hd and (cy / "adaptive.json").exists():
        v = json.loads((cy / "adaptive.json").read_text())
        assert v["seed"] == 117
        yield "shared", cy / "adaptive.png", 117, 8192, v["ms"], "adaptive"
    trial = candidate(name, w)
    tol = configs[name][1]
    pairs = [("registered", trial, tol)]
    if name == "ring":
        pairs.append(("followup", f"studio.t-p5-3072-6-42-{1 if hd else 2}", 6))
    for setting, tag, tol in pairs:
        for key, kind in [(tag, setting), (f"original-fdc-3072-{tol}-42-1", "original-" + setting)]:
            info = path / key / "results.json"
            if not info.exists():
                continue
            (v,) = json.loads(info.read_text())
            assert v["device"] == "metal" and (v["w"], v["seed"], v["spp"], v["denoise"]) == (
                w,
                42,
                3072,
                True,
            )
            yield kind, Path(v["png"]), 42, 3072, v["first_ms"], key


def rate(name, w):
    entries = list(inputs(name, w))
    if not entries:
        return []
    _, ref, *_ = entries[0]
    target = load(ref)
    rows = []
    for role, path, seed, cap, ms, tag in entries[1:]:
        values = evaluate(name, w, target, load(path))
        rows.append(
            {
                "scene": name,
                "w": w,
                "role": role,
                "tag": tag,
                "seed": seed,
                "cap": cap,
                "first_ms": round(ms, 3),
                "ref": str(ref.relative_to(out)),
                "png": str(path.relative_to(out)),
                **values,
            }
        )
    return rows


def comparison(rows):
    for item in rows:
        if not all(math.isfinite(item[k]) for k in criteria) or not 0 < item["first_ms"] < math.inf:
            raise ValueError("Invalid measurement")
    for a in rows:
        if a["role"] not in ("registered", "followup"):
            continue
        targets = [v for v in rows if v["role"] == "cycles"]
        for c in targets:
            diff = {k: round(a[k] - c[k], 7) for k in criteria}
            misses = [k for k, v in diff.items() if v < 0]
            # Both runners must meet every component of the actual target.
            # Include faster Cycles entries when those also beat that target.
            fastest = min(v["first_ms"] for v in targets if all(v[k] >= c[k] for k in criteria))
            ratio = round(fastest / a["first_ms"], 3)
            yield {
                "scene": a["scene"],
                "w": a["w"],
                "role": a["role"],
                "tag": a["tag"],
                "cycles_cap": c["cap"],
                "cycles_ms": c["first_ms"],
                "fastest_eligible_ms": fastest,
                "neo_ms": a["first_ms"],
                "cycles_psnr": c["psnr"],
                "neo_psnr": a["psnr"],
                **{"delta_" + k: v for k, v in diff.items()},
                "misses": " ".join(misses),
                "ratio_if_qualified": ratio if not misses else "",
                "time_only": round(c["first_ms"] / a["first_ms"], 3),
            }


def panel(rows, level=8192):
    if not rows:
        return
    n, w = rows[0]["scene"], rows[0]["w"]
    pick = "followup" if n == "ring" else "registered"
    data = {r["role"]: r for r in rows if r["role"] != "cycles" or r["cap"] == level}
    keys = ("cycles", "original-" + pick, pick)
    if not all(k in data for k in keys):
        return
    frames = [(ink, "Cycles   /   固定 8192", "参考种子 117", openpng(out / rows[0]["ref"]), {})]
    for k, label, color in zip(keys, ("Cycles 自适应", "原路径", "候选"), (gold, muted, teal)):
        r = data[k]
        caption = f"{r['first_ms'] / 1000:.3f} s    ·    {r['psnr']:.2f} dB"
        frames.append((color, label + f"   /   ≤ {r['cap']}", caption, openpng(out / r["png"]), r))
    compose(n, w, f"equal-{level}", frames, False)


def main():
    all_rows = []
    calcs = []
    for hd in (False, True):
        for n in configs:
            w = 1920 if hd else size(n)[0]
            if sys.argv[1:] and f"{w}/{n}" not in sys.argv[1:]:
                continue
            rows = rate(n, w)
            if not rows:
                continue
            checks = list(comparison(rows))
            dest = base / str(w) / n
            csvfile(dest / "quality.csv", rows)
            csvfile(dest / "qualification.csv", checks)
            all_rows.extend(rows)
            calcs.extend(checks)
            panel(rows)
            for q in checks:
                if q["role"] == ("followup" if n == "ring" else "registered"):
                    print(
                        n,
                        w,
                        q["cycles_cap"],
                        q["cycles_psnr"],
                        q["neo_psnr"],
                        q["misses"],
                        q["ratio_if_qualified"],
                        flush=True,
                    )
                    if q["cycles_cap"] != 8192 and not q["misses"]:
                        panel(rows, q["cycles_cap"])
    if not sys.argv[1:]:
        csvfile(base / "quality.csv", all_rows)
        csvfile(base / "qualification.csv", calcs)


if __name__ == "__main__":
    main()
