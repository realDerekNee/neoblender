"""Use two already-rendered R14 references separately, never salvage a failed ticket."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, canvas, read
from PIL import Image
from trace_panels164 import resized
from trace_score161 import dump, load, pm, q, save


def run(root):
    d = root / "round164"
    r = root.parent / "integrated/r14/huge/junk"
    manifest = load(r / "timed.json")
    p = load(d / "batch.json")
    assert (
        manifest["source"]["sha256"] == p["sha"]
        and manifest["source"]["size"] == p["bytes"]
    )
    assert manifest["clean"] and (r / "end.json").is_file()
    assert load(d / "ticket2/rejected.json")["eligible"] is False
    old = load(root.parent / "integrated/r13/huge/junk/cycles/result.json")["result"]
    docs = {}
    files = {}
    for folder, ids in (("cycles", [(32, 17431)]), ("ref", [(256, 233), (256, 9941)])):
        info = load(r / folder / "request.json")
        assert info["owner"] == manifest["owner"] and info["head"] == manifest["head"]
        assert info["exclusive_preflight"]
        res = load(r / folder / "result.json")["result"]
        assert res["transport"] == old["transport"] and res["version"] == old["version"]
        assert [(x["spp"], x["seed"]) for x in res["rows"]] == ids
        for v in res["rows"]:
            s = v["seed"]
            f = r / folder / f"{v['spp']}-{s}.rgb"
            assert pm.digest(f) == v["rgb_sha256"]
            files[s] = f
        docs[folder] = pm.digest(r / folder / "result.json")
    assert len({pm.digest(p) for p in files.values()}) == 3
    dump(
        d / "r14.json",
        {
            "eligible": False,
            "purpose": "image diagnosis only",
            "head": manifest["head"],
            "owner": manifest["owner"],
            "source": p["sha"],
            "transport": old["transport"],
            "files": {str(f): pm.digest(f) for f in files.values()},
            "receipts": docs,
        },
    )
    shape = (1080, 2160, 3)
    rows = []
    keep = read(d / "cases.csv")
    assert len(keep) == 6 and {x["source"] for x in keep} == {"rejected"}
    for seed in [233, 9941]:
        ref = q.load(files[seed], shape)
        ctrl = q.score(q.load(files[17431], shape), ref)
        for v in keep:
            file = Path(v["file"])
            assert pm.digest(file) == v["sha"]
            trial = q.score(q.load(file, shape), ref)
            rows.append(
                {
                    "eligible": False,
                    "ref": seed,
                    "arm": v["arm"],
                    "seed": v["seed"],
                    "control_noise": ctrl["noise_pct"],
                    "control_bias": ctrl["bias_pct"],
                    "control_channel": ctrl["worst_pct"],
                    **trial,
                    "quality_only": q.passes(trial, ctrl),
                }
            )
    save(d / "r14.csv", rows)
    board, _, txt = canvas(2192, 1290)
    txt(24, 44, "Junk Shop   /   同一工程的存档对照", 35, FG, True)
    txt(2160, 44, "仅作图像复核    ·    内核整票作废", 25, GOLD, True, "rm")
    for j, s in enumerate((69061, 5129, 26713)):
        a, b = sorted([v for v in keep if int(v["seed"]) == s], key=lambda x: x["arm"])
        group = [
            (files[233], "参考 256 · 233"),
            (files[17431], "Cycles 32 · 17431"),
            (Path(a["file"]), f"A   8 spp · {s}"),
            (Path(b["file"]), f"B   8 spp · {s}"),
        ]
        for i, (file, tag) in enumerate(group):
            x = 24 + i * 546
            y = 86 + 391 * j
            txt(x, y + 18, tag, 23, MINT if i < 2 else FG, True)
            rgb = Image.open(file.with_suffix(".png")).convert("RGB")
            assert rgb.size == (2160, 1080)
            if j == 0:
                board.paste(resized(rgb, 520), (x, y + 76))
            else:
                left, top = (650, 348) if j == 1 else (1396, 330)
                board.paste(rgb.crop((left, top, left + 520, top + 320)), (x, y + 44))
    txt(
        24,
        1262,
        "第一行为整帧，第二、三行为原尺寸局部。线性评分另对 9941 逐张复核，不拼接、不重渲。",
        21,
        FG,
    )
    board.save(d / "r14.png")
    for k in (
        "noise_pct",
        "bias_pct",
        "worst_pct",
        "control_noise",
        "control_bias",
        "control_channel",
    ):
        print(k, min(x[k] for x in rows), max(x[k] for x in rows))
    print("images only", sum(v["quality_only"] for v in rows), len(rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
