"""Post-capture and scheduling comparisons. See bench/core/README.md."""

import sys
from pathlib import Path

from run import bins, job, root

old = Path("target/phase2-base")
fixtures = {
    "dial": "bench/core/dial.nb",
    "glass": "bench/scenes/q01_glass_transmission.nb",
    "caustics": "bench/scenes/q02_caustics.nb",
}


def still(stage, tag, exe, scene, samples, runs, *flags):
    job(
        stage,
        tag,
        "NB_RENDER_CORE=1",
        *flags,
        exe / "gpu_bench",
        "still",
        fixtures[scene],
        640,
        360,
        samples,
        runs,
        "@/" + tag,
    )


def bounded():
    for i, scene in enumerate(fixtures):
        variants = [("prev", old), ("new", bins)]
        for label, exe in variants[:: 1 if i % 2 else -1]:
            still("round6", scene + "_" + label, exe, scene, "4,16,64", 4, "NB_ADAPTIVE=0", "DENOISE=0")
    still("round6", "long", bins, "dial", "1024", 2, "NB_ADAPTIVE=0", "DENOISE=0")


def score_bounded():
    import numpy as np
    from score import csvout, pixels, records, sheet

    out = root / "round6"
    rows, pictures = [], []
    for scene in fixtures:
        before, after = [records(out / (scene + "_" + v + ".jsonl")) for v in ("prev", "new")]
        for a, b in zip(before, after, strict=True):
            assert a["spp"] == b["spp"]
            delta = np.abs(pixels(a["png"]) - pixels(b["png"])) * 255
            rows.append(
                {
                    "scene": scene,
                    "spp": b["spp"],
                    "previous_ms": round(a["warm_ms"], 3),
                    "bounded_ms": round(b["warm_ms"], 3),
                    "max_delta": round(delta.max()),
                    "changed_pixels": int((delta.max(axis=-1) > 0).sum()),
                }
            )
        pictures.append(
            [
                (a["png"], f"上一版   {a['warm_ms']:.2f} ms"),
                (b["png"], f"限流后   {b['warm_ms']:.2f} ms   ·   最大通道差 {rows[-1]['max_delta']}"),
            ]
        )
    csvout(out / "speed.csv", rows)
    sheet(out / "bounded.png", "分批提交和同步检查   /   64 spp 原图", pictures)


def phone():
    import json

    out = root / "round7"
    out.mkdir(exist_ok=True)
    scene = Path(sys.argv[3])
    edits = Path("bench/core/phone.jsonl").read_text()
    (out / "edits.jsonl").write_text(edits * 4)
    new = Path("target/phase2-test/studio/relight_batch")
    for label, exe, env in [
        ("preview", new, []),
        ("previous", old / "studio/relight_batch", []),
        ("quality", new, ["NB_CORE_RELIGHT=quality"]),
    ]:
        job("round7", label, "NB_RENDER_CORE=1", *env, exe, scene, "@/" + label, 960, 540, 64, "@/edits.jsonl")
        results = [json.loads(r) for r in (out / (label + ".jsonl")).read_text().splitlines()]
        assert len(results) == 13 and all("error" not in r for r in results), results[:2]
        assert all(r["trace_ms"] == 0 for r in results[1:])
    job(
        "round7",
        "ref",
        "NB_RENDER_CORE=1",
        "DENOISE=0",
        "NB_ADAPTIVE=0",
        "SEED=175",
        new,
        scene,
        "@/ref",
        960,
        540,
        1024,
        "bench/core/phone.jsonl",
        "--reference",
    )


def score_phone():
    import statistics

    from score import csvout, quality, records, sheet

    out = root / "round7"
    rows, pictures, detail = [], [], []
    labels = ("previous", "preview", "quality")
    sources = {v: records(out / (v + ".jsonl")) for v in labels}
    reference = records(out / "ref.jsonl")[1:]
    assert len(reference) == 3 and all(x.get("fresh_ms", 0) > 0 for x in reference)
    for variant, data in sources.items():
        capture, first, *warm = data

        def median(field, warm=warm):
            return round(statistics.median(i[field] for i in warm), 3)

        desc = first["denoiser"]
        assert all(i["denoiser"] == desc for i in warm)
        rows.append(
            {
                "mode": variant,
                "denoiser": desc,
                "capture_ms": round(capture["first_ms"], 3),
                "first_edit_ms": round(first["edit_ms"], 3),
                "median_edit_ms": median("edit_ms"),
                "median_denoise_ms": median("denoise_ms") if "denoise_ms" in first else "",
                "median_png_ms": median("write_ms"),
                "median_with_png_ms": round(statistics.median(i["edit_ms"] + i["write_ms"] for i in warm), 3),
            }
        )
    for i in range(3):
        ref = out / f"ref/full_{i}.png"
        row = []
        for variant, title in zip(labels, ["原版 OIDN", "交互预览", "高质量"]):
            img = sources[variant][i + 1]["path"]
            db, ss = quality(img, ref)
            detail.append({"edit": i, "variant": variant, "psnr": db, "ssim": ss})
            row.append((img, f"{title}   {db:.2f} dB   ·   {ss:.5f}"))
        row.append((ref, "独立重新追踪   1024 spp"))
        pictures.append(row)
    csvout(out / "speed.csv", rows)
    csvout(out / "quality.csv", detail)
    sheet(out / "phone.png", "手机棚拍调光   /   64 spp 缓存与重新追踪", pictures)


if __name__ == "__main__":
    {"phone": phone, "score_phone": score_phone, "bounded": bounded, "score_bounded": score_bounded}[sys.argv[2]]()
