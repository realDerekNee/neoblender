"""Use a disposable Studio source snapshot with the prototype renderer. No changes in the Studio working tree."""

import statistics
import sys
from pathlib import Path

from run import job, root
from score import csvout, quality, records, sheet

studio = Path(sys.argv[3]) if len(sys.argv) > 3 else root.parent / "round1"
fixtures = studio / "scenes"
latest = Path("target/phase2-test/studio")
stock = Path("target/phase2-base/studio")
stage = "round10"
out = root / stage
subjects = ("phone_dark", "perfume_glass", "speaker_light")


def high():
    for scene in sys.argv[4:] or subjects:
        tag = scene + "_8192"
        job(
            stage,
            tag,
            "NB_RENDER_CORE=1",
            "NB_ADAPTIVE=0",
            "DENOISE=0",
            "SEED=42",
            latest / "gpu_bench",
            "still",
            fixtures / (scene + ".nb"),
            1280,
            720,
            8192,
            1,
            "@/reference",
        )
        score_high()


def score_high():
    rows, pics = [], []
    for name in subjects:
        data = out / (name + "_8192.jsonl")
        if not data.exists():
            continue
        after = records(data)[0]
        assert after["device"] == "metal" and after["spp"] == 8192 and not after["denoise"]
        assert (after["w"], after["h"]) == (1280, 720)
        initial = out / "initial" / Path(after["png"]).name
        row = {
            "scene": name,
            "device": after["device"],
            "spp": after["spp"],
            "seconds": round(after["first_ms"] / 1e3, 3),
            "unsegmented_s": "",
            "same_png": "",
            "psnr": "",
            "ssim": "",
        }
        if initial.exists():
            before = records(out / "initial" / data.name)[0]
            assert all(before[k] == after[k] for k in ["device", "w", "h", "spp", "denoise", "scene"])
            row["unsegmented_s"] = round(before["first_ms"] / 1e3, 3)
            row["same_png"] = initial.read_bytes() == Path(after["png"]).read_bytes()
            row["psnr"], row["ssim"] = quality(initial, after["png"])
            pics.append(
                [
                    (initial, f"{name}    ·    连续 Metal    {row['unsegmented_s']:.2f} s"),
                    (after["png"], f"分段 Metal    ·    {row['seconds']:.2f} s"),
                ]
            )
        rows.append(row)
    csvout(out / "reference.csv", rows)
    if pics:
        sheet(out / "reference.png", "8192 spp   /   同种子、同灯光、关闭降噪", pics)


def audit_studio():
    """Cross-check a finished Studio sweep in place, without running a renderer."""
    import json

    import numpy as np
    from PIL import Image
    from score import pixels

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mac_vs_cycles import validate_cached_metal

    runs = json.loads((studio / "eq5" / "results.json").read_text())
    rows = []
    fixed = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    sweeps = {f"nb_{name}": fixed for name in ("auto", "metal-nn", "oidn", "quality")}
    for threshold in ("0.01", "0.02", "0.05"):
        sweeps[f"nb_auto_a{threshold}"] = [96, 128, 192, 256, 512]
    for scene in subjects:
        r = runs[scene]
        validate_cached_metal(scene, r)
        ref = r["nbref"]
        assert (ref["w"], ref["h"], ref["spp"]) == (1280, 720, 8192)
        samples = [ref]
        for key, expected in sweeps.items():
            assert [x["spp"] for x in r[key]] == expected, (scene, key)
            samples.extend(r[key])
        for x in samples:
            assert x["scene"] == scene
            with Image.open(x["png"]) as im:
                assert im.size == (1280, 720)
                im.verify()
        other = Path(ref["png"])
        local = out / "reference" / f"{scene}_8192spp.png"
        row = {
            "scene": scene,
            "studio_eq5_device": ref["device"],
            "spp": ref["spp"],
            "studio_first_ms": round(ref["first_ms"], 3),
            "metal_points": len(samples) - 1,
            "psnr": "",
            "ssim": "",
            "max_delta": "",
            "changed_pixels": "",
            "same_png": "",
        }
        if local.is_file():
            row["psnr"], row["ssim"] = quality(local, other)
            delta = np.abs(pixels(local) - pixels(other)).max(-1)
            row["max_delta"] = round(255 * delta.max())
            row["changed_pixels"] = int((delta > 0).sum())
            row["same_png"] = local.read_bytes() == other.read_bytes()
        rows.append(row)
    csvout(out / "studio.csv", rows)


def score_recovery():
    # The benchmark guard never accepts a retry as timing. Keep a separate
    # copy of any recovered image and journal, without adding them to the sweep.
    import re

    import numpy as np
    from score import pixels

    evidence = (out / "recovery/evidence.log").read_text()
    assert "recovery completed metal 8192" in evidence and "kIOGPUCommandBufferCallbackErrorHang" in evidence
    start = int(re.search(r"restarting at sample (\d+)", evidence).group(1))
    name = "phone_dark_8192spp.png"
    clean = out / "reference" / name
    other = out / "recovery" / name
    rows = []
    for variant, ref in [("same_build", clean), ("unsegmented", out / "initial" / name)]:
        db, ss = quality(ref, other)
        d = np.abs(pixels(ref) - pixels(other)) * 255
        rows.append(
            {
                "scene": name,
                "compared_to": variant,
                "restart_spp": start,
                "device": "metal",
                "psnr": db,
                "ssim": ss,
                "peak": round(d.max()),
                "pixels_changed": int((d.max(-1) > 0).sum()),
                "speed_valid": False,
            }
        )
    csvout(out / "recovery.csv", rows)
    sheet(
        out / "recovery.png",
        "真实 Metal Hang 恢复   /   8192 spp",
        [
            [
                (clean, "同版 Metal    ·    无故障参考"),
                (
                    other,
                    f"从 {start} spp 继续    ·    {rows[0]['pixels_changed']} 个像素有差异    ·    最大差 {rows[0]['peak']}/255",
                ),
            ]
        ],
    )


def meter():
    import os

    os.environ["NEOBLENDER_DAEMON"] = "0"
    os.environ["NB_CACHE_DIR"] = str(Path("target/cache-meter").resolve())
    variants = {
        "classic": (stock, 0, []),
        "prior": (stock, 1, []),
        "updated": (latest, 1, []),
        "classic_raw": (stock, 0, ["--no-denoise"]),
        "prior_raw": (stock, 1, ["--no-denoise"]),
        "updated_raw": (latest, 1, ["--no-denoise"]),
        "cpu_filter": (latest, 1, []),
    }
    for spec in sys.argv[4:]:
        name, methods, index = spec.split(":")
        for label in methods.split(","):
            exe, core, extra = variants[label]
            tag = f"{name}_{label}_{index}"
            flags = ["NB_OIDN_DEVICE=cpu"] if label == "cpu_filter" else []
            job(
                "round11",
                tag,
                "NB_DEBUG=1",
                f"NB_RENDER_CORE={core}",
                *flags,
                exe / "neoblender",
                "eval",
                fixtures / (name + ".nb"),
                "--json",
                "--pathtrace",
                "@/" + tag + ".png",
                "-W",
                1920,
                "-H",
                1080,
                "--quality",
                "final",
                "--device",
                "gpu",
                *extra,
            )
            report = records(root / "round11" / (tag + ".jsonl"))[0]
            result = report["artifacts"][0]["details"]
            assert result["device"] == "metal" and result["requested_spp"] == 128
            print(name, label, result, file=sys.stderr, flush=True)


def score_meter():
    import numpy as np
    from PIL import Image
    from score import pixels

    dest = root / "round11"
    shots = ("perfume.glass_dark", "phone2.lineup", "phone2.lens_close", "buds.float")
    jobs, rows, pics = [], [], []
    for scene in shots:
        timings = {}
        png = {}
        for variant in ("classic", "prior", "updated"):
            all_runs = []
            for i in range(1, 4):
                art = records(dest / f"{scene}_{variant}_{i}.jsonl")[0]["artifacts"][0]
                d = art["details"]
                assert (d["device"], d["requested_spp"], d["width"], d["height"]) == (
                    "metal",
                    128,
                    1920,
                    1080,
                )
                jobs.append({"scene": scene, "variant": variant, "run": i, **d})
                all_runs.append(d)
                if i == 1:
                    png[variant] = art["path"]
            assert len({d["denoiser"] for d in all_runs}) == 1
            timings[variant] = {
                key: round(statistics.median(d[key] for d in all_runs), 2)
                for key in ("ms", "trace_ms", "denoise_ms")
            }
        classic, prior, updated = [timings[k]["ms"] for k in ("classic", "prior", "updated")]
        db, sim = quality(png["classic"], png["updated"])
        peak = round(np.max(np.abs(pixels(png["classic"]) - pixels(png["updated"]))) * 255)
        rows.append(
            {
                "scene": scene,
                **{v + "_" + k: val for v, t in timings.items() for k, val in t.items()},
                "vs_classic": round(classic / updated, 3),
                "vs_prior": round(prior / updated, 3),
                "psnr_classic": db,
                "ssim_classic": sim,
                "peak": peak,
            }
        )
        sets = []
        for v, label in (("classic", "原路径"), ("updated", "新内核")):
            crop = dest / f"{scene}_{v}_center.png"
            # Central 768x432 window, 1:1 display. Metrics use the complete 1080p film.
            with Image.open(png[v]) as im:
                im.crop((576, 324, 1344, 756)).save(crop)
            sets.append((crop, f"{scene}    ·    {label}    {timings[v]['ms'] / 1000:.2f} s"))
        pics.append(sets)
    csvout(dest / "measurements.csv", jobs)
    csvout(dest / "speed.csv", rows)
    sheet(
        dest / "meter.png",
        "米制产品   /   1080p  ·  128 spp  ·  中心原尺寸裁切",
        pics,
        view="Studio 镜头预设",
    )


if __name__ == "__main__":
    {
        "meter": meter,
        "high": high,
        "score_high": score_high,
        "audit_studio": audit_studio,
        "score_recovery": score_recovery,
        "score_meter": score_meter,
    }[sys.argv[2]]()
