"""Diagnostic CPU control: isolate the physical coat-coverage decision.

Build a private Studio archive. Raw output only, no GPU use or timings.
The intervention does not implement a complete layer model and must not
be used for rendering, ranking, or accepting a candidate.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, MINT, SOFT, canvas
from product_linear import image, load, tile
from product_metal import digest, h, seeds, w, work

SOURCE = work / "source-coat-test"
PROGRAM = work / "coat-test" / "cpu_probe"


def build():
    assert not SOURCE.exists()
    shutil.copytree(work / "source-v56", SOURCE)
    p = SOURCE / "crates/neoblender-render/src/pathtracer.rs"
    src = p.read_text()
    tag = "if physics_reference() && coat_w > WEIGHT_CUTOFF {"
    assert src.count(tag) == 1
    p.write_text(
        src.replace(
            tag,
            """static COVERAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if physics_reference() && coat_w > WEIGHT_CUTOFF && *COVERAGE.get_or_init(|| std::env::var("TEST_COVERAGE").as_deref() == Ok("1")) {""",
        )
    )
    p = SOURCE / "crates/neoblender-render/examples/gpu_bench.rs"
    src = p.read_text()
    assert src.count("neoblender_render::prepare_persistent();") == 1
    p.write_text(
        src.replace(
            "neoblender_render::prepare_persistent();",
            "assert!(device == neoblender_render::RenderDevice::Cpu && !denoise);",
        )
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "-j2",
            "--manifest-path",
            str(SOURCE / "Cargo.toml"),
            "--target-dir",
            str(work / "build"),
            "-p",
            "neoblender-render",
            "--example",
            "gpu_bench",
        ],
        check=True,
    )
    PROGRAM.parent.mkdir(exist_ok=True)
    shutil.copyfile(work / "build/release/examples/gpu_bench", PROGRAM)
    PROGRAM.chmod(0o755)


def capture(d):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NB_", "HB_", "PHYS_", "BENCH_"))
    }
    src = work / "scenes/phone_dark.nb"
    settings = load(d.parent / "neo-plan.json")
    assert (
        settings["rev"] == "2c3152e"
        and digest(src) == settings["cases"]["phone_dark_233"]["sha256"]
    )
    d.mkdir(exist_ok=True)
    for version in ("covered", "layered"):
        for seed in seeds[:2]:
            data = d / f"{version}_{seed}"
            data.mkdir(exist_ok=False)
            dest = data / "raw.f32"
            cfg = {
                "RAYON_NUM_THREADS": "2",
                "BENCH_DEVICE": "cpu",
                "NB_DEVICE": "cpu",
                "DENOISE": "0",
                "NB_ADAPTIVE": "0",
                "NB_OIDN_DEVICE": "cpu",
                "NB_RENDER_CORE": "1",
                "NB_PHYSICS_REFERENCE": "1",
                "SEED": str(seed),
                "TEST_COVERAGE": "1" if version == "covered" else "0",
            }
            cmd = [
                str(PROGRAM),
                "still",
                str(src),
                str(w),
                str(h),
                "32",
                "1",
                str(data),
            ]
            log = subprocess.check_output(
                cmd, text=True, env={**env, **cfg, "BENCH_DUMP_LINEAR": str(dest)}
            )
            (receipt,) = [
                json.loads(line) for line in log.splitlines() if line.startswith("{")
            ]
            assert (
                receipt["device"] == "cpu"
                and receipt["denoiser"] == "none"
                and receipt["spp"] == 32
            )
            assert receipt["seed"] == seed and dest.stat().st_size == w * h * 12
            (data / "receipt.json").write_text(
                json.dumps(
                    {
                        "env": cfg,
                        "sample_count": 32,
                        "scene": digest(src),
                        "binary": digest(PROGRAM),
                        "file": digest(dest),
                    },
                    indent=2,
                )
            )
            print(data.name, flush=True)


def score(d):
    idx = np.load(d.parent / "phone-mask.npz", allow_pickle=False)["index"]
    meta = load(d.parent / "phone-materials.json")
    assert idx.shape == (h, w)
    frames = {}
    for version in ["covered", "layered"]:
        seq = []
        for seed in seeds[:2]:
            folder = d / f"{version}_{seed}"
            info = load(folder / "receipt.json")
            assert (
                info["env"]["BENCH_DEVICE"] == "cpu"
                and info["env"]["DENOISE"] == "0"
                and info["sample_count"] == 32
            )
            assert info["env"]["TEST_COVERAGE"] == (
                "1" if version == "covered" else "0"
            )
            assert info["file"] == digest(folder / "raw.f32")
            seq.append(image(folder / "raw.f32").astype(float))
        frames[version] = np.mean(seq, axis=0)
    base, alt = frames["covered"], frames["layered"]
    out = []
    for i, name in enumerate([*meta["names"], "all"]):
        area = idx == i if name != "all" else np.ones_like(idx, dtype=bool)
        old, new = base[area].sum(), alt[area].sum()
        out.append(
            {
                "surface": name,
                "pixels": area.sum(),
                "covered": base[area].mean(),
                "uncovered": alt[area].mean(),
                "change_pct": 100 * (new - old) / old if old > 0 else "",
                "change_in_frame_pp": 100 * (new - old) / base.sum(),
            }
        )
    with (d / "test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    panel, _, text = canvas(1840, 896)
    text(39, 52, "清漆下的镜面反射    /    单因素诊断", 39, FG, True)
    text(1798, 52, "CPU   ·   32 spp   /   两种子均值", 22, MINT, True, "rm")
    text(
        40,
        116,
        "两次都关闭降噪。右侧是改动对画面的影响，绝对差乘 5。临时对照只改变清漆的覆盖判断，未参与物理验收和计时。",
        23,
        SOFT,
    )
    for j, (title, img) in enumerate(
        [("原物理档", base), ("临时对照", alt), ("绝对差 × 5", 5 * abs(alt - base))]
    ):
        x = 40 + j * 598
        text(x + 280, 180, title, 23, FG, True, "mm")
        panel.paste(tile(img, 560, 315), (x, 217))
    for i, (name, txt) in enumerate(
        [
            ("black_glass", "镜头黑玻璃"),
            ("matte_glass_1", "手机背板"),
            ("matte_glass_2", "摄像头凸台"),
            ("all", "全图"),
        ]
    ):
        row = next(r for r in out if r["surface"] == name)
        left = 62 + i * 453
        text(left, 597, txt, 22, SOFT)
        text(left, 660, f"{row['change_pct']:+.2f}%", 36, MINT, True)
        text(left, 727, f"对全图贡献 {row['change_in_frame_pp']:+.3f} 个百分点", 20, FG)
    text(
        41,
        813,
        "数字表示临时对照相对原物理档的线性 RGB 均值变化。两个版本的画面均以 x/(1+x) 压缩后转 sRGB。",
        22,
        SOFT,
    )
    text(
        41,
        855,
        "临时对照没有重新推导出射方向的衰减和归一化，不能作为正式着色模型。",
        22,
        SOFT,
    )
    panel.save(d / "compare.png")


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve() / "round56/coat"
    if sys.argv[2] == "build":
        build()
    elif sys.argv[2] == "run":
        capture(dest)
    elif sys.argv[2] == "score":
        score(dest)
    else:
        raise ValueError(sys.argv[2])
