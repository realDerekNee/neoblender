"""Ablations in a private archive only. The production library has no such switches."""

import os, re, subprocess, sys, shutil
from pathlib import Path
from lease import run, root, blender, local_slot
from references import base, v
from variants import src, lab
from convergence import points
from evidence import table
import numpy as np

target = base / "parts"
names = ("rose_feet", "crescent", "stage")


def build(tag):
    target.mkdir(exist_ok=True)
    dest = target / tag
    dest.mkdir(exist_ok=True)
    with local_slot():
        assert (lab / src).resolve().is_relative_to(lab.resolve())
        for asset in ["core/precision.nb", "core/precision_m.nb", "core/dial.nb", "scenes/q02_caustics.nb"]:
            fp = Path("bench") / asset
            (lab / fp).parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(fp, lab / fp)
        for rel in [
            "pathtracer.rs",
            "pathtracer/infinity_test.rs",
            "pathtracer/replay_test.rs",
            "pathtracer/volume.rs",
        ]:
            shutil.copy2(src.parent / rel, lab / src.parent / rel)
        text = subprocess.check_output(["git", "show", "4d6597d:" + src.as_posix()], text=True)
        if tag == "uncapped":
            text = text.replace(
                "constant float CLAMP_INDIRECT = 30.0f;", "constant float CLAMP_INDIRECT = 1.0e18f;"
            )
        elif tag == "no_nee":
            text = text.replace("float3 cc = sh.c_bclamp.xyz * vis;", "float3 cc = float3(0.f);")
        elif tag == "no_volume_nee":
            text = text.replace(
                "sh_vol.c_bclamp = float4(tp * vol_w", "sh_vol.c_bclamp = float4(0.f * tp * vol_w"
            )
        elif tag == "no_lamp":
            text = text.replace(
                "add_clamped(L_add, clt, int(bounce) - 1);",
                "add_clamped(L_add, float3(0.f), int(bounce) - 1);",
            )
        else:
            raise ValueError(tag)
        assert text != subprocess.check_output(["git", "show", "4d6597d:" + src.as_posix()], text=True)
        (lab / src).write_text(text)
        proc = subprocess.run(
            [
                "cargo",
                "test",
                "--release",
                "--offline",
                "--locked",
                "-j",
                "2",
                "-p",
                "neoblender-render",
                "--lib",
                "--no-run",
            ],
            cwd=lab,
            env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"),
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode:
            print(proc.stderr[-1600:])
        proc.check_returncode()
        path = lab / re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1]
        shutil.copy2(path, dest / path.name)
        return dest / path.name


def metal(tag):
    binary = build(tag)
    for name in names:
        x, y, _ = points[name]
        d = target / tag / name
        d.mkdir(exist_ok=True)
        run(
            [binary, "volume_window_series", "--ignored", "--nocapture", "--test-threads=1"],
            d / "check.log",
            DENOISE="0",
            BENCH_DEVICE="gpu",
            NB_EVENT_SCENE=str(base / "film" / name / "035.nb"),
            NB_CROP_XY=f"{x-58},{y-58}",
            NB_DUMP_AOV=str(d / "series"),
        )
        print(tag, name, flush=True)


def cycles():
    for name in names:
        x, y, _ = points[name]
        d = target / "cycles" / name
        d.mkdir(exist_ok=True, parents=True)
        run(
            [
                blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                v.parent / "v4/lobes_blender.py",
                "--",
                root / "hero" / name / "scene.json",
                d,
                1920,
                1024,
                x - 42,
                y - 42,
            ],
            d / "cycles.log",
        )
        print("cycles", name, flush=True)


def report(out):
    rows = []
    for name in names:
        for mode in ("normal", "no_nee", "no_volume_nee", "no_lamp", "uncapped"):
            d = base / "converge" / name if mode == "normal" else target / mode / name
            if not (d / "series-3.aov").exists():
                continue
            raw = np.array(
                [
                    np.memmap(d / f"series-{k}.aov", mode="r", offset=8, shape=(128, 128, 3), dtype="<f4")
                    for k in range(4)
                ]
            )
            cut = raw[:, 58:70, 58:70].mean((1, 2), dtype=np.float64)
            print(name, mode, cut.mean(0).round(5))
            for j, ch in enumerate("RGB"):
                rows.append(
                    dict(scene=name, mode=mode, channel=ch, mean=cut[:, j].mean(), std=cut[:, j].std(ddof=1))
                )
    table(out / "parts.csv", rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "cycles":
            cycles()
        elif arg in ("no_nee", "no_volume_nee", "no_lamp", "uncapped"):
            metal(arg)
        else:
            report(Path(arg))
