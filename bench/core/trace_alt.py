"""Out-of-view test of the glass estimator. No Metal, no denoising."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
from paired_pacing import save
from physics_r2_report import FG, MINT, canvas
from PIL import Image
from trace_closeup import stat
from trace_glass_tilt import WORK

MODES = {
    "native": (0, 0, 0, 0),
    "split": (0, 0, 1, 1),
    "nested": (0.5, 0.04, 1, 1),
    "soft": (0.25, 0.125, 1, 1),
}


def run(d, scene, mode, seed, spp):
    name = f"{scene.stem}-{mode}-{seed}"
    directory = WORK / name
    directory.mkdir(exist_ok=True)
    info = d / (name + ".json")
    out = d / (name + ".f32")
    if not info.exists():
        p = subprocess.run(
            [WORK / "tilt", "still", scene, "256", "144", str(spp), "1", directory],
            check=False,
            capture_output=True,
            text=True,
            env={
                **cpu.ENV,
                "SEED": str(seed),
                "NB_ADAPTIVE": "0.02",
                "NB_ADAPTIVE_MIN": "4",
                "NB_CORE_GUIDE_HDR": "1",
                "NB_RENDER_CORE": "1",
                "TILT": ",".join(map(str, MODES[mode])),
                "PREFIX": str(directory),
                "REGION": "0,0,256,144",
            },
        )
        if p.returncode:
            raise RuntimeError(p.stderr[-750:])
        rec = json.loads(p.stdout.splitlines()[-1])
        assert rec["device"] == "cpu" and rec["seed"] == seed and rec["spp"] == spp
        a = np.fromfile(directory / str(spp), "<f4").reshape(144, 256, 9)[:, :, :3]
        assert np.isfinite(a).all()
        a.tofile(out)
        info.write_text(
            json.dumps(
                rec
                | {
                    "hash": pm.digest(out),
                    "program": pm.digest(WORK / "tilt"),
                    "variant": MODES[mode],
                    "scene": pm.digest(scene),
                }
            )
        )
        print(name, flush=True)
    rec = json.loads(info.read_text())
    assert pm.digest(out) == rec["hash"] and pm.digest(scene) == rec["scene"]
    return np.fromfile(out, "<f4").reshape(144, 256, 3).astype(float)


def block(a):
    return a.reshape(18, 8, 32, 8, 3).mean((1, 3))


def main(root):
    d = root / "round154"
    text = (pm.work / "scenes/perfume_glass.nb").read_text().rstrip()
    assert text.endswith(")")
    cases = {
        "oblique": text[:-1] + ', angle=(23,11), side="left", key=0.65)',
        "clear": text[:-1].replace("color=#f0b46a, ior=1.36", "color=#ffffff, ior=1.46")
        + ', angle=(-32,17), side="right", key=-0.4)',
    }
    rows = []
    pic, _, label = canvas(1398, 536)
    label(24, 30, "换机位和灯光   /   CPU 未滤波，所有候选为 64 spp", 24, FG, True)
    for col, mode in enumerate(
        ["原采样", "仅分层与延后终止", "nested", "soft", "原采样 2 × 1024"]
    ):
        label(24 + col * 273, 76, mode, 19, MINT, True)
    for i, (name, script) in enumerate(cases.items()):
        scene = d / (name + ".nb")
        scene.write_text(script + "\n")
        result = {}
        for k in MODES:
            for s in (3181, 28657, 51001):
                result[k, s] = run(d, scene, k, s, 64)
        truth = [run(d, scene, "native", s, 1024) for s in (27283, 59023)]
        target = np.mean(truth, 0)
        for col, a in enumerate([result[k, 3181] for k in MODES] + [target]):
            img = Image.fromarray(
                np.uint8(
                    (np.maximum(a, 0) / (1 + np.maximum(a, 0))) ** (1 / 2.2) * 255 + 0.5
                )
            )
            pic.paste(img, (24 + col * 273, 95 + i * 207))
        label(
            24,
            263 + i * 207,
            ["左侧主灯，金色内层", "右侧主灯，无色内层"][i]
            + "    ·    种子 3181    ·    统一 Reinhard 显示",
            18,
            FG,
        )
        for (k, s), a in result.items():
            bias, err = stat(a, target)
            rows.append(
                {
                    "scene": name,
                    "mode": k,
                    "seed": s,
                    "energy": bias,
                    "nrmse": err,
                    "blocks": stat(block(a), block(target))[1],
                    "ref_delta": stat(truth[0], truth[1])[1],
                }
            )
        save(d / "alternate.csv", rows)
    pic.save(d / "alternate.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
