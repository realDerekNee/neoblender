"""Check the finite-disk estimator against a cosine integral on a white plane."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from compare_probes import buffers
from run import quiet


def plane(angle, rough, metal=0):
    return dict(
        objects=dict(
            plane=dict(
                vertices=[[-8, -8, 0], [8, -8, 0], [8, 8, 0], [-8, 8, 0]],
                faces=[[0, 1, 2], [0, 2, 3]],
                material=dict(
                    ior=1,
                    metallic=metal,
                    roughness=rough,
                    base_color=[1] * 3,
                    transmission=0,
                    clearcoat=0,
                    alpha=1,
                ),
            )
        ),
        lights=[
            dict(
                id="sun",
                kind=dict(type="sun", direction=[0, 0, -1], angle_deg=angle),
                color=[1] * 3,
                energy=math.pi,
            )
        ],
        world=dict(preset="solid", strength=0, bg_color=[0] * 3),
        camera=dict(position=[0, 0, 2], target=[0, 0, 0], up=[0, 1, 0], lens_mm=180, sensor_width_mm=36),
        w=32,
        h=32,
        units="meters",
        spp=256,
        seed=317,
    )


def run(binary, folder):
    cases = {
        "delta": plane(0, 0.6),
        "broad": plane(110, 0.6),
        "aligned": plane(55, 0.25),
        "metal": plane(55, 0.25, 1),
    }
    folder.mkdir(exist_ok=False, parents=True)
    path = folder / "inputs.json"
    path.write_text(json.dumps(dict(cases=cases)))
    os.nice(12)
    quiet.ALLOWED.add("production")
    os.environ.update(
        NB_RENDER_CORE="1",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="45",
        RAYON_NUM_THREADS="2",
        NB_WAVEFRONT="0",
        NB_ADAPTIVE="0",
    )
    rows = {}
    for mode in ("off", "mis", "split"):
        os.environ["NB_STILL_SUN"] = mode
        for attempt in range(4):
            out = folder / f"{mode}{attempt}"
            out.mkdir()
            status = quiet.main([str(binary), "--audit", str(path), str(out), "prepared", "physical"])
            if status != 75:
                break
        if status:
            raise SystemExit(status)
        rows[mode] = {}
        for name in cases:
            x = buffers(out / f"{name}.aov")[0]
            if not np.isfinite(x).all():
                raise ValueError("nonfinite output")
            rows[mode][name] = float(x.mean(dtype=float))
    for name, case in cases.items():
        if name == "metal":
            continue
        # The emitter stores the integral over solid angle, not radiance.
        angle = case["lights"][0]["kind"]["angle_deg"]
        want = (1 + math.cos(math.radians(angle / 2))) * 0.5
        for v in rows.values():
            if abs(v[name] - want) > 0.004:
                raise ValueError((name, want, rows))
    if max(abs(v["metal"] / rows["off"]["metal"] - 1) for v in rows.values()) > 0.01:
        raise ValueError(("glossy energy", rows))
    (folder / "energy.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    run(**vars(p.parse_args()))
