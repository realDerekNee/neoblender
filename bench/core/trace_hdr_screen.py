"""R6 CPU probe. Vary only guide dynamic range or remove the existing symmetric film resolve."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image, tile
from trace_early_cpu import instrument
from trace_schedule import swap

METHODS = ["hdr", "quarter", "small", "peak", "softmax", "knee", "root"]
ROI = np.s_[452:598, 536:752]


def probe(src):
    instrument(src)
    p = src / "oidn.rs"
    swap(
        p,
        "let arms = [candidates[0],candidates[2],controls[1]];",
        "let arms = [candidates[0],candidates[2]];",
    )
    swap(
        p,
        "let mut aa = band.pack(a, 1.);",
        """let mut aa = band.pack(a, 1.);
        let method=std::env::var("PROBE_AUX").unwrap();
        for v in &mut aa {
            let m=v[0].max(v[1]).max(v[2]).max(0.);
            let gain=match method.as_str() {
                "hdr"=>1., "quarter"=>0.25,"small"=>0.0625, "peak"=>m.max(1.).recip(),
                "softmax"=>(1.+m).recip(), "knee"=>(1.+0.25*m).recip(), "root"=>m.max(1.).sqrt().recip(), _=>unreachable!()
            };
            for x in v { *x*=gain; }
        }""",
    )
    swap(
        p,
        "let result = if transmissive {",
        """let mut dump=std::io::BufWriter::new(std::fs::File::create(dest.join(format!("{label}_raw.f32"))).unwrap());
            for x in rgb.iter().flatten(){dump.write_all(&x.to_le_bytes()).unwrap();}
            dump.flush().unwrap();
            let result = if transmissive {""",
    )


def run(root):
    d = root / "round93/aux"
    d.mkdir(parents=True, exist_ok=True)
    film.BUILD = pm.work / "cpu-hdr95"
    film.SRC = pm.work / "source-v94"
    if not film.BUILD.exists():
        shutil.copytree(film.SRC, film.BUILD)
    filt = film.prepare(instrument=probe)
    tracer = film.build("cpu_low")
    rows = []
    for seed in pm.seeds[:2]:
        ref = image(
            root / f"round70/cycles/perfume_glass_{seed}.f32", 1280, 720
        ).astype(float)
        for first in (4, 8):
            with tempfile.TemporaryDirectory(dir=pm.work) as tmp:
                path = Path(tmp)
                env = {
                    **film.ENV,
                    "NB_RENDER_CORE": "1",
                    "NB_PHYSICS_REFERENCE": "0",
                    "NB_CORE_GUIDE_HDR": "1",
                    "NB_ADAPTIVE": "0.05",
                    "NB_ADAPTIVE_MIN": str(first),
                    "NB_DUMP_AOV": str(path / "raw"),
                    "SEED": str(seed),
                }
                p = subprocess.run(
                    [
                        tracer,
                        "still",
                        pm.work / "scenes/perfume_glass.nb",
                        "1280",
                        "720",
                        "96",
                        "1",
                        path,
                    ],
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                actual = json.loads(p.stdout.splitlines()[-1])
                assert actual["device"] == "cpu" and actual["denoiser"] == "none"
                sha = pm.digest(path / "raw.aov")
                for method in METHODS:
                    p = subprocess.run(
                        [filt, path, path, "true", "true"],
                        env={**film.ENV, "TRIAL_STEP": "32", "PROBE_AUX": method},
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    assert pm.digest(path / "raw.aov") == sha
                    for net in ("albedo", "local"):
                        for suffix in ("", "_raw"):
                            a = image(path / f"{net}{suffix}.f32", 1280, 720).astype(
                                float
                            )

                            def score(x, y):
                                return 100 * np.sqrt(
                                    ((x - y) ** 2).sum() / (y**2).sum()
                                )

                            row = {
                                "seed": seed,
                                "first": first,
                                "method": method,
                                "net": net,
                                "resolve": int(not suffix),
                                "energy": 100 * (a.mean() / ref.mean() - 1),
                                "linear": score(a, ref),
                                "bottom": score(a[ROI], ref[ROI]),
                                "input": sha,
                            }
                            rows.append(row)
                            if seed == 233:
                                tile(a[ROI], 432, 292).save(
                                    d / f"{first}_{method}_{net}{suffix}.png"
                                )
                    print(
                        seed,
                        first,
                        method,
                        " ".join(
                            f"{x['linear']:.3f}/{x['bottom']:.3f}" for x in rows[-4:]
                        ),
                        flush=True,
                    )
                    save(d / "screen.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
