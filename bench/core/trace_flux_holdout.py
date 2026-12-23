"""Independent CPU controls: no adaptive stop and no reference data in filter inputs."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image
from trace_flux import measure, probe, refs

SEEDS = (1153, 3221, 6229)


def run(root, seeds=SEEDS, tag="holdout"):
    d = root / "round98"
    targets = refs(root)
    scene = pm.work / "scenes/perfume_glass.nb"
    exe = probe()
    tracer = film.TARGET / "release/examples/cpu_low"
    filt = film.TARGET / "release/examples/cpu_filters"
    assert pm.digest(filt) == json.loads((d / "controls.json").read_text())["sha"]
    assert (
        pm.digest(tracer) == json.loads((d / "s233_96/source.json").read_text())["exe"]
    )
    rows = []
    for spp in (48, 96):
        for s in seeds:
            with tempfile.TemporaryDirectory(dir=pm.work) as temp:
                p = Path(temp)
                ret = subprocess.run(
                    [tracer, "still", scene, "1280", "720", str(spp), "1", p],
                    env={
                        **film.ENV,
                        "NB_DEBUG": "1",
                        "NB_RENDER_CORE": "1",
                        "NB_CORE_GUIDE_HDR": "1",
                        "NB_ADAPTIVE": "0",
                        "NB_DUMP_AOV": str(p / "raw"),
                        "SEED": str(s),
                    },
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rec = json.loads(ret.stdout.splitlines()[-1])
                assert rec["device"] == "cpu" and rec["denoiser"] == "none"
                path = p / "raw.aov"
                c, a, n = np.fromfile(path, offset=8, dtype="<f4").reshape(
                    3, 720, 1280, 3
                )
                np.stack([c, a, n]).tofile(p / "control.f32")
                r = subprocess.run(
                    [filt, p, p, "true", "true"],
                    env={**film.ENV, "TRIAL_STEP": "64", "PROBE_AUX": "hdr"},
                    capture_output=True,
                    text=True,
                    check=True,
                )
                (d / f"fixed_{s}_{spp}.log").write_text(
                    pm.digest(path)
                    + "\n"
                    + ret.stderr
                    + ret.stdout
                    + r.stdout
                    + r.stderr
                )
                oidn, final = [
                    image(p / f"{name}.f32", 1280, 720)
                    for name in ("albedo_raw", "albedo")
                ]
                np.savez_compressed(
                    d / f"fixed_{s}_{spp}.npz", c=c, a=a, n=n, oidn=oidn, final=final
                )
                rows += measure(exe, d, s, spp, c, n, oidn, final, None, targets)
                save(d / (tag + ".csv"), rows)


if __name__ == "__main__":
    if "--blind" in sys.argv:
        run(Path(sys.argv[1]), (9719, 19819, 37273), "blind")
    else:
        run(Path(sys.argv[1]))
