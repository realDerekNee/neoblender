"""Match 128-spp ceiling on the raw CPU film. Do not enable split, which forces fixed sampling."""

import json
import subprocess
import sys
from pathlib import Path

import product_metal as pm
import trace_cpu_film as film
from trace_breakdown import dump


def adapt(root):
    d = root / "round84/nb_guides"
    exe = film.TARGET / "release/examples/raw_neo"
    scene = pm.work / "scenes/perfume_glass.nb"
    spec = json.loads((root / "round84/neo/233/film.json").read_text())
    assert pm.digest(exe) == spec["exe"] and pm.digest(scene) == spec["scene"]
    for seed in pm.seeds:
        dest = d / str(seed)
        dest.mkdir(parents=True)
        env = {
            **film.ENV,
            "SEED": str(seed),
            "NB_DUMP_AOV": str(dest / "raw"),
            "NB_ADAPTIVE": "0.05",
            "NB_DEBUG": "1",
        }
        r = subprocess.run(
            [exe, "still", scene, "1280", "720", "128", "1", dest],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        rec = json.loads(r.stdout.splitlines()[-1])
        assert rec["device"] == "cpu" and rec["denoiser"] == "none"
        (dest / "render.log").write_text(r.stderr)
        dump(
            dest / "film.json",
            {
                "seed": seed,
                "spp": 128,
                "adaptive": 0.05,
                "raw": pm.digest(dest / "raw.aov"),
                "exe": pm.digest(exe),
            },
        )
        print(seed, flush=True)


if __name__ == "__main__":
    adapt(Path(sys.argv[1]).resolve())
