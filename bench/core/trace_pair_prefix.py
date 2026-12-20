"""An independent check for using only two samples on near-uniform planes."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from trace_prefix import FOLDER, H, W


def collect(seed):
    dest = FOLDER / f"s{seed}"
    scene = pm.work / "scenes/phone_dark.nb"
    with tempfile.TemporaryDirectory(dir=FOLDER) as tmp:
        prefix = Path(tmp) / "pair"
        run = subprocess.run(
            [FOLDER / "tape", "still", scene, str(W), str(H), "2", "1", tmp],
            env={
                **film.ENV,
                "NB_RENDER_CORE": "1",
                "NB_PHYSICS_REFERENCE": "1",
                "NB_DEBUG": "1",
                "NB_ADAPTIVE": "0",
                "NB_DUMP_AOV": str(prefix),
                "SEED": str(seed),
            },
            capture_output=True,
            text=True,
            check=True,
        )
        rec = json.loads(run.stdout.splitlines()[-1])
        assert rec["device"] == "cpu" and rec["denoiser"] == "none" and rec["spp"] == 2
        a = np.fromfile(prefix.with_suffix(".aov"), offset=8, dtype="<f4").reshape(
            3, W * H, 3
        )
        np.savez_compressed(dest / "pair.npz", pair=a)
        print(seed, a[0].mean(), flush=True)


if __name__ == "__main__":
    for seed in pm.seeds:
        collect(seed)
