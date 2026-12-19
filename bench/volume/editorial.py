"""Independent single-frame controls at delivery resolution. No scene substitution."""

from pathlib import Path
import os
import time
from bench import run
from shots import shot

if __name__ == "__main__":
    examples = os.environ.get("VOLUME_EXAMPLES", "target/release/examples")
    for scene in ("phone", "perfume", "stage"):
        path = Path("target/vol/cut") / (scene + ".nb")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(shot(scene, 35 / 59))
        assert path.read_bytes() == (Path("target/film") / scene / "035.nb").read_bytes()
        run(
            scene,
            "cut",
            "16,32,64",
            denoise=True,
            width=1280,
            src=path,
            binary=examples,
            NB_DENOISER="quality",
        )
        run(scene, "cycut", "16,64", denoise=True, width=1280, src=path)
        time.sleep(1)
        run(scene, "cycutref", 512, runs=1, width=1280, src=path)
        time.sleep(2)
        run(
            scene,
            "cutnn",
            "8,12,20,32,48",
            denoise=True,
            width=1280,
            src=path,
            binary=examples,
            NB_DENOISER="metal-nn",
            NB_WAVEFRONT="0",
        )
        run(
            scene,
            "cutad",
            "12,24,48,80",
            denoise=True,
            width=1280,
            src=path,
            binary=examples,
            NB_DENOISER="quality",
            NB_CORE_AUX="selective",
            NB_ADAPTIVE="0.01",
        )
