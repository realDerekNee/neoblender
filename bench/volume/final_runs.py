"""Final quality sweep. Requires the earlier five Cycles references and 16/64 spp control grid."""

import os
from bench import run

if __name__ == "__main__":
    examples = os.environ.get("VOLUME_EXAMPLES", "target/release/examples")
    for scene in ("beam", "smoke", "haze", "liquid", "window"):
        run(
            scene,
            "finalnn",
            "12,20,24,32",
            denoise=True,
            binary=examples,
            NB_DENOISER="metal-nn",
            NB_WAVEFRONT="0",
        )
        run(scene, "finalq", "32,48,96,144", denoise=True, binary=examples, NB_DENOISER="quality")
        run(
            scene,
            "adapt",
            "64,128,192,256",
            denoise=True,
            binary=examples,
            NB_DENOISER="quality",
            NB_ADAPTIVE="0.01",
            NB_CORE_AUX="selective",
        )
    run("liquid", "extra", "160,192,256", denoise=True, binary=examples, NB_DENOISER="quality")
