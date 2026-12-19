"""Independent seeds, one frozen recipe per effect. Cycles controls stay at seed 42."""

import os
from bench import run

seeds = (365, 2027, 7919)
settings = {
    "beam": (96, dict(NB_ADAPTIVE="0.01", NB_CORE_AUX="selective")),
    "haze": (160, {}),
    "smoke": (48, {}),
    "liquid": (192, {}),
    "window": (48, {}),
}

if __name__ == "__main__":
    prefix = os.environ.get("VOLUME_CONFIRM_PREFIX", "confirm")
    for seed in seeds:
        for name, (samples, config) in settings.items():
            run(
                name,
                f"{prefix}{seed}",
                samples,
                denoise=True,
                SEED=str(seed),
                binary=os.environ.get("VOLUME_EXAMPLES", "target/release/examples"),
                NB_DENOISER="quality",
                **config,
            )
