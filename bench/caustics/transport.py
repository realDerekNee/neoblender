"""Standalone water transport trials. Reference construction is never a denominator."""

import os
import sys

import run

root = run.out / "transport"


def execute(stage):
    scene = "water"
    if stage == "independent":
        os.environ["CAUSTICS_REFERENCE_SEED"] = "8107"
        src = root / stage / scene
        for offset in range(0, 8192, 2048):
            key = f"chunk{offset}"
            if not (src / (key + ".json")).is_file():
                run.cycles(scene, "transport/" + stage, key, "-")
        run.cycles(scene, "transport/" + stage, "combine", src)
    elif stage.startswith("cy-"):
        _, threshold, grid, seed = stage.split("-")
        os.environ["BENCH_CYCLES_SEED"] = seed
        run.cycles(scene, "transport/" + stage, threshold, grid.replace("_", ","))
    else:
        spec, grid, seed = stage.split("-")
        mode, *args = spec.split(".")
        options = {"NB_WAVEFRONT": 1, "NB_DENOISER": "quality", "NB_CORE_AUX": "selective"}
        version = {"classic": "sharp", "core": "fdc"}.get(mode, "")
        if mode not in ("classic", "core", "off"):
            options.update(NB_CAUSTICS_TRANSPORT=mode)
        den = True
        runs = 3
        adaptive = 0
        for arg in args:
            match arg[0]:
                case "v":
                    version = arg[1:]
                case "k":
                    options["NB_CAUSTICS_K"] = int(arg[1:])
                case "s":
                    options["NB_CAUSTICS_SIGMA"] = int(arg[1:])
                case "n":
                    options["NB_CAUSTICS_GRID"] = int(arg[1:])
                case "a":
                    adaptive = int(arg[1:]) / 1000
                    options["NB_CAUSTICS_ADAPT"] = 1
                case "r":
                    runs = int(arg[1:])
                case "j":
                    options["NB_CAUSTICS_ADJOINT"] = int(arg[1:])
                case "g":
                    options["NB_CAUSTICS_SINGLE"] = 1
                case "u":
                    den = False
                case _:
                    raise ValueError(arg)
        run.nb(
            scene,
            "transport/" + stage,
            grid.replace("_", ","),
            runs,
            int(seed),
            classic=(mode == "classic"),
            binary=version,
            den=den,
            dump=not den,
            adaptive=adaptive,
            **options,
        )
        if "NB_CAUSTICS_TRANSPORT" in options:
            log = (root / stage / scene / "render.log").read_text()
            if ("caustic-single:" if mode == "single" else "caustic-map mode=") not in log:
                raise RuntimeError("unsupported scene or binary, cannot score a silent fallback")


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        execute(stage)
