"""Standalone water transport trials. Reference construction is never a denominator."""

import json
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
            info = json.loads((src / (key + ".json")).read_text())[0]
            if (info["seed"], info["offset"], info["spp"]) != (8107, offset, 2048):
                raise RuntimeError(f"Mismatched reference chunk {key}")
        run.cycles(scene, "transport/" + stage, "combine", src)
        os.environ.pop("CAUSTICS_REFERENCE_SEED", None)
    elif stage.startswith("cy-"):
        _, threshold, grid, seed = stage.split("-")
        os.environ["BENCH_CYCLES_SEED"] = seed
        run.cycles(scene, "transport/" + stage, threshold, grid.replace("_", ","))
    else:
        spec, grid, seed = stage.split("-")
        mode, *args = spec.split(".")
        options = {"NB_WAVEFRONT": 1, "NB_DENOISER": "quality", "NB_CORE_AUX": "selective"}
        classic_binary = "sharp" if (run.work / "sharp/gpu_bench").is_file() else "fdc"
        version = {"classic": classic_binary, "core": "fdc"}.get(mode, "")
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
                case "a" | "h":
                    adaptive = int(arg[1:]) / 1000
                    options["NB_CAUSTICS_ADAPT"] = 2 if arg[0] == "h" else 1
                case "r":
                    runs = int(arg[1:])
                case "j":
                    options["NB_CAUSTICS_ADJOINT"] = int(arg[1:])
                case "t":
                    options["NB_CAUSTICS_STRATIFY"] = 1
                case "f":
                    options["NB_CAUSTICS_FUSED"] = 1
                case "g":
                    options["NB_CAUSTICS_SINGLE"] = 1
                case "u":
                    den = False
                case _:
                    raise ValueError(arg)
        if not (run.work / version / "gpu_bench").is_file():
            raise FileNotFoundError(
                f"Missing {version}/gpu_bench. Build first, omit v... to use the current revision."
            )
        if not den and "_" in grid:
            raise ValueError("Dump one raw image at a time to avoid overwriting its linear data")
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
            log = run.trial_diagnostics(root / stage / scene / "render.log")
            if options.get("NB_CAUSTICS_FUSED") and "caustic-eye: fused" not in log:
                raise RuntimeError("specialized eye path not active")
            if ("caustic-single:" if mode == "single" else "caustic-map mode=") not in log:
                raise RuntimeError("unsupported scene or binary, cannot score a silent fallback")


if __name__ == "__main__":
    with run.serial_worker():
        for stage in sys.argv[1:]:
            execute(stage)
