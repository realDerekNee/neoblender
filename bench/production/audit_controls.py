"""Run the physics-audit branch's small fixtures locally using the production executable."""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

from run import quiet


def run():
    p = argparse.ArgumentParser()
    p.add_argument("fixtures", type=Path, help="bench/physics/fixtures.py from 23e3a59")
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    p.add_argument("--controls", action="store_true", help="also run P4/P5 at four settings")
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("audit_fixtures", a.fixtures)
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    cases = fixtures.build()["cases"]
    # The raw dump precedes the final screen-space haze pass. Skip that case.
    cases.pop("beer")
    quiet.ALLOWED.add("production")
    os.environ.update(
        RAYON_NUM_THREADS="3", NB_BENCH_STOP_ON_RESET="1", NB_BENCH_TIMEOUT_S="60", NB_ADAPTIVE="0"
    )
    os.nice(12)

    def launch(backend, profile, inputs):
        out = a.output / (backend + "-" + profile)
        out.mkdir(parents=True, exist_ok=False)
        path = out / "inputs.json"
        path.write_text(json.dumps(dict(cases=inputs)))
        os.environ["NB_RENDER_CORE"] = "0" if backend == "cpu" else "1"
        os.environ["NB_WAVEFRONT"] = "1" if backend == "metal" else "0"
        print(out, flush=True)
        command = [str(a.binary), "--audit", str(path), str(out), backend, profile]
        code = quiet.main(command)
        if code:
            raise SystemExit(code)
        time.sleep(1)

    for backend in ("cpu", "metal"):
        launch(backend, "native", cases)
    if a.controls:
        selected = {
            k: cases[k]
            for k in (
                "clamp100",
                "clamp1",
                "matched",
                "bounce",
                "direct",
                "roughglass",
                "port2",
                "port60",
                "clearChannel",
                "meters1",
                "millimeters1",
            )
        }
        for k in ("bounce", "direct"):
            selected["tiny" + k] = dict(
                cases[k], lights=[fixtures.lamp(1, 0, 2, 0.04, fixtures.math.pi * 0.64)]
            )
        variants = {
            f"{k}_{seed}": dict(v, spp=128 if k.startswith("tiny") else 512, seed=seed)
            for k, v in selected.items()
            for seed in (17431, 69061, 91387)
        }
        for profile in ("scene", "no-indirect", "no-glossy", "physical"):
            launch("prepared", profile, variants)


if __name__ == "__main__":
    run()
