"""Reconfirm the fastest clean passing Cycles and original settings in separate locked windows."""

import contextlib
import io
import json
import sys
from pathlib import Path

import quiet
from product_score import Ref, best_baselines, legacy_gate, point, studio
from products import render, root, scenes, work
from score import csvout


def cycles(scene, setting, n, stage):
    blender = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    d = root / stage / "cycles_check"
    d.mkdir(exist_ok=True)
    # A process-private discard path avoids clobbering another user's warm-up.
    script = work / "cycles_check.py"
    source = Path("bench/cycles_gpu_bench.py").read_text()
    old = 'path = path or "/tmp/_cycles_bench_discard.png"'
    assert source.count(old) == 1
    script.write_text(source.replace(old, 'path = path or os.path.join(out, stem + "_warm.png")'))
    case = {
        "out": str(d),
        "stem": scene,
        "device": "METAL",
        "w": 1280,
        "h": 720,
        "denoiser": "OPENIMAGEDENOISE",
        "mode": "still",
        "adaptive": True,
        "spp": [n],
        "runs": 4,
        "dither": 0,
    }
    if "_a0." in setting:
        case["threshold"] = float(setting.split("_a")[-1])
    for _ in range(3):
        cmd = [
            str(blender),
            "-b",
            "--python-exit-code",
            "1",
            str(studio / "eq5" / "blend" / (scene + ".blend")),
            "--python",
            str(script.resolve()),
            "--",
            json.dumps(case),
        ]
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = quiet.main(cmd)
        if code == 75:
            continue
        txt = stream.getvalue()
        rows = [json.loads(line[11:]) for line in txt.splitlines() if line.startswith("CYCLESJSON ")]
        if code == 0 and len(rows) == 1 and "IOGPUCommandBufferCallbackError" not in txt:
            x = rows[0]
            assert x["device"] == "METAL" and x["gpus"] and x["blender"] == "5.3.0" and x["spp"] == n
            (d / (scene + ".json")).write_text(json.dumps(x))
            return x
        raise RuntimeError((code, txt[-320:]))
    raise RuntimeError("No uncontended Cycles run")


def main():
    stage = sys.argv[2] if len(sys.argv) > 2 else "round13"
    assert stage.startswith("round") and stage[5:].isdecimal()
    rows = []
    for scene in scenes:
        target, prior = best_baselines(scene, confirm=False)
        inputs = json.loads((studio / "eq5" / "results.json").read_text())[scene]
        for label in ("classic", "cycles"):
            mode = prior[label]["setting"]
            n = int(prior[label]["spp"])
            receipt = (
                root
                / stage
                / ("cycles_check/" + scene + ".json" if label == "cycles" else scene + "_control.jsonl")
            )
            if stage != "round13" and receipt.exists():
                x = json.loads(receipt.read_text())
            elif label == "cycles":
                (root / stage).mkdir(parents=True, exist_ok=True)
                with (
                    (root / stage / (scene + "_cyclecontrol.log")).open("a") as log,
                    contextlib.redirect_stderr(log),
                ):
                    x = cycles(scene, mode, n, stage)
            else:
                threshold = mode.split("_a0.")[-1] if "_a0." in mode else None
                den = mode[3:].split("_a0.")[0]
                x = render(
                    stage,
                    "prev",
                    scene,
                    "control",
                    n,
                    4,
                    NB_RENDER_CORE=0,
                    den=den,
                    adaptive=("0." + threshold if threshold else 0),
                )[0]
            ref = Ref(inputs["ref" if label == "cycles" else "nbref"]["png"])
            result = point(scene, label, mode, x, ref)
            rows.append(dict(result, passed=legacy_gate(result, target)))
            print(rows[-1], flush=True)
            csvout(root / stage / "controls.csv", rows)


if __name__ == "__main__":
    main()
