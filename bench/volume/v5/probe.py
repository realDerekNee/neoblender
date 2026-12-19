"""Real camera, free-flight, sun and finite-medium checks, through the benchmark guard."""

import sys, shutil
from pathlib import Path
from lease import run


def probe(version):
    base = Path("target/vol5")
    out = base / version
    out.mkdir(parents=True, exist_ok=True)
    exe = Path((base / "bin").read_text())
    runner = out / exe.name
    shutil.copy2(exe, runner)
    for name, device, wf in [("cpu", "cpu", "0"), ("wf", "gpu", "1"), ("fused", "gpu", "0")]:
        log = out / (name + ".txt")
        try:
            result = run(
                [runner, "infinite_render_probe", "--ignored", "--nocapture", "--test-threads=1"],
                log,
                NB_DUMP_AOV=str(out / name),
                BENCH_DEVICE=device,
                DENOISE="0",
                NB_WAVEFRONT=wf,
                NB_RENDER_CORE="1" if wf == "1" else "0",
            )
        except SystemExit:
            result = log.read_text()
            if version != "before" or "CHECK two_clear" not in result or "test result: FAILED" not in result:
                raise
        else:
            assert version != "before" and "1 passed" in result
        print(name, [r.split("CHECK ")[-1] for r in result.splitlines() if "CHECK " in r], flush=True)


if __name__ == "__main__":
    probe(sys.argv[1])
