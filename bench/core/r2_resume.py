"""Finish interrupted R2 quality probes with a single bounded, shared lease.

Use the official parent's lease support. Never edit the probe, scene generator
or scorer. After release run both official --score entry points.
"""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import quiet

tool = Path(".audit/tools-r2/bench/physics").resolve()
work = tool.parents[1] / ".audit"


def resume(root):
    sys.path.insert(0, str(tool))
    import accept
    import boundary

    (rec,) = json.loads((root / "manifest.json").read_text())
    name = rec["binary"]
    assert (
        rec["profiles"] == ["physics", "product"]
        and rec["adapter"] == "native"
        and rec["dark"]
    )
    assert hashlib.sha256((work / name).read_bytes()).hexdigest() == rec["probe_sha256"]
    assert (work / (name + ".sha")).read_text().strip() == rec["revision"]
    dest = root / name
    jobs = [
        (dest / x, accept.cases(), accept.FLAGS[x], False)
        for x in ["physics", "product", "control"]
    ]
    for beauty in (False, True):
        label = "pilot-beauty" if beauty else "pilot-raw"
        jobs.append((dest / label, accept.dark_cases(), accept.PILOT, beauty))
    for beauty in (False, True):
        label = "boundaryOIDN" if beauty else "boundaryRaw"
        jobs.append((root / label, boundary.frames(beauty), boundary.FLAGS, beauty))
    for path, cases, flags, denoise in jobs:
        target = path / name
        for c in cases.values():
            c["denoise"] = denoise
        receipt = target / "data.jsonl"
        if not receipt.exists() or receipt.stat().st_size == 0:
            accept.run(
                name,
                str(path),
                custom=cases,
                settings=flags,
                denoise=denoise,
                parent_lease=True,
            )
        assert (target / "revision.txt").read_text().strip() == rec["revision"]
        accept.check_run(target, cases, "oidn-quality-metal" if denoise else "none")
        print("verified", path.name, len(cases), flush=True)


def main():
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--worker"]:
        resume(root)
        return 0
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    env["NB_BENCH_LOCK"] = str(quiet.LOCK)
    with (work / "accept.lock").open("a") as lock, quiet.prepared_pid() as pid:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cmd = [sys.executable, str(Path(__file__).resolve()), str(root), "--worker"]
        code = quiet.run_guarded(cmd, env, False, True, 570, pid)
        if code:
            return code
    for script in ("accept.py", "boundary.py"):
        code = subprocess.run(
            [sys.executable, str(tool / script), "--out", str(root), "--score"],
            check=False,
            env=env,
        ).returncode
        print(script, "status", code, flush=True)
        if code not in (0, 1) or not list(
            root.glob(
                "probe-*/"
                + ("summary.csv" if script == "accept.py" else "boundary.csv")
            )
        ):
            raise RuntimeError(f"Missing results for {script}")
    # Preserve the combined verdict even if the optional boundary check passed.
    import csv

    for name in ("summary.csv", "boundary.csv"):
        (path,) = root.glob("probe-*/" + name)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if not rows or not all(r["passed"] == "True" for r in rows):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
