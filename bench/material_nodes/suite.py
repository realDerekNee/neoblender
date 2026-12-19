"""Render independent node fixtures in short groups under the shared GPU lock."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import render
from report import GROUPS


def under_lease(dirs):
    lock = Path(os.getenv("NB_BENCH_LOCK", "../../.gpu-bench.lock"))
    if lock.read_text().strip() != str(os.getppid()):
        raise RuntimeError("missing shared GPU lease")
    failures = []
    for d in dirs:
        try:
            render.render(d, leased=True)
        except Exception as e:
            failures.append(str(d))
            print("FAIL", d, str(e)[-500:], flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--leased", action="store_true")
    parser.add_argument("cases", nargs="*", type=Path)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    if args.leased:
        sys.exit(under_lease(args.cases))
    paths = args.cases
    if not paths:
        paths = [p for p in sorted(Path("target/expanded").glob("*")) if (p / "geometry.bin").exists()]
        paths += [render.ROOT / name for _, s in GROUPS[:-1] for name in s.split()]
    status = 0
    for i in range(0, len(paths), args.batch):
        cmd = [render.HERE / "lock.sh", sys.executable, __file__, "--leased", *paths[i : i + args.batch]]
        status |= subprocess.run(cmd).returncode
    sys.exit(status)
