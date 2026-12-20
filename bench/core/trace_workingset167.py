"""Optional transparent APFS compression of this worktree's old replay scratch only."""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from trace_breakdown import dump


def fit(ticket, until, target):
    mb.locked()
    base = pm.work.resolve()
    assert base == Path("target/single").resolve() and base.parent.parent == Path.cwd()
    roots = [
        "cpu-prefix100",
        "transport-r7-cdf",
        "transport-r7-early",
        "transport-r7-strip",
        "hop-r7",
        "hop-r7-bound",
        "hop-r7-occupied",
        "glass-tilt-r8",
    ]
    files = []
    for name in roots:
        for x in (base / name).glob("s[0-9]*/*"):
            if not (
                x.name.startswith("prefix")
                or x.name == "full32.npy"
                or x.name.startswith("short")
                and x.suffix == ".npz"
            ):
                continue
            if (
                x.is_file()
                and x.resolve() == x
                and x.stat().st_nlink == 1
                and not x.stat().st_flags
                and x.stat().st_size > 2**20
            ):
                files.append(x)
    snapshots = []
    attempted = 0
    before = shutil.disk_usage(base).free
    with tempfile.TemporaryDirectory(dir=base) as td:
        for f in sorted(files, key=lambda p: -p.stat().st_size):
            if time.monotonic() + 3 > until or shutil.disk_usage(base).free >= target:
                break
            if attempted > 12 and not snapshots:
                break
            a = f.stat()
            path = Path(td) / f.name
            attempted += 1
            # No uncompressed fallback or writes to benchmark artifacts.
            proc = subprocess.run(
                ["/usr/bin/ditto", "--noclone", "--hfsCompression", str(f), str(path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode:
                break
            b = path.stat()
            if b.st_blocks + 32 >= a.st_blocks or not (b.st_flags & 32):
                path.unlink()
                continue
            # APFS clones retain the original uncompressed extents. A
            # restricted copy may also lack UF_COMPRESSED; never install
            # it unless both filesystem metadata and raw bytes agree.
            if a.st_size != b.st_size or a.st_mode != b.st_mode:
                break
            sha = pm.digest(f)
            assert (
                pm.digest(path) == sha
                and a.st_mtime_ns == f.stat().st_mtime_ns
                and a.st_ino == f.stat().st_ino
            )
            mb.locked()
            os.replace(path, f)
            snapshots.append(
                {
                    "scratch": str(f.relative_to(base)),
                    "sha": sha,
                    "before": a.st_blocks * 512,
                    "after": b.st_blocks * 512,
                }
            )
    mb.locked()
    dump(
        ticket / "scratch.json",
        {
            "attempts": attempted,
            "free": before,
            "now": shutil.disk_usage(base).free,
            "transparent": snapshots,
        },
    )
