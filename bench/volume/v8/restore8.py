"""Verify or expand earlier local render caches stored losslessly during R8.

Run from the checkout root, with numpy and zstd. No other payload or blind frame is touched.
"""

from pathlib import Path
import os
import hashlib
import shutil
import sys
import subprocess
import numpy as np


def files():
    for folder in (
        "vol2/hero",
        "vol2/check",
        "vol2/pilot",
        "vol3/dump",
        "vol4/diagnostic",
        "vol5/sight",
        "vol5/sight176",
        "vol5/trials",
    ):
        for p in sorted((Path("target") / folder).rglob("*.v8z")):
            if any(t.startswith("v7-test-") for t in p.parts):
                continue
            if p.name.endswith((".npy.v8z", ".aov.v8z")):
                yield p


def decode(z):
    assert z[:8] == b"NBVol8Z1"
    data = subprocess.check_output(["zstd", "-q", "-dc"], input=z[40:])
    header, planes = (8, 36) if len(data) == 8 + 1080 * 1920 * 36 else (128, 12)
    assert len(data) == header + 1080 * 1920 * planes
    a = np.frombuffer(data, np.uint8, offset=header).reshape(planes, 1080, 1920)
    stream = data[:header] + a.cumsum(axis=2, dtype=np.uint8).transpose(1, 2, 0).tobytes()
    assert hashlib.sha256(stream).digest() == z[8:40]
    return stream


def run(restore):
    n = 0
    total = 0
    for p in list(files()):
        assert p.resolve().is_relative_to(Path("target").resolve()) and not p.is_symlink()
        assert p.stat().st_uid == os.getuid() and p.stat().st_nlink == 1
        if sys.platform == "darwin":
            text = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
            level = int(text.split("System-wide memory free percentage:")[-1].strip().rstrip("%"))
            if level < 56:
                raise SystemExit("memory guard")
        if restore and shutil.disk_usage(p.parent).free < 9 * 2**30:
            raise SystemExit("less than 9 GiB free; resume after more free space")
        dest = p.with_suffix("")
        src = p.read_bytes()
        a = decode(src)
        if restore:
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(a)
                    f.flush()
                    os.fsync(f.fileno())
                shutil.copystat(p, dest)
            assert not dest.is_symlink() and dest.read_bytes() == a and p.read_bytes() == src
            p.unlink()
        print(src[8:40].hex(), dest, len(a) - len(src), flush=True)
        total += len(a) - len(src)
        n += 1
    print("restored" if restore else "verified", n, total)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["verify"], ["restore"]):
        raise SystemExit("expected verify or restore with assertions enabled")
    run(sys.argv[1] == "restore")
