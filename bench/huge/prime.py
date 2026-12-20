"""Copy only generic Metal binaries that Blender already loaded in a probe.

Use an immutable copy in separate, empty homes for the two script-enabled jobs.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path


def prime(root, sprite=False):
    source = Path.home() / ".cache/cycles/kernels"
    log = (root / "probe/junk/cycles/run.log").read_text()
    names = sorted(
        set(re.findall(r"load: (\w+/\w+/PSO_GENERIC/[0-9A-F]{32}\.bin)", log))
    )
    if not names:
        raise ValueError("no matching warmed Cycles kernels")
    if sprite:
        # The multi-layer film uses a different generic Cycles specialization.
        files = {n.split("/")[0] for n in names}
        names = sorted(
            {
                str(p.relative_to(source))
                for k in files
                for cache_id in (
                    "3D26074591ACA979E48AFB310B1FE37F",
                    "3CC4D7B8AE600F1ADB72508BBA745CAE",
                )
                for p in (source / k).glob(f"*/PSO_GENERIC/{cache_id}.bin")
            }
            | set(names)
        )
    dest = root / ("sprite-kernels" if sprite else "kernels")
    dest.mkdir(exist_ok=False)
    data = {}
    for n in names:
        p = source / n
        if not p.resolve().is_relative_to(source.resolve()):
            raise ValueError("linked cache")
        (dest / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest / n)
        data[n] = hashlib.sha256((dest / n).read_bytes()).hexdigest()
    (root / ("sprite-kernel-files.json" if sprite else "kernel-files.json")).write_text(
        json.dumps(data, indent=2)
    )
    print(len(data), "generic kernels")


if __name__ == "__main__":
    import sys

    prime(Path("target/huge/r3"), "--sprite" in sys.argv)
